"""本机单用户聊天界面。HTTP 只负责展示与输入，回合与本地操作调用各自的执行入口。"""

import json
import logging
import re
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from evomind.storage.projects import manage, listing
from .workspace import session_change, session_list
from .generation import Generations
from evomind.skills.library import change_skill, library
from evomind.skills.library import requests_skill
from evomind.skills.optimizer import decision
from evomind.llm.deepseek_transport import MODEL
from evomind.core.chat import run_turn
from evomind.core.retrieval import SearchIndexes
from evomind.context.checkpoint import checkpoint_options, load_checkpoint, save_checkpoint, unresolved_calls
from evomind.context.epochs import load_projection
from evomind.llm.deepseek_client import DeepSeekClient, budget_status, budget_summary
from evomind.llm.deepseek_transport import load_key
from evomind.memory.history import change_access, number, sources
from evomind.memory.center import (
    change_memory, initialize_memory, memory_mode, memory_rows, memory_timeline, overview, search_hits,
    set_mode, version_history, version_record,
)
from evomind.memory.policy import consolidate, policy_state, precompute
from evomind.memory.citations import available_versions, visible_memories, rate_memory, usage_by_version
from evomind.core.models import ModelProtocolError
from evomind.memory.review import describe, reviews, review_instruction
from evomind.storage.store import open_store
from evomind.multimodal import media
from evomind.tools import public_web
from evomind.tools.workspace import task_registries


ASSETS = Path(__file__).resolve().parent / "assets"
FILES = {"/": ("index.html", "text/html"), "/client.css": ("client.css", "text/css"),
         "/client.js": ("client.js", "text/javascript"), "/memory": ("memory.html", "text/html"),
         "/memory.js": ("memory.js", "text/javascript"), "/common.js": ("common.js", "text/javascript")}


for asset in ("markdown-it.min.js","katex.min.js","highlight.min.js","render.js","stream.js","workspace.js","inspector.js","sidebar.js"):
    FILES["/" + asset] = (asset, "text/javascript")
FILES["/projects"] = FILES["/"]
for route in ("settings", "skills"):
    FILES["/" + route] = ("workspace.html", "text/html")


def timeline(store, session, before=0):
    turns = store.db.execute("""SELECT t.rowid AS cursor,t.run_id,t.turn_id,t.user_text, t.started_at, e.value, e.time,
        json_extract(e.trace,'$.stop_reason') AS reason, json_extract(e.trace,'$.context') AS context,
        json_extract(e.trace,'$.history') AS history, json_extract(e.trace,'$.trace') AS attempts, t.memory_extraction,
        u.answer_allowed,
        (SELECT COUNT(*) FROM memory_reviews r WHERE r.session=t.session AND r.source_turn=t.turn_id
         AND r.status='automatic') AS auto_saved FROM turns t LEFT JOIN events e ON e.id=t.run_id
        LEFT JOIN usable_turns u ON u.run_id=t.run_id
        WHERE t.session=? AND (?=0 OR t.rowid<?) ORDER BY t.rowid DESC LIMIT 40""", (session,before,before))
    items = []
    active = None
    for row in reversed(turns.fetchall()):
        items.append(dict(kind="user", cursor=row["cursor"], turn_id=row["turn_id"], text=row["user_text"], time=row["started_at"],
                          attachments=media.listing(store,session=session,turn_id=row["turn_id"])))
        reason = row["reason"]
        answer = row["value"] if reason else "此回合尚未保存答复。"
        if reason == "model_protocol_error" and answer == "无法从结束原因 'length' 和消息内容取得完整动作。":
            reason = "model_output_limit"
            answer = "这次回复达到了长度上限，旧版本没有保存正文。"
        attempts = {a["call"]["call_id"]:a for a in json.loads(row["attempts"] or "[]")}
        calls = [{"tool": step["call"]["request"]["name"], "arguments":step["call"]["request"]["arguments"],
                  "elapsed_ms":attempts.get(step["call"]["call_id"], {}).get("elapsed_ms"),
                  "provider_id":step["call"]["request"].get("provider_call_id"), "result":step["reply"]["result"], "error": step["reply"]["result"].get("error")}
                 for step in json.loads(row["history"] or "[]")]
        extraction = json.loads(row["memory_extraction"] or "{}")
        context = json.loads(row["context"] or "{}")
        memories, visible_until = [], None
        if context:
            ids = {m["id"] for m in context.get("memory_sources", [])}
            ids.update(context.get("inherited_memory_ids", []))
            if ids and active is None:
                active = available_versions(store, session)
            valid = row["answer_allowed"] and (not ids or ids.issubset(active))
            if row["answer_allowed"] and reason == "final_answer":
                memories = visible_memories(context, active or {})
                if memories:
                    votes = dict(store.db.execute("SELECT version,rating FROM memory_feedback WHERE source=?",
                                                  (row["run_id"],)))
                    for item in memories:
                        item["feedback"] = votes.get(item["id"])
            if ids and (valid or memories):
                deadlines = (json.loads(active[k]["trace"] or "{}").get("valid_until") for k in ids if k in active)
                visible_until = min(filter(None,deadlines),default=None)
            if not valid and (ids or reason in ("final_answer", "partial_answer")):
                # Keep the owner's transcript. Do not re-expose an invalidated evidence snapshot.
                for key in ("inspector", "history_sources", "memory_delivery", "cited_memory_ids",
                            "memory_sources", "inherited_memory_ids"):
                    context.pop(key, None)
                calls = []
        items.append(dict(kind="reply", cursor=row["cursor"], turn_id=row["turn_id"], source=row["run_id"],text=answer,
                          time=row["time"] or row["started_at"], reason=reason, calls=calls,
                          context=context or None, memories=memories, visible_until=visible_until,
                          learning=decision(store,session,row["turn_id"]),
                          extraction=extraction.get("status"), extraction_error=extraction.get("error"),
                          candidates=len(extraction.get("candidates", [])), auto_saved=row["auto_saved"],
                          retry_text=row["user_text"] if reason not in ("partial_answer","final_answer") else None))
    if before:
        return items
    return sorted(items, key=lambda item: item["time"])


def serve(args, complete=None):
    if not 0 <= args.port <= 65535:
        raise ValueError("端口应在 0 至 65535 之间")
    mode = "DeepSeek" if args.deepseek else ("离线回放" if complete else "本地模式")
    default_memory = "auto" if args.auto_memory else ("review" if args.memory_candidates else "off")

    indexes = SearchIndexes()
    with open_store(args.db, indexes=indexes) as initial:
        if memory_mode(initial, None) is None and args.profile in ('general','research'):
            set_mode(initial, default_memory, 'combined')
        else:
            initialize_memory(initial, default_memory)

    tool_scopes = task_registries(args)
    if args.public_web:
        tool_scopes["web"] = public_web.registry()
    generations = Generations()
    model_enabled = Event()
    if args.deepseek:
        model_enabled.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass  # 不将会话名或问题写入 Web 访问日志。

        def respond(self, status, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; img-src 'self' blob:; media-src 'self' blob:")
            self.finish_response(data)

        def finish_response(self, data):
            try:
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:
                self.close_connection = True

        def local_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def serve_generation(self, session, turn):
            active = generations.follow(session, turn)
            if active is None:
                return self.respond(204, b"", "text/plain")
            self.close_connection = True
            self.connection.settimeout(5)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                for event in active.events():
                    message = ": keep-alive\n\n" if event is None else "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                    self.wfile.write(message.encode("utf-8"))
                    self.wfile.flush()
            except OSError:
                # 订阅离开后，原 POST 独立保存答复和回执。
                pass

        def serve_media(self, item):
            data = media.path_for(media.root(args.db),item["file"]).read_bytes()
            total = len(data)
            start, end = 0, total - 1
            span = self.headers.get("Range")
            if span:
                match = re.fullmatch(r"bytes=(\d{0,12})-(\d{0,12})", span)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                left, right = match.groups()
                start = int(left) if left else max(0, total-int(right))
                end = min(end,int(right)) if left and right else end
                if not 0 <= start <= end:
                    self.send_error(416)
                    return
            self.send_response(206 if span else 200)
            self.send_header("Content-Type",item["mime"])
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Cache-Control","no-store")
            self.send_header("Accept-Ranges","bytes")
            if span:
                self.send_header("Content-Range",f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length",str(end-start+1))
            self.finish_response(data[start:end+1])

        def do_GET(self):
            if not self.local_host():
                return self.respond(403, {"error": "请使用启动时显示的本机地址。"})
            url = urlsplit(self.path)
            if url.path in FILES:
                name, mime = FILES[url.path]
                data = (ASSETS / name).read_bytes()
                if mime == "text/html":
                    data = data.replace(b"<!-- workspace-nav -->", (ASSETS / "workspace-nav.html").read_bytes())
                return self.respond(200, data, mime)
            if url.path not in ("/api/chat", "/api/memory", "/api/history", "/api/sessions", "/api/settings", "/api/skills", "/api/generation", "/api/projects", "/api/media", "/api/navigation") and not url.path.startswith("/media/file/"):
                return self.respond(404, {"error": "找不到此页面。"})
            session = parse_qs(url.query).get("session", [args.session])[0]
            try:
                query = parse_qs(url.query)
                if url.path == "/api/generation":
                    turn_id = query.get("turn", [""])[0]
                    if query.get("stream") == ["1"]:
                        return self.serve_generation(session, str(UUID(turn_id)))
                    return self.respond(200,generations.progress(session,turn_id))
                with open_store(args.db, indexes=indexes) as store:
                    if url.path.startswith("/media/file/"):
                        try:
                            item = media.asset(store, url.path.rsplit("/",1)[-1])
                            return self.serve_media(item)
                        except (ValueError, FileNotFoundError):
                            return self.respond(404, {"error":"原始文件已不可用。"})
                    if url.path == "/api/media":
                        count = store.db.execute("SELECT COUNT(*) FROM attachments WHERE deleted=0").fetchone()[0]
                        return self.respond(200, {"count":count,"items":media.listing(store),"online":args.deepseek})
                    if url.path == "/api/navigation":
                        return self.respond(200, dict(session=session, directory=session_list(store), projects=listing(store)))
                    if url.path == "/api/projects":
                        return self.respond(200,listing(store))
                    if url.path == "/api/sessions":
                        return self.respond(200,session_list(store, query.get("q",[""])[0][:150]))
                    if url.path == "/api/skills":
                        return self.respond(200,library(store, session))
                    if url.path == "/api/settings":
                        ledger = budget_status(store)
                        return self.respond(200,dict(mode=mode, model=MODEL if args.deepseek else None,
                            memory_strategy=policy_state(store)["strategy"],
                            sandbox_enabled=bool(args.wasi_python),
                            compaction=args.compaction, projection=load_projection(store,session),
                            learn_skills=args.learn_skills,
                            tasks=checkpoint_options(store,session), checkpoint=load_checkpoint(store,session),
                            unresolved=unresolved_calls(store,session),
                            key_present=bool(load_key()), model_enabled=model_enabled.is_set(), tool_scopes=list(tool_scopes), memory_mode=memory_mode(store, default_memory), grants=sources(store), asr=media.asr_usage(store), budget=ledger, requested_cap=None,
                            requested_limit=None,
                            removed=[dict(r) for r in store.db.execute("SELECT session,title FROM session_display WHERE hidden=1")]))
                    if url.path == "/api/history":
                        query = parse_qs(url.query)
                        source = number(query.get("source", [None])[0])
                        cursor = number(query.get("cursor", [None])[0])
                        # 人工管理原文，与只能读取授权视图的模型工具分开。
                        workspace = query.get("workspace") == ["1"]
                        selected_session = query.get("filter_session", [""])[0] if workspace else session
                        project = query.get("project", [""])[0]
                        since, until = (query.get(k, [""])[0] for k in ("since", "until"))
                        rows = store.db.execute("""SELECT t.session,t.turn_id,t.started_at,t.user_text,t.run_id,
                            e.value AS answer, EXISTS (SELECT 1 FROM memory_access_log l WHERE l.action='block'
                            AND l.session=t.session AND l.turn_id=t.turn_id) AS blocked FROM turns t
                            JOIN events e ON e.id=t.run_id LEFT JOIN project_sessions ps ON ps.session=t.session
                            WHERE (?='' OR t.session=?) AND (?='' OR COALESCE(ps.project,0)=CAST(? AS INTEGER))
                            AND (?='' OR substr(t.started_at,1,10)>=?) AND (?='' OR substr(t.started_at,1,10)<=?) AND
                            ((? > 0 AND t.run_id=?) OR (?=0 AND t.run_id>?)) ORDER BY t.run_id LIMIT 11""",
                            (selected_session,selected_session,project,project,since,since,until,until,source,source,source,cursor)).fetchall()
                        return self.respond(200, {"items":[dict(r) | {"attachments":media.listing(store,session=r["session"],turn_id=r["turn_id"])} for r in rows[:10]],
                                                  "next_cursor":rows[9]["run_id"] if len(rows)>10 else None})
                    if url.path == "/api/memory":
                        topic = parse_qs(url.query).get("topic")
                        with store.db:
                            store.db.execute("BEGIN")
                            version = parse_qs(url.query, keep_blank_values=True).get("version")
                            if version is not None:
                                version_id = version[0]
                                if not version_id.isascii() or not version_id.isdecimal() or len(version_id) > 18:
                                    return self.respond(400, {"error": "无效的记忆版本号。"})
                                row = next(memory_rows(store, version=int(version_id)), None)
                                if not row:
                                    return self.respond(404, {"error": "该记忆版本已删除或不存在。"})
                                if query.get("timeline") == ["1"]:
                                    return self.respond(200, memory_timeline(store, row, session))
                                return self.respond(200, version_record(store, row, session))
                            data = version_history(store, topic[0], session) if topic else overview(store, default_memory, session)
                            if not topic:
                                if query.get("search_hits") == ["1"]:
                                    data["search_hits"] = search_hits(store, session)
                                    data["version_usage"] = usage_by_version(store, session)
                                data["history_sessions"] = sources(store)
                                data["configured"] = bool(store.db.execute("SELECT 1 FROM web_memory_settings").fetchone())
                        return self.respond(200, data)
                    before = number(query.get("before",[None])[0])
                    store.db.execute("BEGIN")
                    pending = reviews(store, session, pending=True)
                    state = dict(session=session, sessions=store.sessions(), mode="模型连接已暂停" if args.deepseek and not model_enabled.is_set() else mode, items=timeline(store, session, before),
                                 access_revision=store.access_revision(),
                                 directory=session_list(store), projects=listing(store),
                                 profile=args.profile, model=MODEL if args.deepseek else None, tool_scopes=list(tool_scopes),
                                 budget=budget_summary(store) if args.deepseek else None,
                                 pending=describe(pending) if pending else "")
                self.respond(200, state)
            except ValueError as exc:
                self.respond(400, {"error": str(exc)})
            except sqlite3.Error:
                self.respond(503, {"error": "读取本地数据库失败，请稍后刷新。"})

        def do_POST(self):
            if not self.local_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
                return self.respond(403, {"error": "只接受本机页面发起的操作。"})
            if self.path not in {"/api/turn", "/api/memory/settings", "/api/memory/change", "/api/history/access",
                    "/api/session","/api/skill","/api/stop","/api/project","/api/model","/api/media","/api/memory/feedback",
                    "/api/checkpoint"}:
                return self.respond(404, {"error": "未知操作。"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                limit = {"/api/turn":12*1024*1024,"/api/skill":1024*1024}.get(self.path,65536)
                if self.headers.get_content_type() != "application/json" or not 0 < size <= limit:
                    raise ValueError("请求格式无效或内容过长。")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("请求需要一个对象。")
                session = body.get("session")
                if not isinstance(session, str) or not session.strip() or len(session) > 150:
                    raise ValueError("会话名称应为 1 到 150 个字符。")
                with open_store(args.db, indexes=indexes) as store:
                    if self.path == "/api/project":
                        return self.respond(200,manage(store,session,body))
                    if self.path == "/api/session":
                        return self.respond(200,session_change(store,session,body))
                    if self.path == "/api/checkpoint":
                        result = save_checkpoint(store,session,source=body.get("source"),goal=body.get("goal"),
                            constraints=body.get("constraints"), next_step=body.get("next_step"),
                            progress=body.get("progress",""), blockers=body.get("blockers",""),
                            state=body.get("state","active"), base_version=body.get("base_version",0))
                        return self.respond(200,result)
                    if self.path == "/api/media":
                        if body.get("action") == "transcribe":
                            if not args.deepseek or not model_enabled.is_set() or body.get("consent") is not True:
                                raise ValueError("请先启用模型并确认本次语音转录。")
                            return self.respond(200, media.transcribe(store, media.root(args.db), body.get("id"), load_key()))
                        media.change(store, media.root(args.db), body)
                    elif self.path == "/api/model":
                        if not args.deepseek or body.get("action") not in ("pause","resume"):
                            raise ValueError("请先在服务端配置真实模型与已有预算")
                        if body["action"] == "pause":
                            model_enabled.clear()
                        else:
                            model_enabled.set()
                    elif self.path == "/api/skill":
                        result = change_skill(store, session, body)
                        if body.get("action") in ("preview_import", "import","builtin","resource"):
                            return self.respond(200, {"ok": True, **result})
                    elif self.path == "/api/stop":
                        return self.respond(200,generations.progress(session,body.get("turn_id"),stop=True))
                    elif self.path == "/api/history/access":
                        change_access(store, session, body.get("action"), number(body.get("source")))
                    elif self.path == "/api/memory/settings":
                        set_mode(store, body.get("mode"), body.get("strategy"))
                    elif self.path == "/api/memory/change":
                        change_memory(store, session, body)
                    elif self.path == "/api/memory/feedback":
                        rate_memory(store, session, body.get("source"), body.get("version"), body.get("rating"))
                    else:
                        text = body.get("text")
                        if not isinstance(text, str) or len(text)>12000 or not (text.strip() or body.get("attachments")):
                            raise ValueError("请先输入消息。")
                        turn_id = str(UUID(str(body.get("turn_id"))))
                        scope = body.get("tool_scope","")
                        if not isinstance(scope,str) or scope and scope not in tool_scopes:
                            raise ValueError("本机服务没有启用所选工具范围。")
                        if scope == "web" and body.get("attachments"):
                            raise ValueError("公开资料查询只接受本轮文本，请在普通对话中发送附件。")
                        with generations.start(session,turn_id) as active:
                            turn_media = media.TurnMedia(store, media.root(args.db), session, turn_id,
                                body.get("attachments", []), body.get("share_media") is True and args.deepseek)
                            learning = requests_skill(text) and scope!="web" and body.get("session_only") is not True
                            local_action = not turn_media.files and (review_instruction(text) or learning)
                            transport = complete
                            prepare = None
                            if args.deepseek and not local_action and (text.strip() or turn_media.allow):
                                client = DeepSeekClient(store, load_key(), args.budget_usd,
                                                        12 if args.max_requests is None else args.max_requests,
                                                        max_output=args.output_tokens)
                                prepare = lambda payload: client.prepare(payload, stream=True)
                                def transport(payload):
                                    if not model_enabled.is_set():
                                        raise ModelProtocolError("模型连接已在设置中暂停。")
                                    return client.complete(payload, session=session, turn_id=turn_id, on_token=active.token)
                            if not transport and not local_action and not turn_media.files:
                                raise ValueError("自由对话需要回放文件或带显式预算的模型连接。")
                            local_save = transport is None and bool(turn_media.files)
                            if local_save:
                                transport = lambda _: {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"附件已保存在本机。"}}]}
                            try:
                                turn = run_turn(store, session, text, active.transport(transport) if transport else None, turn_id=turn_id, workspace=True,
                                            profile=args.profile, session_only=body.get("session_only") is True,
                                            window=0 if scope=="web" else 8 if args.profile=="general" else 4,
                                            max_tool_calls=(8 if scope=="work" else 6 if scope else 3) if args.max_tool_calls is None else args.max_tool_calls,
                                            limits=args.limits, prepare_request=prepare, check_cancelled=active.check,
                                            task_tools=tool_scopes.get(scope), public_only=scope=="web",
                                            keep_latest_excerpt=args.profile=="general",
                                            history_bytes=args.history_bytes if args.history_bytes is not None else 8192,
                                            input_token_limit=args.input_token_limit,
                                            history_summary=args.history_summary,
                                            compaction=args.compaction,expected_calls=args.expected_calls,
                                            learn_skills=args.learn_skills,
                                            budget=4096 if args.profile=="general" else 1024,
                                            inspect=None if local_save else active.inspect, media=turn_media)
                            finally:
                                turn_media.cleanup()
                        if local_action and review_instruction(text):
                            return self.respond(200, {"ok": True, "answer": (turn["result"] or {}).get("text")})
                self.respond(200, {"ok": True})
            except ValueError as exc:
                self.respond(400, {"error": str(exc)})
            except sqlite3.Error:
                self.respond(503, {"error": "数据库操作未能确认，请刷新对话查看已保存的结果。"})
            except OSError:
                self.respond(503, {"error": "本机附件存储暂不可用。"})

    stopped = Event()
    def organize():
        with open_store(args.db, indexes=indexes) as background:
            first = True
            while not stopped.wait(1):
                try:
                    changed = consolidate(background)
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                        raise
                    continue
                if first or changed:
                    first = False
                    try:
                        precompute(background, stopped)
                    except InterruptedError:
                        continue
                    except Exception as exc:
                        # Optional work must not kill consolidation or log private text.
                        logging.getLogger(__name__).warning("Memory warmup skipped (%s)", type(exc).__name__)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        organizer = Thread(target=organize, name="evomind-memory", daemon=True)
        organizer.start()
        print(f"EvoMind · http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stopped.set()
            organizer.join()
