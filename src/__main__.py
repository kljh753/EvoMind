"""EvoMind 本地 CLI。数据库默认为 private/evomind.sqlite3。"""

import argparse
import json
import sqlite3
import sys
from functools import partial
from pathlib import Path
from uuid import uuid4

from evomind.core.chat import CHAT_PROFILES, chat, run_turn
from evomind.context.budget import DEFAULT_INPUT_TOKEN_LIMIT
from evomind.context.limits import TurnLimits
from evomind.context.builder import build_context, session_context
from evomind.context.checkpoint import checkpoint_options, load_checkpoint, save_checkpoint, unresolved_calls
from evomind.memory.history import change_access
from evomind.llm.deepseek_client import DeepSeekClient, budget_status
from evomind.llm.deepseek_transport import load_key
from evomind.core.models import ModelProtocolError, paper_author_script
from evomind.memory.center import initialize_memory, memory_mode, set_mode
from evomind.memory.policy import STRATEGIES, policy_state
from evomind.memory.citations import answer_memories
from evomind.memory.notes import scope_for
from evomind.memory.review import describe, reviews, review_instruction
from evomind.core.runtime import run
from evomind.tools.catalog import query_registry
from evomind.tools.workspace import task_registries
from evomind.skills.learning import learn, list_skills, load_skill
from evomind.skills.library import change_skill, library
from evomind.storage.store import open_store
from evomind.storage.values import MEMORY_TYPES, normalized


def replay_transport(path):
    replies = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(replies, list):
        raise ValueError("回放文件需要包含按调用顺序排列的 Chat Completions 回复数组")
    recorded = iter(replies)

    def replay(_payload):
        try:
            return next(recorded)
        except StopIteration:
            raise ModelProtocolError("离线回放已用完，请检查回复数量和工具往返次数。") from None

    return replay


def network_client(store, args):
    if args.deepseek:
        if args.budget_usd is None:
            raise ValueError("真实模型调用需要显式指定 --budget-usd，本库所有会话共享该额度")
        limit = 12 if args.max_requests is None else args.max_requests
        client = DeepSeekClient(store, load_key(), args.budget_usd, limit, max_output=args.output_tokens)
        print("DeepSeek 联网模式，沿用本库共享预算。", file=sys.stderr)
        return client
    if args.budget_usd is not None or args.max_requests is not None:
        raise ValueError("模型预算参数仅供 --deepseek 模式使用")


def terminal_chat(store, args, complete):
    scopes = task_registries(args)
    if len(scopes)>1:
        raise ValueError("CLI 每轮只能选择只读目录或任务目录。")
    tools = next(iter(scopes.values()),None)
    client = network_client(store, args)
    if args.profile != "legacy":
        initialize_memory(store, "auto" if args.auto_memory else ("review" if args.memory_candidates else "off"))
    if args.replay is not None:
        complete = replay_transport(args.replay)
        print("离线回放 · 回复来自文件。", file=sys.stderr)

    def submit(text):
        if client is None and complete is None and review_instruction(text) is None:
            raise ValueError("当前未启用模型传输。使用 chat --replay 文件 回放，或选择获准的模型传输。")
        turn_id = uuid4().hex
        print(f"回合 {turn_id}", file=sys.stderr, flush=True)
        transport = partial(client.complete, session=args.session, turn_id=turn_id) if client else complete
        turn = run_turn(store, args.session, text, transport, turn_id=turn_id, memory_candidates=args.memory_candidates,
                        auto_memory=args.auto_memory, profile=args.profile, history_bytes=args.history_bytes,
                        input_token_limit=args.input_token_limit, history_summary=args.history_summary, workspace=True,
                        task_tools=tools,limits=args.limits,
                        compaction=args.compaction, expected_calls=args.expected_calls,learn_skills=args.learn_skills,
                        max_tool_calls=(8 if tools else 3) if args.max_tool_calls is None else args.max_tool_calls,
                        prepare_request=client.prepare if client else None)
        print(turn["result"]["text"])
        if args.learn_skills:
            from evomind.skills.optimizer import decision
            receipt = decision(store,args.session,turn_id)
            if receipt:
                print("技能复盘 · "+json.dumps(receipt,ensure_ascii=False),file=sys.stderr)
        references = answer_memories(store, args.session, turn)
        for cited, label in ((True, "引用记忆"), (False, "已提供给模型，未声明引用")):
            labels = [f"{r['topic']} #{r['id']}" for r in references if r["cited"] == cited]
            if labels:
                print(label + " · " + "、".join(labels), file=sys.stderr)
        extraction = turn["memory_extraction"]
        if extraction and extraction["status"] == "complete":
            print(f"记忆候选 {len(extraction['candidates'])} 条，详见本回合记录。", file=sys.stderr)
            current = reviews(store, args.session, source_turn=turn_id)
            pending = [r for r in current if r["status"] == "pending"]
            if pending:
                print(describe(pending), file=sys.stderr)
            for row in current:
                if row["status"] == "automatic":
                    print(f"已自动记住「{row['topic']}」（版本 #{row['memory_id']}）。", file=sys.stderr)
        elif extraction and extraction["status"] == "failed":
            print(f"答复已保存。记忆提取失败：{extraction['error']}。", file=sys.stderr)
        if turn["status"] == "failed":
            print(f"停止原因 {turn['result']['stop_reason']}", file=sys.stderr)
        return 0 if turn["status"] == "completed" else 1

    if args.text is not None:
        return submit(args.text)
    print("输入 /exit 或发送 EOF 退出。", file=sys.stderr)
    while True:
        try:
            line = input("你 > " if sys.stdin.isatty() else "")
        except EOFError:
            return 0
        if line.strip() == "/exit":
            return 0
        if line.strip():
            submit(line)


def main(argv=None, *, complete=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evomind", description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("private/evomind.sqlite3"))
    parser.add_argument("--session", default="default", help="单用户工作区内的会话名称")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sessions", help="列出已有记录的会话")
    commands.add_parser("projection",help="查看当前会话仍获授权的已提交摘要")
    access = commands.add_parser("history-access", help="只授权已有回合、撤销授权或排除指定来源")
    access.add_argument("action", choices=("grant","revoke","block"))
    access.add_argument("--source", type=int)
    commands.add_parser("note", help="只记入当前会话").add_argument("text")
    conversation = commands.add_parser("chat", help="执行一个 Runtime 回合，省略消息可连续对话")
    conversation.add_argument("text", nargs="?")
    web = commands.add_parser("web", help="打开本机聊天客户端服务")
    web.add_argument("--port", type=int, default=8765, help="本机监听端口，0 为自动选择")
    web.add_argument("--public-web", action="store_true", help="允许单独的公开资料查询回合使用 GitHub、Crossref 和公开 HTTPS")
    chat_options(conversation)
    chat_options(web)
    commands.add_parser("usage", help="查看本库累计模型用量、预留与回执")
    add_local_commands(commands)
    args = parser.parse_args(argv)
    return execute_command(parser, args, complete)


def chat_options(conversation):
    conversation.add_argument("--read-root",type=Path,help="授权本机只读目录，所选文本可送给当前模型")
    conversation.add_argument("--work-root",type=Path,help="授权专用任务目录的读写，允许创建和精确编辑文本")
    conversation.add_argument("--wasi-python",type=Path,help="开启受限执行，传入受支持的 CPython WASI ZIP")
    conversation.add_argument("--execution-seconds",type=int,default=15,help="每个隔离进程的时间上限")
    conversation.add_argument("--profile", choices=CHAT_PROFILES, default="general",
                              help="general 通用聊天；research 挂载示范索引；其他配置用于对照实验")
    conversation.add_argument("--history-bytes", type=int, help="独立对话历史额度，省略则沿用共享证据额度")
    conversation.add_argument("--input-token-limit", type=int, default=DEFAULT_INPUT_TOKEN_LIMIT,
                              help=f"本地估算输入 Token 上限，默认 {DEFAULT_INPUT_TOKEN_LIMIT}")
    conversation.add_argument("--history-summary", action="store_true",
                              help="超限裁剪后，为获原文授权的本会话旧问答保留可回读线索")
    conversation.add_argument("--compaction",choices=("off","fixed","adaptive"),default="off",
                              help="显式允许使用额外模型请求为授权历史生成可恢复摘要")
    conversation.add_argument("--expected-calls",type=int,help="自适应摘要估计的后续调用数")
    mode = conversation.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="离线读取 Chat Completions 回复数组")
    mode.add_argument("--deepseek", action="store_true", help="使用已授权预算向 DeepSeek 发送对话")
    conversation.add_argument("--budget-usd", help="本库累计美元峰值估算额度")
    conversation.add_argument("--max-requests", type=int, help="本库累计请求次数，默认 12")
    conversation.add_argument("--context-window", type=int, help="输入和预留输出共享的窗口上限")
    conversation.add_argument("--output-tokens", type=int, default=512, help="为每次请求预留的输出 Token")
    conversation.add_argument("--max-turn-tokens", type=int, help="单回合累计输入和输出 Token 上限")
    conversation.add_argument("--max-tool-calls", type=int, help="本轮可分派工具的次数，0 为禁用")
    conversation.add_argument("--turn-seconds", type=int, default=120, help="到期后停止新分派，默认 120 秒")
    conversation.add_argument("--memory-candidates", action="store_true", help="每个成功回合追加一次无工具的记忆候选提取")
    conversation.add_argument("--auto-memory", action="store_true", help="启用提取并允许自动保存明确自述的新计划或偏好")
    conversation.add_argument("--learn-skills",action="store_true",help="允许使用额外模型请求复盘工具轨迹，仅生成候选")


def add_local_commands(commands):
    settings = commands.add_parser("memory-settings", help="查看或明确修改工作区的记忆读写策略")
    settings.add_argument("--mode", choices=("off","review","auto"))
    settings.add_argument("--strategy", choices=STRATEGIES)
    commands.add_parser("baseline", help="原本地规则问答与显式记忆指令").add_argument("text")
    commands.add_parser("history", help="查看当前会话记录和执行轨迹").add_argument("--limit", type=int, default=20)
    turn = commands.add_parser("turn", help="按编号查看当前会话的原话、回合状态及 Runtime 轨迹")
    turn.add_argument("turn_id")
    turn.add_argument("--events", action="store_true", help="读取当前会话已提交的增量回合事件")
    checkpoint = commands.add_parser("checkpoint", help="保存或查看当前会话的任务检查点")
    checkpoint_actions = checkpoint.add_subparsers(dest="checkpoint_action", required=True)
    checkpoint_actions.add_parser("show", help="读取仍获授权的最新检查点")
    checkpoint_actions.add_parser("list", help="列出获准接续的任务和当前会话需核对的分派")
    save = checkpoint_actions.add_parser("save", help="显式保存目标、约束原话和下一步")
    save.add_argument("--source", type=int, required=True, help="获准的当前会话回合来源号")
    save.add_argument("--goal", required=True)
    save.add_argument("--constraint", action="append", required=True, help="来源中的用户原话，可重复指定")
    save.add_argument("--next-step", required=True)
    save.add_argument("--base-version", type=int, default=0, help="首次保存用 0，更新时用当前版本")
    save.add_argument("--progress", default="")
    save.add_argument("--blockers", default="")
    save.add_argument("--state", choices=("active","blocked","done"),default="active")
    project = commands.add_parser("project", help="运行离线论文查询并保存轨迹")
    project.add_argument("project_id")
    project.add_argument("--use-skill", action="store_true", help="检索并使用当前会话的已验证作者查询技能")
    commands.add_parser("learn", help="从本会话成功示范提取并验证作者查询技能").add_argument("run_id", type=int)
    commands.add_parser("skills", help="列出当前作用域的技能库及本会话作者查询原型")
    skill = commands.add_parser("skill",help="预览、管理和验证技能")
    actions = skill.add_subparsers(dest="action",required=True)
    actions.add_parser("builtin",help="添加内置修复流程候选")
    for name in ("preview","import"):
        item = actions.add_parser(name)
        item.add_argument("path",type=Path)
        if name=="import":
            item.add_argument("--sha256",required=True,help="预览返回的包摘要")
    for name in ("enable","disable","lock","unlock","reject","restore","validate","feedback"):
        item = actions.add_parser(name)
        item.add_argument("id",type=int)
        item.add_argument("--version",type=int,required=True)
        if name=="enable":
            item.add_argument("--sha256",help="显式审核导入或内置技能后填写对应摘要")
        if name=="restore":
            item.add_argument("--target",type=int,required=True)
        if name=="feedback":
            item.add_argument("--run",type=int,required=True)
            item.add_argument("--note",required=True)
        if name=="validate":
            item.add_argument("--suite",type=Path,required=True)
            transport = item.add_mutually_exclusive_group(required=True)
            transport.add_argument("--replay",type=Path)
            transport.add_argument("--deepseek",action="store_true")
            item.add_argument("--budget-usd")
            item.add_argument("--max-requests",type=int)
            item.add_argument("--output-tokens",type=int,default=512)
    remember = commands.add_parser("remember", help="确认或纠正一项跨会话记忆")
    remember.add_argument("topic")
    remember.add_argument("value")
    remember.add_argument("--type", choices=MEMORY_TYPES, default="fact")
    remember.add_argument("--valid-until", help="阶段性偏好的截止时间，使用带时区的 ISO 格式")
    commands.add_parser("versions", help="按写入顺序查看某主题的来源和版本").add_argument("topic")
    commands.add_parser("forget", help="删除指定主题的全部记忆版本").add_argument("topic")
    search = commands.add_parser("memories", help="按关键词检索当前记忆，省略关键词可列出全部")
    search.add_argument("keyword", nargs="?", default="")
    ask = commands.add_parser("ask", help="按主题或已支持的改写问法检索，返回值及来源")
    ask.add_argument("query")
    ask.add_argument("--at", help="查询指定时刻已知的信息，ISO 8601 时间须含时区")
    ask.add_argument("--mode", choices=("memory", "window"), default="memory")
    ask.add_argument("--window", type=int, default=4)
    ask.add_argument("--budget", type=int, default=1024, help="证据 UTF-8 字节上限")
    ask.add_argument("--explain", action="store_true")
    preview = commands.add_parser("context", help="预览提供给模型的证据和当前会话片段")
    preview.add_argument("query")
    preview.add_argument("--at", help="只选取指定历史时刻及以前的记录")
    preview.add_argument("--window", type=int, default=4)
    preview.add_argument("--budget", type=int, default=1024)


def manage_skill(store,args):
    if args.action=="validate":
        from evomind.skills.gate import validate
        with args.suite.open("rb") as f:
            raw = f.read(65537)
        return validate(store,args.session,args.id,args.version,raw,client=network_client(store,args),
                        replay=replay_transport(args.replay) if args.replay else None)
    if args.action in ("preview","import"):
        from evomind.skills.packages import directory_upload
        body = directory_upload(args.path)
        body["action"] = "preview_import" if args.action=="preview" else "import"
        body["sha256"] = getattr(args,"sha256",None)
    else:
        body = vars(args).copy()
        body["reviewed"] = bool(body.get("sha256"))
    return change_skill(store,args.session,body) or {"ok":True}


def execute_command(parser, args, complete):
    if getattr(args, "history_bytes", None) is not None and args.history_bytes < 0:
        parser.error("历史字节额度不能为负")
    if getattr(args, "input_token_limit", DEFAULT_INPUT_TOKEN_LIMIT) <= 0:
        parser.error("输入 Token 上限必须为正整数")
    if not args.session.strip():
        parser.error("会话名不能为空")

    try:
        if args.command in ("chat", "web"):
            if args.max_tool_calls is not None and args.max_tool_calls < 0:
                raise ValueError("工具次数不能为负数。")
            if args.expected_calls is not None and args.expected_calls<1:
                raise ValueError("预估后续调用次数须为正整数。")
            args.limits = TurnLimits(args.context_window, args.output_tokens, args.max_turn_tokens, args.turn_seconds)
        if args.command == "web":
            from evomind.web.server import serve
            with open_store(args.db) as store:
                network_client(store, args)
            serve(args, replay_transport(args.replay) if args.replay else complete)
            return 0
        with open_store(args.db) as store:
            if args.command == "memory-settings":
                if args.mode or args.strategy:
                    set_mode(store, args.mode or memory_mode(store, "off"), args.strategy)
                data = {"mode": memory_mode(store, "off"), "strategy": policy_state(store)["strategy"]}
            elif args.command == "sessions":
                data = store.sessions()
            elif args.command == "skill":
                data = manage_skill(store,args)
            elif args.command == "projection":
                from evomind.context.epochs import load_projection
                data = load_projection(store,args.session)
            elif args.command == "history-access":
                change_access(store, args.session, args.action, args.source)
                data = {"session":args.session,"action":args.action}
            elif args.command == "usage":
                data = budget_status(store)
            elif args.command == "chat":
                return terminal_chat(store, args, complete)
            elif args.command == "baseline":
                print(chat(store, args.session, args.text))
                return 0
            elif args.command == "note":
                data = {"id": store.note(args.session, args.text)}
            elif args.command == "checkpoint":
                if args.checkpoint_action == "save":
                    data = save_checkpoint(store, args.session, goal=args.goal, constraints=args.constraint,
                                           next_step=args.next_step, source=args.source, base_version=args.base_version,
                                           progress=args.progress, blockers=args.blockers, state=args.state)
                elif args.checkpoint_action == "list":
                    data = dict(tasks=checkpoint_options(store,args.session),
                                unresolved=unresolved_calls(store,args.session))
                else:
                    data = load_checkpoint(store, args.session)
            elif args.command == "turn" and args.events:
                data = store.turn_events(args.session, args.turn_id)
            elif args.command == "turn":
                data = store.turn(args.session, args.turn_id)
                decisions = reviews(store, args.session, source_turn=args.turn_id)
                if decisions:
                    data["reviews"] = [{k: row[k] for k in ("id", "status", "decision_turn", "memory_id")} for row in decisions]
            elif args.command == "history":
                data = store.history(args.session, args.limit)
                for event in data:
                    if event["trace"]:
                        event["trace"] = json.loads(event["trace"])
            elif args.command == "project":
                skill_id, model = load_skill(store, args.session) if args.use_skill else (None, paper_author_script)
                result = run(args.project_id, model, registry=query_registry())
                event = store.save_run(args.session, args.project_id, result, skill_id=skill_id)
                data = {"id": event, "answer": result.text, "stop_reason": result.stop_reason}
                if skill_id is not None:
                    data["skill_id"] = skill_id
            elif args.command == "learn":
                data = learn(store, args.session, args.run_id)
            elif args.command == "skills":
                data = library(store, args.session)
                data.extend(dict(row, origin="author-prototype") for row in list_skills(store, args.session))
            elif args.command == "remember":
                data = {"source_id": store.remember(args.session, args.topic, args.value, args.type,
                                                       valid_until=args.valid_until)}
            elif args.command == "versions":
                data = store.versions(args.topic, scope=scope_for(store, args.session))
            elif args.command == "forget":
                data = {"deleted_versions": store.forget(args.topic, scope=scope_for(store, args.session))}
            elif args.command == "memories":
                keyword = normalized(args.keyword)
                data = [r for r in store.current(scope=args.session, agent_use=True, include_conditions=True)
                        if keyword in r["subject"] or keyword in normalized(r["value"])]
            elif args.command == "ask":
                context = build_context(store, args.session, args.query, mode=args.mode, window=args.window,
                                        budget=args.budget, at=args.at)
                if not args.explain:
                    print(context.answer())
                    return 0
                data = {"answer": context.answer(), "facts": context.facts, "context_bytes": context.size,
                        "omitted": context.omitted, "matched_by": context.matched_by,
                        "ambiguous_topics": context.ambiguous_topics}
            elif args.command == "context":
                selected = session_context(store, args.session, args.query, window=args.window, budget=args.budget,
                                           at=args.at)
                data = {"memory": selected.memory.facts, "recent": selected.recent, "evidence_bytes": selected.size,
                        "omitted_memory": selected.memory.omitted, "omitted_recent": selected.omitted_recent}
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"EvoMind：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
