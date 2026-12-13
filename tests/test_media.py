import base64
import io
import json
import wave
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.history import change_access
from evomind.skills.library import change_skill, library
from evomind.multimodal import media
from evomind.storage.projects import manage
from evomind.storage.store import open_store

Image = pytest.importorskip("PIL.Image")
av = pytest.importorskip("av")


def fixtures():
    image = io.BytesIO()
    picture = Image.new("RGB",(320,240),"#17675c")
    picture.paste("#f69739",(120,70,250,195))
    picture.save(image,format="PNG")
    wav = io.BytesIO()
    with wave.open(wav,"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"))
        f.writeframes(b"\0" * 16000)
    video = io.BytesIO()
    with av.open(video,"w",format="mp4") as container:
        stream = container.add_stream("libx264",rate=10)
        stream.width, stream.height,stream.pix_fmt=320,240,"yuv420p"
        audio = container.add_stream("aac",rate=16000)
        audio.layout = "mono"
        for _ in range(10):
            container.mux(stream.encode(av.VideoFrame.from_image(picture)))
        frame = av.AudioFrame(format="s16",layout="mono",samples=16000)
        frame.sample_rate = 16000
        frame.planes[0].update(b"\0" * 32000)
        container.mux(audio.encode(frame))
        container.mux(audio.encode(None))
        container.mux(stream.encode(None))
    return {"橙色方块.png":image.getvalue(),"本机录音.wav":wav.getvalue(),"方块短片.mp4":video.getvalue()}


def uploads(files):
    return [{"name":n,"data":base64.b64encode(d).decode()} for n,d in files.items()]


def reply(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def request(name, **args):
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"type":"function","id":name,"function":{"name":name,"arguments":json.dumps(args)}}]}}]}


def test_media_storage_recall_permissions_and_transcript(tmp_path):
    path = tmp_path/"test.db"
    folder = media.root(path)
    files = fixtures()
    turn = str(uuid4())
    with open_store(path) as store:
        set_mode(store,"review","simple")
        source = media.TurnMedia(store,folder,"source",turn,uploads(files),False)
        result = run_turn(store,"source","合成资料",lambda _:reply("已保存"),turn_id=turn,workspace=True,media=source)
        rows = media.listing(store,session="source",turn_id=turn)
        assert [row["mime"] for row in rows] == ["image/png","audio/wav","video/mp4"]
        assert all((folder/row["id"]).is_file() for row in rows)
        store_id = rows[0]["id"]
        from evomind.memory.evidence import resolve_evidence
        ref = {"kind":"attachment","id":store_id,"source":result["run_id"]}
        resolved = resolve_evidence(store,"source",ref)
        assert resolved["mime"] == "image/png" and "file" not in resolved and "transcript" not in resolved
        assert resolve_evidence(store,"new",ref) is None
        assert resolve_evidence(store,"source",{**ref,"sha256":"0"*64}) is None
        assert result["run_id"] == rows[0]["source"]
        assert len(media.stills(files["方块短片.mp4"])) == 6
        assert media.speech_wav(files["方块短片.mp4"],"video/mp4").startswith(b"RIFF")
        wav_id = rows[1]["id"]
        receipt = media.transcribe(store,folder,wav_id,"test",post=lambda *_:dict(text="主机代号青松",duration_ms=500,request_id="test"))
        assert receipt["text"] == "主机代号青松"

    with open_store(path) as store:
        change_access(store,"source","grant")
        assert resolve_evidence(store,"new",ref)["sha256"] == resolved["sha256"]
        turn = str(uuid4())
        reader = media.TurnMedia(store,folder,"new",turn,[],True)
        assert reader.search("青松")["items"][0]["id"] == wav_id
        calls = iter([request("search_media",query="橙色"),request("read_media",attachment=store_id),reply("橙色方块，来源 #1")])
        payloads = []
        def provider(payload):
            payloads.append(payload)
            return next(calls)
        result = run_turn(store,"new","核对方块",provider,turn_id=turn,workspace=True,media=reader,inspect=lambda *_:None)
        last = payloads[-1]["messages"][-1]
        assert last["tool_call_id"]=="read_media" and last["content"][1]["type"]=="image_url"
        assert result["result"]["context"]["media"][0]["id"] == store_id
        assert "base64" not in json.dumps(result,ensure_ascii=False)
        project = manage(store,"new",{"action":"create","name":"隔离"})["id"]
        manage(store,"new",{"action":"move","id":project})
        assert reader.read(store_id).get("error") == "attachment_unavailable"
        change_access(store,"source","revoke")
        reader = media.TurnMedia(store,folder,"other","x",[],True)
        assert reader.search("青松")["items"] == []
        media.change(store,folder,{"id":store_id,"action":"delete"})
        assert not (folder/store_id).exists()
        assert len(media.listing(store))==2


def test_attachment_validation_does_not_trust_extension(tmp_path):
    with open_store(tmp_path/"test.db") as store:
        with pytest.raises(ValueError,match="无法识别"):
            media.TurnMedia(store,tmp_path,"a","turn",uploads({"fake.png":b"<svg />"}),False)
        with pytest.raises(ValueError,match="名称"):
            media.TurnMedia(store,tmp_path,"a","turn",uploads({"../picture.png":b"bad"}),False)


def test_attachment_search_rank_filters_and_excerpts(tmp_path):
    path = tmp_path / "workspace.db"
    folder = media.root(path)
    wav = fixtures()["本机录音.wav"]
    now = datetime(2026, 12, 1, tzinfo=UTC)
    with open_store(path, clock=lambda: now) as store:
        store.begin_turn("elsewhere", str(uuid4()), "先登记其他项目会话")
        project = manage(store, "elsewhere", {"action": "create", "name": "其他项目"})["id"]
        manage(store, "elsewhere", {"action": "move", "id": project})
        set_mode(store, "review", "simple")

        def save(session, description, transcript):
            turn = str(uuid4())
            attachment = media.TurnMedia(store, folder, session, turn, uploads({"会议纪要.wav": wav}), False)
            run_turn(store, session, "保存会议", lambda _: reply("已保存"), turn_id=turn, workspace=True, media=attachment)
            item, = media.listing(store, session=session, turn_id=turn)
            media.change(store, folder, {"id": item["id"], "action": "describe", "description": description})
            media.transcribe(store, folder, item["id"], "test", post=lambda *_: {
                "text": transcript, "duration_ms": 500, "request_id": "test",
            })
            change_access(store, session, "grant")
            return item

        saved = save("technical", "发布核对", "无关前言 " * 1000 + "代号 Cedar Seven，先做回归。")
        now = datetime(2026, 12, 2, tzinfo=UTC)
        other = save("operations", "发布核对", "主持人介绍会议日程。")
        save("elsewhere", "发布核对", "Cedar Seven 不在当前项目。")
        reader = media.TurnMedia(store, folder, "new", str(uuid4()), [], False)

        hits = reader.search("会议纪要 发布核对 cedar SEVEN", kind="audio")["items"]
        assert [hit["id"] for hit in hits] == [saved["id"], other["id"]]
        assert "先做回归" in hits[0]["transcript"] and len(hits[0]["transcript"]) <= 302
        assert "先做回归" in reader.read(saved["id"], query="Cedar Seven")["items"][0]["transcript"]
        assert reader.search("会议纪要", kind="image")["items"] == []
        assert reader.search("Cedar", session="elsewhere")["items"] == []
        assert reader.search("会议纪要", session="technical", since="2026-12-02T00:00:00Z")["items"] == []
        assert reader.search("会议纪要", until="2026-12-01T12:00:00Z")["items"][0]["id"] == saved["id"]
        assert reader.search("Cedar", since="2026-12-02T00:00:00Z", until="2026-12-01T00:00:00Z")["error"] == "invalid_time"
        change_access(store, "technical", "revoke")
        assert reader.read(saved["id"], query="Cedar")["error"] == "attachment_unavailable"
        media.change(store, folder, {"id": other["id"], "action": "delete"})
        assert reader.search("会议纪要")["items"] == []


def test_media_skill_is_learned_and_reused_on_new_attachment(tmp_path):
    path = tmp_path / "workspace.db"
    folder = media.root(path)
    image = fixtures()["橙色方块.png"]
    with open_store(path) as store:
        set_mode(store, "review", "simple")

        def save(session, name):
            turn = str(uuid4())
            uploaded = media.TurnMedia(store, folder, session, turn, uploads({name: image}), False)
            run_turn(store, session, "保存截图", lambda _: reply("已保存"), turn_id=turn, workspace=True, media=uploaded)
            change_access(store, session, "grant")
            item, = media.listing(store, session=session, turn_id=turn)
            return item["id"]

        first = save("first", "白桦.png")
        second = save("second", "青松.png")

        def recall(session, question, replies, *, session_only=False):
            turn = str(uuid4())
            reader = media.TurnMedia(store, folder, session, turn, [], False)
            iterator = iter(replies)
            payloads = []

            def provider(payload):
                payloads.append(payload)
                return next(iterator)

            row = run_turn(store, session, question, provider, turn_id=turn, workspace=True, media=reader,
                           session_only=session_only)
            return row, payloads

        invalid, _ = recall("bad", "历史附件 白桦", [
            request("search_media", query="白桦"), request("read_media", attachment=second), reply("读完。"),
        ])
        with pytest.raises(ValueError, match="本轮搜索结果"):
            change_skill(store, "bad", {"action": "extract", "source": invalid["run_id"]})

        demo, _ = recall("demo", "历史附件 白桦", [
            request("search_media", query="白桦"), request("read_media", attachment=first), reply("来自第一份截图。"),
        ])
        change_skill(store, "demo", {"action": "extract", "source": demo["run_id"]})
        row, = library(store)
        assert row["state"] == "candidate"
        assert "白桦" not in row["steps"] and first not in row["steps"]
        change_skill(store, "demo", {"action": "enable", "id": row["id"], "version": 1})
        new, payloads = recall("new", "帮我找截图，青松项目那份", [
            request("read_skill", skill=str(row["id"])), request("search_media", query="青松", kind="image"),
            request("read_media", attachment=second, query="青松"), reply("来自第二份截图。"),
        ])
        assert new["result"]["stop_reason"] == "final_answer"
        assert new["result"]["context"]["used_skill"] == {"id": row["id"], "version": 1}
        assert new["result"]["context"]["media_refs"] == [second]
        assert all(first not in json.dumps(p) for p in payloads)
        _, restricted = recall("private", "帮我找截图", [reply("本轮仅使用当前对话。")], session_only=True)
        assert not {"read_skill", "search_media", "read_media"} & {
            tool["function"]["name"] for tool in restricted[0].get("tools", ())
        }
        media.change(store, folder, {"id": first, "action": "delete"})
        _, after = recall("after", "帮我找截图", [reply("需要核对来源。")])
        assert "read_skill" not in {tool["function"]["name"] for tool in after[0].get("tools", ())}


if __name__ == "__main__":
    import sys
    folder = Path(sys.argv[1])
    for name,data in fixtures().items():
        (folder/name).write_bytes(data)
