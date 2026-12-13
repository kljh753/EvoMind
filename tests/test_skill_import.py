import base64
import json
import sqlite3
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.skills.library import change_skill, library, migrate_library, skill_tool
from evomind.skills.skill_document import MAX_SKILL_BYTES, parse_skill_document
from evomind.storage.store import open_store


SKILL = b"""---
name: source-check
description: >-
  Verify sources in reports.
  Check the citation and date.
allowed-tools: Bash(*) read_file
metadata:
  version: 1.0
  marker: ""
---
# Review

Check the original report.
---
Then record the date.
"""


def upload(raw):
    return {"filename": "SKILL.md", "content": base64.b64encode(raw).decode("ascii")}


def test_parse_agent_skills_frontmatter_and_preserve_markdown_body():
    doc = parse_skill_document(SKILL)
    assert doc.frontmatter == {
        "name": "source-check",
        "description": "Verify sources in reports. Check the citation and date.",
        "allowed-tools": "Bash(*) read_file",
        "metadata": {"version": "1.0", "marker": ""},
    }
    assert doc.body.endswith("report.\n---\nThen record the date.\n")
    assert parse_skill_document(b"\xef\xbb\xbf" + SKILL.replace(b"\n", b"\r\n")) == doc
    assert parse_skill_document(b"---\nname: sample\ndescription: Sample\n---").body == ""


@pytest.mark.parametrize("raw", [
    b"# no frontmatter", b"---\nname: sample\n", b"\xff", b"\x00" + SKILL,
    b"x" * (MAX_SKILL_BYTES + 1), SKILL.replace(b"source-check", b"../tool"),
    SKILL.replace(b"source-check", b"source--check"), SKILL.replace(b"source-check", b"A"),
    SKILL.replace(b"source-check", b"x" * 65), SKILL.replace(b"metadata:", b"unknown:"),
    SKILL.replace(b"metadata:", b"name: duplicate\nmetadata:"),
    SKILL.replace(b"source-check", b"&source source-check"),
    SKILL.replace(b"source-check", b"!!python/object:demo {}"),
    SKILL.replace(b"version: 1.0", b"version: [1.0]"),
    b"---\nname: sample\ndescription: " + b"x" * 1025 + b"\n---",
])
def test_reject_invalid_skill_document(raw):
    with pytest.raises(ValueError, match="SKILL.md|YAML|name|description|metadata"):
        parse_skill_document(raw)


def test_imported_skill_preview_and_save_are_bound_to_the_document(tmp_path):
    path = tmp_path / "skills.db"
    with open_store(path) as store:
        with pytest.raises(ValueError, match="SKILL.md"):
            change_skill(store, "workspace", dict(upload(SKILL), action="preview_import", filename="archive.zip"))
        preview = change_skill(store, "workspace", dict(upload(SKILL), action="preview_import"))
        assert preview["frontmatter"]["allowed-tools"] == "Bash(*) read_file"
        assert not library(store)
        args = {"action": "import", "sha256": preview["sha256"]}
        with pytest.raises(ValueError, match="重新预览"):
            change_skill(store, "workspace", {**upload(SKILL + b"Changed"), **args})
        result = change_skill(store, "workspace", {**upload(SKILL), **args})
        same = change_skill(store, "workspace", {**upload(SKILL), **args})
        assert same == {**result, "created": False}
        different = SKILL + b"Same name, different document"
        other = parse_skill_document(different)
        with pytest.raises(ValueError, match="同名"):
            change_skill(store, "workspace", {**upload(different), **args, "sha256": other.sha256})
        assert not store.db.execute("SELECT 1 FROM events").fetchone()

    with open_store(path) as store:
        (row,) = library(store)
        assert (row["id"], row["origin"], row["source"], row["state"]) == (result["id"], "imported", None, "candidate")
        assert row["metadata"]["skill_md"].encode() == SKILL
        assert row["metadata"]["validation"] == "待独立验证" and json.loads(row["tools"]) == []
        with pytest.raises(ValueError, match="启用"):
            change_skill(store, "workspace", dict(id=row["id"], version=1, action="enable"))
        assert not skill_tool(store, "source-check", {}, {})
        assert not store.db.execute("PRAGMA foreign_key_check").fetchall()


def test_v22_import_migration_preserves_active_skill_versions_and_feedback(tmp_path):
    path = tmp_path / "legacy.db"
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}]}
    with open_store(path) as store:
        turn = run_turn(store, "legacy", "Review old source", lambda _: reply, turn_id=str(uuid4()), workspace=True)
        source = turn["run_id"]
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        # Restore the original v22 layout, before either companion table existed.
        db.execute("DROP TABLE method_controls")
        db.execute("DROP TABLE method_imports")
        db.execute("DROP TABLE method_feedback")
        db.execute("DROP TABLE method_versions")
        db.execute("DROP TABLE methods")
        migrate_library(db)
        db.execute("ALTER TABLE method_versions ADD COLUMN feedback_run INTEGER REFERENCES events(id)")
        db.execute("ALTER TABLE method_versions ADD COLUMN feedback_note TEXT")
        db.execute("ALTER TABLE method_versions ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
        db.execute("INSERT INTO methods VALUES (42,?,2,'enabled')", (source,))
        db.execute("""INSERT INTO method_versions
            VALUES (42,1,'review','source','Read the report','[]',NULL,NULL,'{}'),
                   (42,2,'review','source','Check the date','[]',?,'Check dates','{}')""", (source,))
        db.execute("INSERT INTO method_feedback VALUES (42,?,'Check dates')", (source,))
        db.execute("PRAGMA user_version=22")

    with open_store(path) as store:
        (row,) = library(store)
        assert (row["id"], row["origin"], row["source"], row["version"], row["state"]) == (42, "run", source, 2, "enabled")
        assert [version["version"] for version in row["versions"]] == [2, 1]
        assert row["versions"][0]["feedback_run"] == source
        assert tuple(store.db.execute("SELECT * FROM method_feedback").fetchone()) == (42, source, "Check dates")
        assert skill_tool(store, "source", {}, {})["read_skill"].handler("42")["steps"] == "Check the date"
        assert not store.db.execute("PRAGMA foreign_key_check").fetchall()
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 22
