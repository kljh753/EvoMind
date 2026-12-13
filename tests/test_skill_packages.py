import base64
import io
import json
import stat
import subprocess
import sys
import zipfile

import pytest

from evomind.skills.library import change_skill, library, skill_tool
from evomind.skills.packages import directory_upload
from evomind.storage.store import open_store


DOC = b"---\nname: check-source\ndescription: Verify report sources\n---\nRead the appendix.\n"


def pack(entries):
    file = io.BytesIO()
    with zipfile.ZipFile(file,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("test/SKILL.md", DOC)
        for name,raw in entries:
            z.writestr(name,raw)
    return {"filename":"test.zip","content":base64.b64encode(file.getvalue()).decode()}


def install(store,body):
    preview = change_skill(store,"s",{**body,"action":"preview_import"})
    item = change_skill(store,"s",{**body,"action":"import","sha256":preview["sha256"]})
    change_skill(store,"s",{"action":"enable","id":item["id"],"version":1,
                            "reviewed":True,"sha256":preview["sha256"]})
    return item["id"], preview


def test_package_resources_are_lazy_verified_and_never_executed(tmp_path):
    files = [("test/references/list.md",b"Appendix #8"),("test/scripts/x.py",b"raise RuntimeError('never run')")]
    with open_store(tmp_path/"a.db") as store:
        mid,preview = install(store,pack(files))
        assert len(preview["resources"])==2
        menu = skill_tool(store,"check-source",{}, {},session="s")
        assert set(menu)=={"read_skill","read_skill_resource"}
        assert "Appendix #8" not in repr(menu["read_skill"].declaration("read_skill"))
        resource = menu["read_skill_resource"].handler
        assert resource(str(mid),"references/list.md")["error"]=="read_skill_first"
        loaded = menu["read_skill"].handler(str(mid))
        assert "Read the appendix" in loaded["steps"] and "Appendix #8" not in loaded["steps"]
        assert resource(str(mid),"references/list.md")["text"]=="Appendix #8"
        assert resource(str(mid),"../../outside")["error"]=="resource_unavailable"
        assert "never run" in resource(str(mid),"scripts/x.py")["text"]
        bad = {**pack([(files[0][0],b"changed")]),"action":"import","sha256":preview["sha256"]}
        with pytest.raises(ValueError,match="重新预览"):
            change_skill(store,"s",bad)
        change_skill(store,"s",dict(id=mid,version=1,action="edit",skill_md=DOC.decode()+"\nUpdated."))
        assert library(store,"s")[0]["active_version"]==1
        assert "Updated" not in menu["read_skill"].handler(str(mid))["steps"]
    with open_store(tmp_path/"a.db") as store:
        row, = library(store,"s")
        change_skill(store,"s",dict(action="enable",id=mid,version=2,reviewed=True,sha256=row["metadata"]["sha256"]))
        assert "Updated" in skill_tool(store,"check-source",{}, {},session="s")["read_skill"].handler(str(mid))["steps"]
        file = tmp_path/"a.db.skills"/preview["resources"][0]["sha256"]
        file.write_bytes(b"corrupted")
        assert not library(store,"s")[0]["available"]
        assert not skill_tool(store,"check-source",{}, {},session="s")


@pytest.mark.parametrize("name",["test/../escape","test/.env","test/references/CON.txt",
                                 "C:/assets/README.md","test/scripts/binary.exe","test/other/file.md",
                                 "test/assets/../a.md","test//a.md","test/scripts\\file.py"])
def test_zip_names_are_data_not_paths(tmp_path,name):
    body = pack([(name,b"xx")])
    if "\\" in name:
        # Windows ZipFile.writestr normalizes backslashes. Preserve the actual hostile field.
        raw = base64.b64decode(body["content"]).replace(name.replace("\\","/").encode(),name.encode())
        assert raw.count(name.encode()) == 2
        body["content"] = base64.b64encode(raw).decode()
    with open_store(tmp_path/"a.db") as store:
        with pytest.raises(ValueError):
            change_skill(store,"s",dict(body,action="preview_import"))
        assert not library(store)
        assert not (tmp_path/"a.db.skills").exists()


def test_reject_links_collisions_excessive_expansion_and_sensitive_content(tmp_path):
    info = zipfile.ZipInfo("test/references/a.txt")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK|0o777)<<16
    with open_store(tmp_path/"a.db") as store:
        for entries in ([(info,b"../../source")],[("test/references/A.md",b"x"),("test/references/a.md",b"x")],
                        [("test/references/a.txt",b"x"*66000)],[("test/scripts/x.py",b"password='synthetic'")]):
            with pytest.raises(ValueError):
                change_skill(store,"s",dict(pack(entries),action="preview_import"))


def test_directory_cli_round_trip_and_optional_builtin(tmp_path):
    folder = tmp_path/"selected"
    folder.mkdir()
    (folder/"SKILL.md").write_bytes(DOC)
    (folder/"references").mkdir()
    (folder/"references"/"a.md").write_text("note")
    cmd = [sys.executable,"-B","-X","utf8","-m","evomind","--db",str(tmp_path/"a.db"),"skill"]
    def cli(*parts):
        return json.loads(subprocess.check_output([*cmd,*parts],encoding="utf8"))
    preview = cli("preview",str(folder))
    saved = cli("import",str(folder),"--sha256",preview["sha256"])
    assert saved["created"] and len(preview["resources"])==1
    assert cli("enable",str(saved["id"]),"--version","1","--sha256",preview["sha256"])["ok"]
    assert cli("builtin")["created"]
    with open_store(tmp_path/"a.db") as store:
        builtin,row = library(store)
        assert row["state"]=="enabled" and builtin["origin"]=="builtin"
        assert builtin["active_version"] is None
        assert len(directory_upload(folder)["files"])==2
