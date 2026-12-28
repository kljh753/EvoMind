"""Explicit task directory. No delete, rename, unconstrained patch or host shell operation."""

import hashlib
import os
import re
import shlex
import stat
import tempfile
from pathlib import Path
from threading import Lock

from .executor import ToolFailure
from .files import LocalFiles, allowed_name, link_like, redact
from .spec import ToolSpec


WRITES = frozenset({"create_file","edit_file"})
EXECUTES = frozenset({"run_python","run_tests","run_shell"})
_LOCK = Lock()
MAX_WRITE = 128 * 1024


def _validate_text(text):
    if (not text.strip() or "\x00" in text or "PRIVATE KEY-----" in text or redact(text) != text
            or len(text.encode("utf8")) > MAX_WRITE):
        raise ToolFailure("unsafe_content","仅支持不含敏感数据的非空 UTF-8 文本，最多 128 KiB。")


class Workspace(LocalFiles):
    def __init__(self, root, *, runner=None, database=None):
        if link_like(Path(root).lstat()):
            raise ValueError("任务目录不能是链接。")
        super().__init__(root)
        if database:
            db = Path(database).resolve()
            if db.is_relative_to(self.root) or any(
                    self.root.is_relative_to(db.with_name(db.name+suffix))
                    for suffix in (".media",".skills",".artifacts")):
                raise ValueError("请把任务目录和 EvoMind 数据库及配套目录分开。")
        self.runner = runner

    def target(self, path):
        parent, _, name = path.rpartition("/")
        if (not name or path.startswith("/") or "\\" in path or len(path)>240
                or any(ord(c)<32 for c in path) or not allowed_name(name)
                or not self.text_allowed(Path(name))):
            raise ToolFailure("path_denied","仅可指定授权目录内受支持的文本文件。")
        folder = self.locate(parent or ".")
        if not folder.is_dir():
            raise ToolFailure("not_directory","目标目录不存在。")
        return folder / name

    def create(self, path, content=None):
        if content is None:
            raise ToolFailure("invalid_arguments","需要 path 和 content。")
        _validate_text(content)
        raw = content.encode("utf8")
        with _LOCK:
            target = self.target(path)
            try:
                with target.open("xb") as f:
                    f.write(raw)
            except FileExistsError:
                raise ToolFailure("already_exists","不能覆盖已有文件。") from None
            if self.raw_text(path)[1] != hashlib.sha256(raw).hexdigest():
                raise ToolFailure("verification_failed","创建后校验失败，请核对实际文件。")
        return {"status":"created","path":path,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}

    def edit(self, path, old=None, new=None, sha256=None):
        if not old or new is None or old == new or not re.fullmatch("[0-9a-f]{64}", sha256 or ""):
            raise ToolFailure("invalid_arguments","需要 path、唯一原文 old、替换文字 new 和读取时的 sha256。")
        with _LOCK:
            target = self.target(path)
            text, digest, bom = self.raw_text(path)
            if sha256 != digest:
                raise ToolFailure("stale_file","文件版本已变化，请先重新读取。")
            _validate_text(text)
            eol = "\r\n" if "\r\n" in text and "\n" not in text.replace("\r\n","") else "\n"
            old, new = (v.replace("\r\n","\n").replace("\n",eol) for v in (old,new))
            if text.find(old) < 0 or text.find(old) != text.rfind(old):
                raise ToolFailure("not_unique","需要包含足够上下文且唯一匹配的原文。")
            changed = text.replace(old,new,1)
            _validate_text(changed)
            raw = changed.encode("utf-8-sig" if bom else "utf8")
            expected = target.stat()
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".evomind-",delete=False) as f:
                temp = Path(f.name)
                f.write(raw)
            try:
                os.chmod(temp,stat.S_IMODE(expected.st_mode) & 0o777)
                if (target != self.target(path) or not os.path.samestat(expected,target.stat())
                        or self.raw_text(path)[1] != sha256):
                    raise ToolFailure("stale_file","文件已变化，取消替换。")
                os.replace(temp,target)
            finally:
                temp.unlink(missing_ok=True)
            updated = hashlib.sha256(raw).hexdigest()
            if self.raw_text(path)[1] != updated:
                raise ToolFailure("verification_failed","替换后校验失败，请核对实际文件。")
        return {"status":"edited","path":path,"previous_sha256":digest,"sha256":updated,"bytes":len(raw)}

    def shell(self, command):
        """A small literal command language. No expansion, chaining, redirection or shell subprocess."""
        if len(command)>320 or any(c in command for c in "\r\n\x00;&|`$<>()\\"):
            raise ToolFailure("command_denied","仅支持单个白名单命令，不支持串联、重定向或变量。")
        try:
            parts = shlex.split(command)
        except ValueError:
            parts = []
        if parts == ["pwd"]:
            out = "."
        elif parts and parts[0]=="ls" and len(parts)<=2:
            listing = self.list(parts[1] if len(parts)==2 else ".")
            out = "\n".join(r["path"] for r in listing["items"])
            if listing["truncated"]:
                out += "\n…"
        elif len(parts)==2 and parts[0] in ("cat","head","tail"):
            text,_,_ = self.raw_text(parts[1])
            lines = redact(text).splitlines()
            out = "\n".join(lines[:10] if parts[0]=="head" else lines[-10:] if parts[0]=="tail" else lines)
        elif len(parts)==3 and parts[:2]==["wc","-l"]:
            out = str(len(self.raw_text(parts[2])[0].splitlines()))
        elif len(parts)==3 and parts[0]=="grep":
            hits = self.search_content(parts[1],parts[2])
            out = "\n".join(f"{i['line']}:{i['text']}" for i in hits["items"])
            if not out:
                return {"exit_code":1,"stdout":"","stderr":"","timed_out":False}
        else:
            raise ToolFailure("command_denied","只允许 pwd、ls、cat、head、tail、wc -l、grep。")
        return {"exit_code":0,"stdout":out[:10000],"stderr":"","timed_out":False,"truncated":len(out)>10000}

    def execute(self, path, *, tests=False):
        if not self.runner:
            raise ToolFailure("sandbox_unavailable","未启用 WASI 隔离环境。")
        if not path.endswith(".py") or path.startswith("-"):
            raise ToolFailure("invalid_path","请指定授权目录中的 .py 文件。")
        with _LOCK:
            self.target(path)
            self.raw_text(path)
            files, size = {}, 0
            for relative in self.walk_text():
                try:
                    text,_,_ = self.raw_text(relative)
                except ToolFailure:
                    continue
                if redact(text)!=text:
                    continue
                raw = text.encode("utf8")
                size += len(raw)
                if size>4*1024*1024 or len(files)>=160:
                    raise ToolFailure("scope_too_large","请提供最多 160 个文本文件、4 MiB 的专用任务目录。")
                files[relative] = raw
            if path not in files:
                raise ToolFailure("file_denied","该文件没有进入授权文本快照。")
        return self.runner.run(files,path,tests=tests)

    def registry(self):
        tools = super().registry()
        bound = dict(artifact_scope=self.grant, scope_valid=self.scope_valid)
        tools.update({
            "create_file":ToolSpec("path",self.create,"在已有目录新建文本，传 content，禁止覆盖。",
                                   optional=("content",),permission="workspace_write",**bound),
            "edit_file":ToolSpec("path",self.edit,"先 read_file，再传原 sha256（大结果为 file_sha256）、唯一 old 和 new 精确替换。",
                                 optional=("old","new","sha256"),permission="workspace_write",**bound),
            "run_shell":ToolSpec("command",self.shell,"只读 pwd ls cat head tail wc -l grep。禁管道和重定向。",
                                 permission="local_read",timeout=5,**bound),
        })
        if self.runner:
            tools["run_python"] = ToolSpec("path", self.execute, "在只读隔离快照运行 .py。",
                                          permission="workspace_exec",max_result_bytes=160000,**bound)
            tools["run_tests"] = ToolSpec("path",lambda path:self.execute(path,tests=True),
                                         "隔离运行 Python unittest 文件，返回退出码和日志。",
                                         permission="workspace_exec",max_result_bytes=160000,**bound)
        return tools


def task_registries(args):
    read = getattr(args,"read_root",None)
    work = getattr(args,"work_root",None)
    wasm = getattr(args,"wasi_python",None)
    scopes = {}
    if read:
        scopes["local"] = LocalFiles(read).registry()
    if wasm and not work:
        raise ValueError("--wasi-python 需要明确指定 --work-root。")
    if work:
        from .wasi import WasiPython
        runner = WasiPython(wasm, args.execution_seconds) if wasm else None
        scopes["work"] = Workspace(work,runner=runner,database=args.db).registry()
    return scopes
