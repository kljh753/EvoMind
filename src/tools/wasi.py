"""Optional CPython/WASI runner. Only a pinned interpreter ever enters the native worker."""

import hashlib
import importlib.metadata
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .files import redact


# brettcannon/cpython-wasi-build v3.13.15, python-3.13.15-wasi_sdk-24.zip.
ARCHIVE_SHA256 = "67e1c32a85d5e0600c0939f5fd4023ca0127f1a9e81f5499697467bda67af78d"
RUNTIME = "51.0.0"


class WasiPython:
    def __init__(self, archive, seconds=15):
        if type(seconds) is not int or not 1 <= seconds <= 60:
            raise ValueError("隔离运行时间须为 1 至 60 秒。")
        self.seconds = seconds
        with Path(archive).open("rb") as f:
            self.archive = f.read(14*1024*1024)
        if hashlib.sha256(self.archive).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("CPython WASI 压缩包校验失败，请核对发行版本及 SHA-256。")
        try:
            package = importlib.metadata.distribution("wasmtime")
        except importlib.metadata.PackageNotFoundError:
            raise ValueError("请在服务端安装 EvoMind 的 sandbox 可选依赖。") from None
        if package.version != RUNTIME:
            raise ValueError("Wasmtime 版本与已声明的 sandbox 依赖不符。")
        self.library = Path(package.locate_file("")).resolve()

    def run(self, files, path, *, tests=False):
        digest = hashlib.sha256()
        with tempfile.TemporaryDirectory(prefix="evomind-wasi-") as folder:
            root = Path(folder)
            with zipfile.ZipFile(io.BytesIO(self.archive)) as archive:
                archive.extractall(root/"runtime")
            work = root/"work"
            work.mkdir()
            for name, data in sorted(files.items()):
                target = work / name
                if (not name or "\\" in name or ":" in name or any(p in ("",".","..") for p in name.split("/"))
                        or not target.resolve().is_relative_to(work.resolve())):
                    raise ValueError("任务快照中的文件名无效。")
                target.parent.mkdir(exist_ok=True,parents=True)
                with target.open("xb") as f:
                    f.write(data)
                digest.update(name.encode("utf8")+b"\0"+hashlib.sha256(data).digest())
            if path not in files:
                raise ValueError("入口不在授权快照中。")
            worker = Path(__file__).with_name("_wasi_worker.py").resolve()
            command = [sys.executable, "-I", "-B", "-S", str(worker), str(self.library), path,
                       "test" if tests else "python"]
            # The host interpreter runs our fixed worker only. WASI executes the guest.
            try:
                result = subprocess.run(command, cwd=root, stdin=subprocess.DEVNULL,
                    capture_output=True, timeout=self.seconds, shell=False,
                    env={k:os.environ[k] for k in ("SYSTEMROOT","WINDIR") if k in os.environ},
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            except subprocess.TimeoutExpired:
                receipt = dict(error="sandbox_timeout", timed_out=True, exit_code=None, stdout="", stderr="隔离执行已超时。")
            else:
                try:
                    if result.returncode:
                        raise ValueError()
                    receipt = json.loads(result.stdout)
                    for key in ("stdout","stderr"):
                        receipt[key] = redact(receipt[key])
                except (ValueError, KeyError, UnicodeError):
                    receipt = dict(error="sandbox_unavailable",timed_out=False,exit_code=None,
                                   stdout="",stderr="隔离引擎未返回有效回执，未在本机解释器重试。")
        return {**receipt,"path":path,"sandbox":"cpython-wasi","snapshot_sha256":digest.hexdigest(),
                "operation":"unittest" if tests else "python"}
