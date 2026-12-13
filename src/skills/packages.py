"""Read a user-selected skill tree as data, never extracting untrusted archive names."""

import base64
import binascii
import hashlib
import io
import json
import os
import stat
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from evomind.tools.files import allowed_name, link_like, redact
from .skill_document import parse_skill_document, read_skill_upload


MAX_ARCHIVE = 512*1024
MAX_ENTRIES = 40
MAX_FILE = 64*1024
TEXT = {".md",".txt",".json",".yaml",".yml",".toml",".py",".sh",".js",".ts",".csv",".css"}
BUILTIN = """---
name: verify-local-fix
description: 修复代码、检查测试失败和回归验证
---
先核对文件及复现条件，记录失败证据。
使用唯一原文和已读摘要做最小编辑，重新运行同一组测试。
报告实际退出码、改动文件和未验证范围。不要修改测试以掩盖失败。
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _decode(value, maximum=MAX_ARCHIVE):
    if not isinstance(value,str) or not value or len(value)>4*((maximum+2)//3):
        raise ValueError("技能上传大小无效。")
    try:
        raw = base64.b64decode(value,validate=True)
    except (ValueError,binascii.Error):
        raise ValueError("技能上传编码无效。") from None
    if len(raw)>maximum:
        raise ValueError("技能上传大小超限。")
    return raw


def safe_name(name):
    if (not isinstance(name,str) or not 1<=len(name)<=180 or ":" in name or "\\" in name
            or unicodedata.normalize("NFKC",name)!=name or len(name.split("/"))>7
            or any(not part or not allowed_name(part) or any(ord(c)<32 for c in part) for part in name.split("/"))):
        raise ValueError("技能包路径无效。")
    return name


def _zip(raw):
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if len(z.filelist)>MAX_ENTRIES:
                raise ValueError("技能包条目过多。")
            total = 0
            for entry in z.filelist:
                name = safe_name(entry.orig_filename.removesuffix("/"))
                mode = stat.S_IFMT(entry.external_attr>>16)
                if (entry.flag_bits & 1 or mode not in (0,stat.S_IFDIR,stat.S_IFREG)
                        or entry.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
                        or (entry.external_attr & 0x400)):
                    raise ValueError("不支持加密、链接或特殊文件。")
                if entry.is_dir():
                    continue
                total += entry.file_size
                if (entry.file_size>MAX_FILE or total>MAX_ARCHIVE or
                        entry.file_size>max(4096,entry.compress_size*120)):
                    raise ValueError("技能包解压大小或压缩比超限。")
                yield name, z.read(entry)
    except (zipfile.BadZipFile,NotImplementedError,RuntimeError,OSError,EOFError,zlib.error):
        raise ValueError("请选择包含 SKILL.md 的有效 ZIP 包。") from None


def directory_upload(path):
    root = Path(path)
    if link_like(root.lstat()):
        raise ValueError("请选择非链接的技能文件或目录。")
    root = root.resolve(strict=True)
    if root.is_file():
        if root.stat().st_size>MAX_ARCHIVE or root.stat().st_nlink!=1:
            raise ValueError("技能文件超限或存在其他硬链接。")
        return {"filename":root.name,"content":base64.b64encode(root.read_bytes()).decode()}
    if root == Path(root.anchor) or not root.is_dir():
        raise ValueError("请选择一个明确的技能目录。")
    files, queue, size, scanned = [], [root], 0, 0
    while queue:
        for child in queue.pop().iterdir():
            scanned += 1
            name = safe_name(child.relative_to(root).as_posix())
            info = child.lstat()
            if scanned>MAX_ENTRIES or link_like(info) or not child.resolve(strict=True).is_relative_to(root):
                raise ValueError("技能目录包含链接或条目过多。")
            if stat.S_ISDIR(info.st_mode):
                queue.append(child)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>MAX_FILE:
                raise ValueError("不支持该技能资源。")
            with child.open("rb") as f:
                if not os.path.samestat(info,os.fstat(f.fileno())):
                    raise ValueError("技能目录在读取时发生变化。")
                raw = f.read(MAX_FILE+1)
            size += len(raw)
            if size>MAX_ARCHIVE or len(raw)>MAX_FILE:
                raise ValueError("技能目录总量超限。")
            files.append({"path":name,"content":base64.b64encode(raw).decode()})
    return {"files":files}


def parse_package(body):
    if "files" in body:
        entries = body["files"]
        if (not isinstance(entries,list) or not 1<=len(entries)<=MAX_ENTRIES
                or any(not isinstance(r,dict) for r in entries)):
            raise ValueError("请选择包含 SKILL.md 的小型目录。")
        pairs = ((safe_name(r.get("path")),_decode(r.get("content"),MAX_FILE)) for r in entries)
    elif isinstance(body.get("filename"),str) and body["filename"].lower().endswith(".zip"):
        pairs = _zip(_decode(body.get("content")))
    else:
        return read_skill_upload(body), {}
    data, seen, size = {}, set(), 0
    for name,raw in pairs:
        size += len(raw)
        if name.casefold() in seen or size>MAX_ARCHIVE:
            raise ValueError("技能包含重复路径或总量超限。")
        seen.add(name.casefold())
        data[name] = raw
    roots = [k for k in data if k.split("/")[-1].lower()=="skill.md"]
    if len(roots)!=1 or roots[0].count("/")>1:
        raise ValueError("根目录或唯一一级目录需要一个 SKILL.md。")
    root = roots[0].rpartition("/")[0]
    prefix = root+"/" if root else ""
    document = parse_skill_document(data.pop(roots[0]))
    resources = {}
    for name,raw in sorted(data.items()):
        relative = name.removeprefix(prefix)
        if (not name.startswith(prefix) or "/" not in relative or
                relative.split("/")[0] not in ("references","scripts","assets")):
            raise ValueError("技能资源仅允许 references、scripts 和 assets 子目录。")
        ext = PurePosixPath(relative).suffix.casefold()
        if ext not in TEXT:
            raise ValueError("V1 技能包只接受可审核的文本资料与脚本。")
        try:
            text = raw.decode("utf8")
        except UnicodeError:
            raise ValueError("技能资源须为 UTF-8 文本。") from None
        if "\x00" in text or "PRIVATE KEY-----" in text or redact(text)!=text:
            raise ValueError("技能资源含二进制内容或疑似凭据。")
        resources[relative] = raw
    return document,resources


def manifest(files):
    return [{"path":name,"size":len(raw),"sha256":sha(raw)} for name,raw in sorted(files.items())]


def digest(doc, resources):
    if not resources:
        return doc.sha256
    return sha(json.dumps([doc.sha256,resources],ensure_ascii=False,sort_keys=True).encode("utf8"))


def folder(store):
    db = Path(store.db.execute("PRAGMA database_list").fetchone()["file"])
    root = db.with_name(db.name+".skills")
    if root.exists() and (link_like(root.lstat()) or not root.is_dir()):
        raise ValueError("本地技能资源目录不可用。")
    return root


def read_blob(store, entry):
    key = entry["sha256"]
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("技能摘要无效。")
    path = folder(store)/key
    try:
        info = path.lstat()
        if (link_like(info) or info.st_nlink!=1 or not stat.S_ISREG(info.st_mode)
                or info.st_size>MAX_FILE or info.st_size!=entry["size"]):
            raise ValueError("技能资源校验失败。")
        with path.open("rb") as f:
            if not os.path.samestat(info,os.fstat(f.fileno())):
                raise ValueError("技能资源在打开时发生变化。")
            raw = f.read(MAX_FILE+1)
    except OSError:
        raise ValueError("技能资源不可用。") from None
    if sha(raw)!=key:
        raise ValueError("技能资源摘要不匹配。")
    return raw


def save_package(store, doc, files):
    if not doc.body.strip() or "PRIVATE KEY-----" in doc.markdown or redact(doc.markdown)!=doc.markdown:
        raise ValueError("技能正文为空或含疑似凭据。")
    root = folder(store)
    root.mkdir(mode=0o700,exist_ok=True)
    resources = manifest(files)
    all_files = {"SKILL.md":doc.markdown.encode("utf8"),**files}
    for item in manifest(all_files):
        path = root/item["sha256"]
        try:
            with path.open("xb") as f:
                f.write(all_files[item["path"]])
        except FileExistsError:
            pass
        read_blob(store,item)
    return {"sha256":digest(doc,resources), "document_sha256":doc.sha256, "resources":resources,
            "skill_md":doc.markdown,"frontmatter":doc.frontmatter,"description":doc.frontmatter["description"]}


def intact(store, metadata):
    if not metadata.get("document_sha256"):
        return True
    try:
        raw = metadata["skill_md"].encode("utf8")
        if read_blob(store,{"size":len(raw),"sha256":metadata["document_sha256"]})!=raw:
            return False
        if digest(parse_skill_document(raw),metadata["resources"])!=metadata["sha256"]:
            return False
        for item in metadata["resources"]:
            read_blob(store,item)
        return True
    except (ValueError,OSError,KeyError,TypeError):
        return False
