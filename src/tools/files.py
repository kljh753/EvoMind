"""Read only regular text files in a directory granted at process startup."""

import hashlib
import os
import re
import stat
from pathlib import Path

from .executor import ToolFailure
from .spec import ToolSpec

TEXT_TYPES = {".py", ".md", ".rst", ".txt", ".toml", ".json", ".yaml", ".yml",
              ".js", ".ts", ".html", ".css", ".go", ".rs", ".java", ".sh", ".sql"}
SAFE_NAMES = {"readme", "license", "makefile", "dockerfile"}
SENSITIVE = re.compile(r"(^|[^a-z0-9])(?:secret[s]?|credential[s]?|password[s]?|passwd|"
                       r"token[s]?|private|api.?key|id_rsa|id_ed25519)([^a-z0-9]|$)", re.I)
SECRET_VALUE = re.compile(
    r"""(?im)(\b[\w.-]*(?:api[_-]?key|password|secret|access[_-]?token|client[_-]?secret|authorization)[\w.-]*['"]?\s*[:=]\s*)(?:["'][^"'\r\n]+["']|[^\r\n,]+)|\b(?:sk-|ghp_|github_pat_|AKIA)[A-Za-z0-9_-]{12,}"""
)


def redact(text):
    return SECRET_VALUE.sub(lambda match: (match.group(1) or "") + "[redacted]", text)


def redact_arguments(arguments):
    safe = {}
    for name, value in arguments.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,47}", name):
            continue
        if SENSITIVE.search(name) or name.lower() == "authorization":
            safe[name] = "[redacted]"
        else:
            safe[name] = redact(value) if isinstance(value, str) else "[invalid argument type]"
    return safe


def link_like(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def allowed_name(name):
    reserved = re.fullmatch(r"(?:con|nul|aux|prn|com[1-9]|lpt[1-9])(?:\..*)?", name, re.I)
    return (not name.startswith(".") and not SENSITIVE.search(name) and name.rstrip(" .") == name
            and not reserved and not any(c in name for c in '<>:"|?*'))


class LocalFiles:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir() or self.root == Path(self.root.anchor):
            raise ValueError("请给出一个具体的只读授权目录。")
        self.identity = info = self.root.stat()
        self.grant = hashlib.sha256(f"{self.root}:{info.st_dev}:{info.st_ino}".encode("utf8")).hexdigest()

    def scope_valid(self):
        try:
            info = self.root.lstat()
            return (not link_like(info) and os.path.samestat(self.identity, info)
                    and self.root.resolve(strict=True) == self.root)
        except (OSError, RuntimeError):
            return False

    def locate(self, relative):
        if (not relative or len(relative) > 240 or relative.startswith(("/", "\\")) or "\\" in relative
                or ":" in relative or any(ord(c) < 32 for c in relative)):
            raise ToolFailure("invalid_path", "请输入相对于授权目录的路径。")
        parts = relative.split("/") if relative != "." else []
        if any(not part or part in (".","..") or not allowed_name(part) for part in parts):
            raise ToolFailure("path_denied", "路径不在允许的读取范围。")
        path = self.root
        try:
            if link_like(path.lstat()) or not os.path.samestat(self.identity,path.stat()):
                raise ToolFailure("path_denied", "授权目录已变化，请重新授权。")
            for part in parts:
                path /= part
                if link_like(path.lstat()):
                    raise ToolFailure("path_denied", "授权目录中的链接不可读取。")
            if not path.resolve(strict=True).is_relative_to(self.root):
                raise ToolFailure("path_denied", "路径超出授权目录。")
        except FileNotFoundError as exc:
            raise ToolFailure("not_found", "授权目录中找不到这条路径。") from exc
        return path

    @staticmethod
    def text_allowed(path):
        return path.suffix.lower() in TEXT_TYPES or path.name.lower() in SAFE_NAMES

    def children(self, path):
        try:
            with os.scandir(path) as directory:
                for index, entry in enumerate(directory):
                    if index >= 500:
                        break
                    if not allowed_name(entry.name):
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if link_like(info):
                        continue
                    child = Path(entry.path)
                    if stat.S_ISDIR(info.st_mode):
                        yield child, "directory"
                    elif (stat.S_ISREG(info.st_mode) and self.text_allowed(child)
                          and (info.st_nlink or child.lstat().st_nlink) == 1):
                        yield child, "text"
        except NotADirectoryError as exc:
            raise ToolFailure("not_directory", "此路径不是目录。") from exc

    def list(self, path):
        entries = sorted(self.children(self.locate(path)), key=lambda item: (item[1], item[0].name.casefold()))
        return {"path":path, "items":[{"path":p.relative_to(self.root).as_posix(),"kind":kind}
                                       for p,kind in entries[:40]], "truncated":len(entries)>40}

    def search(self, query):
        query = query.strip().casefold()
        if not 1 <= len(query) <= 100 or redact(query) != query:
            raise ToolFailure("invalid_query", "请输入简短的文件名或相对路径关键词。")
        folders, hits, scanned = [(self.root,0)], [], 0
        while folders and len(hits)<24 and scanned<1500:
            folder, depth = folders.pop(0)
            relative_folder = folder.relative_to(self.root).as_posix()
            for path, kind in self.children(self.locate(relative_folder)):
                scanned += 1
                relative = path.relative_to(self.root).as_posix()
                if kind == "directory" and depth < 4:
                    folders.append((path,depth+1))
                elif kind == "text" and query in relative.casefold():
                    hits.append({"path":relative})
                if scanned>=1500 or len(hits)>=24:
                    break
        return {"items":hits,"truncated":bool(folders) or scanned>=1500 or len(hits)>=24}

    def raw_text(self, path):
        source = self.locate(path)
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not self.text_allowed(source):
            raise ToolFailure("file_denied", "仅可读取受支持的普通文本文件。")
        with source.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if not os.path.samestat(info, opened) or self.locate(path) != source:
                raise ToolFailure("path_denied", "文件在打开期间发生变化。")
            if opened.st_size > 512 * 1024:
                raise ToolFailure("file_too_large", "文件超过 512 KiB，请提供较小的文本文件。")
            # One extra byte detects growth without reserving 512 KiB for every small read.
            raw = handle.read(opened.st_size + 1)
        if len(raw) != opened.st_size:
            raise ToolFailure("path_denied", "文件在读取期间发生变化。")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ToolFailure("unsupported_text", "仅支持 UTF-8 文本。") from exc
        if "\x00" in text or "PRIVATE KEY-----" in text:
            raise ToolFailure("file_denied", "文件包含二进制数据或私钥。")
        return text, hashlib.sha256(raw).hexdigest(), raw.startswith(b"\xef\xbb\xbf")

    def read(self, path, start=None):
        if start is not None and not re.fullmatch(r"[1-9][0-9]{0,4}", start):
            raise ToolFailure("invalid_offset", "start 应是 1 到 99999 的行号。")
        start = int(start or 1)
        text, digest, _ = self.raw_text(path)
        lines = redact(text).splitlines()
        excerpt, size = [], 0
        for line in lines[start-1:start+79]:
            cost = len(line.encode("utf-8")) + 1
            if size+cost>10000:
                if not excerpt:
                    excerpt.append(line.encode("utf-8")[:10000].decode("utf-8","ignore")+"…")
                break
            excerpt.append(line)
            size += cost
        end = start+len(excerpt)-1 if excerpt else None
        return {"path":path,"sha256":digest,"text":"\n".join(excerpt),"start_line":start,"end_line":end,
                "next_line":end+1 if end and end<len(lines) else None}

    def walk_text(self, path="."):
        folder = self.locate(path)
        if not folder.is_dir():
            yield path
            return
        queue = [(folder,0)]
        scanned = 0
        while queue:
            parent,depth = queue.pop(0)
            for child,kind in self.children(self.locate(parent.relative_to(self.root).as_posix())):
                scanned += 1
                if scanned > 1500:
                    raise ToolFailure("scope_too_large", "请缩小授权目录。")
                if kind == "directory" and depth < 5:
                    queue.append((child,depth+1))
                if kind == "text":
                    yield child.relative_to(self.root).as_posix()

    def search_content(self, query, path="."):
        if not query.strip() or len(query)>128 or redact(query)!=query:
            raise ToolFailure("invalid_query", "请输入 1 至 128 字符的普通文本。")
        hits, skipped, scanned = [], 0, 0
        for relative in self.walk_text(path):
            try:
                text, _, _ = self.raw_text(relative)
            except ToolFailure:
                skipped += 1
                continue
            scanned += len(text.encode("utf8"))
            if scanned > 4*1024*1024:
                return {"items":hits,"skipped":skipped,"truncated":True}
            for line_no,line in enumerate(redact(text).splitlines(),1):
                pos = line.casefold().find(query.casefold())
                if pos >= 0:
                    hits.append({"path":relative,"line":line_no,"text":line[max(0,pos-60):pos+160]})
                    if len(hits)>=20:
                        return {"items":hits,"skipped":skipped,"truncated":True}
        return {"items":hits,"skipped":skipped,"truncated":False}

    def registry(self):
        limits = {"permission":"local_read","timeout":6,"max_result_bytes":24000,
                  "artifact_scope":self.grant,"scope_valid":self.scope_valid}
        return {
            "list_files": ToolSpec("path",self.list,"列一层。相对路径用 /，根用 .。",**limits),
            "search_files": ToolSpec("query",self.search,"按关键词查文本文件名和相对路径。",**limits),
            "search_content": ToolSpec("query",self.search_content,"查正文，返回路径、行号和片段。path 可限目录或文件。",
                                       optional=("path",),**limits),
            "read_file": ToolSpec("path",self.read,"读授权 UTF-8 文本。start 为起始行，引用相对路径及行号。",
                                  optional=("start",),**limits),
        }
