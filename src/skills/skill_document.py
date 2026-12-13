"""Validate a standalone Agent Skills document as data."""

import base64
import binascii
import hashlib
import re
import unicodedata
from dataclasses import dataclass

import yaml


MAX_SKILL_BYTES = 32 * 1024
STRING_FIELDS = {"description": 1024, "compatibility": 500, "license": None, "allowed-tools": None}
FRONTMATTER_FIELDS = STRING_FIELDS.keys() | {"name", "metadata"}


class SkillLoader(yaml.BaseLoader):
    """Compose plain YAML nodes with no implicit type coercion or references."""

    def compose_node(self, parent, index):
        event = self.peek_event()
        if getattr(event, "anchor", None) or getattr(event, "tag", None):
            raise ValueError("SKILL.md 的 YAML 头不支持锚点、别名或显式标签。")
        return super().compose_node(parent, index)


@dataclass(frozen=True)
class SkillDocument:
    frontmatter: dict[str, str | dict[str, str]]
    body: str
    markdown: str
    sha256: str

    def preview(self):
        return {"frontmatter": self.frontmatter, "body": self.body, "sha256": self.sha256}


def _scalar(node, label, maximum=None, *, allow_empty=False):
    if not isinstance(node, yaml.ScalarNode):
        raise ValueError(f"{label} 必须是文本。")
    value = node.value.strip()
    if (not value and not allow_empty) or (maximum is not None and len(value) > maximum):
        raise ValueError(f"{label} 应为 1 到 {maximum} 个字符。" if maximum else f"{label} 不能为空。")
    if any(unicodedata.category(char) == "Cc" and char not in "\n\t" for char in value):
        raise ValueError(f"{label} 含无效控制字符。")
    return value


def _mapping(node, label):
    if not isinstance(node, yaml.MappingNode):
        raise ValueError(f"{label} 必须是 YAML 映射。")
    fields = {}
    for key, value in node.value:
        name = _scalar(key, f"{label} 的键")
        if name in fields:
            raise ValueError(f"{label} 含重复字段。")
        fields[name] = value
    return fields


def parse_skill_document(raw: bytes) -> SkillDocument:
    if not 0 < len(raw) <= MAX_SKILL_BYTES:
        raise ValueError("SKILL.md 大小应为 1 字节到 32 KiB。")
    try:
        markdown = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise ValueError("SKILL.md 必须使用 UTF-8 编码。") from exc
    if "\x00" in markdown:
        raise ValueError("SKILL.md 含无效控制字符。")
    opening, _, rest = markdown.partition("\n")
    closing = re.search(r"^---[ \t]*$", rest, re.MULTILINE)
    if opening.rstrip(" \t") != "---" or closing is None:
        raise ValueError("SKILL.md 开头应包含由两行 --- 包围的 YAML 头。")
    try:
        header = yaml.compose(rest[:closing.start()], Loader=SkillLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("SKILL.md 的 YAML 头格式有误。") from exc
    fields = _mapping(header, "YAML 头")
    if fields.keys() - FRONTMATTER_FIELDS:
        raise ValueError("SKILL.md 的 YAML 头含未知字段。扩展信息可放在 metadata 中。")
    if not {"name", "description"}.issubset(fields):
        raise ValueError("SKILL.md 需要 name 和 description。")
    name = _scalar(fields["name"], "name", 64)
    if (name != unicodedata.normalize("NFKC", name) or name != name.lower() or name.startswith("-")
            or name.endswith("-") or "--" in name or not all(char.isalnum() or char == "-" for char in name)):
        raise ValueError("name 仅可包含小写字母、数字和单个连字符，首尾不能是连字符。")
    frontmatter = {"name": name}
    for field, maximum in STRING_FIELDS.items():
        if field in fields:
            frontmatter[field] = _scalar(fields[field], field, maximum)
    if "metadata" in fields:
        frontmatter["metadata"] = {
            key: _scalar(value, "metadata 的值", allow_empty=True)
            for key, value in _mapping(fields["metadata"], "metadata").items()
        }
    body = rest[closing.end():].removeprefix("\n")
    digest = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    return SkillDocument(frontmatter, body, markdown, digest)


def read_skill_upload(body) -> SkillDocument:
    filename = body.get("filename")
    encoded = body.get("content")
    if not isinstance(filename, str) or filename.lower() != "skill.md":
        raise ValueError("请选择单个名为 SKILL.md 的文件。")
    if not isinstance(encoded, str) or not 0 < len(encoded) <= 4 * ((MAX_SKILL_BYTES + 2) // 3):
        raise ValueError("SKILL.md 大小应为 1 字节到 32 KiB。")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("SKILL.md 上传内容编码有误。") from exc
    return parse_skill_document(raw)
