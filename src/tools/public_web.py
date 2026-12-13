"""Credential-free public research tools with validated, pinned HTTPS connections."""

import http.client
import ipaddress
import json
import re
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit

from .executor import ToolFailure
from .files import SENSITIVE, redact
from .spec import ToolSpec

CONNECTION_SECONDS = 4
BODY_BYTES = 512 * 1024
USER_AGENT = "EvoMind/0.1 (local read-only research)"


def public_target(url, resolve=socket.getaddrinfo):
    try:
        if len(url)>1800 or any(c.isspace() or ord(c)<32 for c in url) or "\\" in url:
            raise ValueError()
        parts = urlsplit(url)
        host = parts.hostname
        if (parts.scheme!="https" or not host or parts.username is not None or parts.password is not None
                or parts.port not in (None,443) or "." not in host or ":" in host
                or host.endswith((".localhost",".local",".internal",".home.arpa"))
                or any(SENSITIVE.search(key) or key.lower() in ("key","sig","signature","auth")
                       for key,_ in parse_qsl(parts.query,keep_blank_values=True,max_num_fields=30))):
            raise ValueError()
        host = host.encode("idna").decode("ascii")
    except (ValueError,UnicodeError) as exc:
        raise ToolFailure("url_denied","仅可读取无凭据的公网 HTTPS 地址。") from exc
    answers = resolve(host,443,socket.AF_INET,socket.SOCK_STREAM)
    addresses = {ipaddress.IPv4Address(a[4][0]) for a in answers}
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise ToolFailure("url_denied","地址未解析到允许访问的公网。")
    return parts, host, str(min(addresses))


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, address):
        super().__init__(host,timeout=CONNECTION_SECONDS,context=ssl.create_default_context())
        self.address=address

    def connect(self):
        raw=socket.create_connection((self.address,443),self.timeout)
        try:
            self.sock=self._context.wrap_socket(raw,server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def fetch(url, *, accept, restrict_host=None):
    for _ in range(4):
        parts, host, address = public_target(url)
        if restrict_host and host!=restrict_host:
            raise ToolFailure("url_denied","搜索端点跳转到了非预期域名。")
        target = quote(parts.path or "/",safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            target += "?" + quote(parts.query,safe="=%&/:?@!$'()*+,;~-._")
        connection=PinnedHTTPS(host,address)
        try:
            connection.request("GET",target,headers={"User-Agent":USER_AGENT,"Accept":accept,"Accept-Encoding":"identity"})
            response=connection.getresponse()
            if response.status in (301,302,303,307,308) and response.getheader("Location"):
                url=urljoin(url,response.getheader("Location"))
                continue
            if response.status!=200:
                code="rate_limited" if response.status==429 or response.getheader("X-RateLimit-Remaining")=="0" else "http_error"
                raise ToolFailure(code,f"网站返回 HTTP {response.status}。")
            if response.getheader("Content-Encoding","identity")!="identity":
                raise ToolFailure("unsupported_format","网站返回了不支持的压缩格式。")
            return url,response.headers,response.read(BODY_BYTES+1)
        finally:
            connection.close()
    raise ToolFailure("redirect_limit","网页跳转次数超出上限。")


class PageText(HTMLParser):
    skip = {"head","script","style","svg","noscript","nav","footer","template","aside"}
    breaks = {"br","p","li","h1","h2","h3","h4","pre","section","article","tr","main"}
    void = {"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden=[]
        self.title=[]
        self.text=[]
        self.focused=[]
        self.stack=[]
        self.focus_depth=None
        self.in_title=False

    def append(self, text):
        self.text.append(text)
        if self.focus_depth is not None:
            self.focused.append(text)

    def handle_starttag(self, tag, attrs):
        if tag not in self.void:
            self.stack.append(tag)
        if tag=="title":
            self.in_title=True
        if tag in self.skip:
            self.hidden.append(tag)
        if not self.hidden and self.focus_depth is None and (tag in ("main","article") or ("role","main") in attrs):
            self.focus_depth=len(self.stack)
        if tag in self.breaks and not self.hidden:
            self.append("\n")

    def handle_endtag(self, tag):
        if tag=="title":
            self.in_title=False
        if self.hidden and tag==self.hidden[-1]:
            self.hidden.pop()
        if tag in self.breaks and not self.hidden:
            self.append("\n")
        if tag in self.stack:
            index=len(self.stack)-1-self.stack[::-1].index(tag)
            del self.stack[index:]
            if self.focus_depth is not None and len(self.stack)<self.focus_depth:
                self.focus_depth=None

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.hidden:
            self.append(data)


def html_text(content):
    page=PageText()
    page.feed(content)
    content="".join(page.focused).strip() or "".join(page.text)
    text="\n".join(" ".join(line.split()) for line in content.splitlines() if line.strip())
    return " ".join("".join(page.title).split()),text


def read_web(url):
    final, headers, body=fetch(url,accept="text/html,text/plain,text/markdown")
    mime=headers.get_content_type()
    if mime not in ("text/html","text/plain","text/markdown"):
        raise ToolFailure("unsupported_format","可读取 HTML 和纯文本，PDF 等格式请换用文本来源。")
    encoding=headers.get_content_charset() or "utf-8"
    try:
        text=body[:BODY_BYTES].decode(encoding,"replace")
    except LookupError:
        text=body[:BODY_BYTES].decode("utf-8","replace")
    title,text=html_text(text) if mime=="text/html" else ("",text.strip())
    if not text:
        raise ToolFailure("empty_page","没有提取到正文，可能需要登录或由浏览器渲染。")
    return {"url":final,"title":redact(title)[:200],"text":redact(text)[:5500],"truncated":len(body)>BODY_BYTES or len(text)>5500}


def search_public(query, source=None):
    query=query.strip()
    if not 1<=len(query)<=180 or redact(query)!=query:
        raise ToolFailure("invalid_query","请提供公开研究关键词，最多 180 字。")
    if source in (None,"github"):
        host="api.github.com"
        url="https://"+host+"/search/repositories?"+urlencode({"q":query+" is:public","per_page":4})
        _,_,body=fetch(url,accept="application/vnd.github+json",restrict_host=host)
        result=json.loads(body)
        return {"source":"GitHub","items":[{"title":row["full_name"],"url":row["html_url"],
            "summary":redact(row.get("description") or "")[:380]} for row in result["items"][:4]],
            "incomplete":bool(result.get("incomplete_results"))}
    if source=="crossref":
        host="api.crossref.org"
        doi=re.fullmatch(r"(?:https://doi\.org/)?(10\.[0-9]{4,}/[^\s]+)",query,re.IGNORECASE)
        endpoint="https://"+host+"/works"
        url=(endpoint+"/"+quote(doi[1],safe="/") if doi else endpoint+"?"+
             urlencode({"query.bibliographic":query,"rows":4,"select":"title,DOI,abstract,container-title,published"}))
        _,_,body=fetch(url,accept="application/json",restrict_host=host)
        message=json.loads(body)["message"]
        items=[message] if doi else message["items"]
        return {"source":"Crossref","items":[{"title":(row.get("title") or [row["DOI"]])[0][:240],
            "url":"https://doi.org/"+quote(row["DOI"],safe="/"),
            "summary":redact(html_text(row.get("abstract") or "")[1] or " · ".join(row.get("container-title") or []))[:380],
            "year":((row.get("published") or {}).get("date-parts") or [[None]])[0][0]}
            for row in items[:4]]}
    raise ToolFailure("invalid_source","source 可为 github 或 crossref。")


def registry():
    limits={"permission":"public_web","timeout":10,"max_result_bytes":26000}
    return {
        "search_web":ToolSpec("query",search_public,"查找公开仓库或论文。source 可为 github（默认）或 crossref（支持 DOI），参数只填公开查询。",
                              optional=("source",),**limits),
        "read_web":ToolSpec("url",read_web,"读取公开 HTTPS 网页正文。使用用户给出的链接或搜索命中的链接，返回来源 URL。",**limits),
    }
