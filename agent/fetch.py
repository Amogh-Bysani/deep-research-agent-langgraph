"""
Fetch the pages a report cites

Reports can come from anywhere, so their URLs are untrusted: only public http(s)
addresses are fetched, every redirect is checked, and size and time are capped.
"""

import ipaddress
import json
import os
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from .origins import Page, normalize_url
from .report import ReportSource

MAX_BYTES = 5_000_000
MAX_REDIRECTS = 5
TIMEOUT_SECONDS = 20
USER_AGENT = "Mozilla/5.0 (compatible; research-audit/0.2; citation checker)"


class PageError(Exception):
    """A page could not be read; the message says why in plain words."""


def check_public_url(url: str) -> None:
    # refuse addresses that point inside the machine or local network
    try:
        parts = urlsplit(url)
    except ValueError:
        raise PageError("not a web address") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PageError("not a web address")

    host = parts.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise PageError("points to a private address")

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
            found = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        except (OSError, ValueError):
            if _uses_proxy(parts.scheme):
                return  # the proxy resolves names for us
            raise PageError("address not found") from None
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in found]

    if not all(address.is_global for address in addresses):
        raise PageError("points to a private address")


def _uses_proxy(scheme: str) -> bool:
    names = (f"{scheme}_proxy", "all_proxy")
    return any(os.getenv(n) or os.getenv(n.upper()) for n in names)


def _download(url: str, client: httpx.Client) -> tuple[str, bytes, str, str | None]:
    # returns the final address, the body, its content type and its text encoding
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with client.stream("GET", url) as response:
            if response.is_redirect:
                url = next(iter(_absolute(url, [response.headers.get("location", "")])), "")
                continue
            if response.status_code >= 400:
                raise PageError(f"the site answered with error {response.status_code}")

            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind and kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                raise PageError(f"not a web page ({kind})")

            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    raise PageError("page is too large")
            return url, bytes(body), kind, response.charset_encoding
    raise PageError("too many redirects")


def _absolute(base: str, hrefs: list[str]) -> list[str]:
    # full web addresses for a page's links, skipping malformed ones
    found = []
    for href in hrefs:
        try:
            link = urljoin(base, href)
        except ValueError:
            continue
        if link.startswith("http"):
            found.append(link)
    return found


def read_html(html: bytes | str, url: str) -> dict:
    # article text and metadata, without menus, ads and footers
    import trafilatura
    from lxml import html as lxml_html

    document = trafilatura.bare_extraction(html, url=url, with_metadata=True)
    if document is None or not (document.text or "").strip():
        raise PageError("no readable text (it may need a browser or a login)")

    tree = trafilatura.load_html(html)
    links, canonical = [], None
    if isinstance(tree, lxml_html.HtmlElement):
        links = _absolute(url, tree.xpath("//a/@href"))
        canonical = next(iter(_absolute(url, tree.xpath("//link[@rel='canonical']/@href"))), None)

    return {
        "title": document.title or "",
        "text": document.text,
        "published": document.date,
        "canonical": canonical,
        "links": sorted(set(links)),
    }


def new_client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}, follow_redirects=False,
    )


def fetch_page(source: ReportSource) -> Page:
    # download and read one source; raises PageError if it can't be read
    try:
        with new_client() as client:
            final_url, body, kind, encoding = _download(source.url, client)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise PageError(f"could not connect ({type(error).__name__})") from error

    if kind == "text/plain":
        text = body.decode("utf-8", errors="replace")
        if not text.strip():
            raise PageError("the page is empty")
        return Page(source.number, source.url, source.title, text)

    html = body
    if encoding:
        try:
            html = body.decode(encoding, errors="replace")
        except LookupError:
            pass  # unknown charset name; let the parser guess

    details = read_html(html, final_url)
    details["title"] = details["title"] or source.title
    return Page(number=source.number, url=source.url, **details)


def load_saved_pages(path: str, sources: list[ReportSource]) -> list[dict]:
    # pages from an earlier run, so an audit can be repeated against exactly the same text
    if not Path(path).exists():
        return []
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        {**saved[key], "number": source.number, "url": source.url}
        for source in sources if (key := normalize_url(source.url)) in saved
    ]


def save_pages(path: str, pages: list[dict]) -> None:
    # add pages to the file, leaving it alone if there's nothing new
    file = Path(path)
    saved = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    new = {
        normalize_url(page["url"]): {k: v for k, v in page.items() if k != "number"} for page in pages
    }
    if new.keys() - saved.keys():
        file.write_text(json.dumps({**new, **saved}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
