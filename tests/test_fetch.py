"""
Page fetching - are untrusted addresses handled safely, and failures explained?
"""

import httpx
import pytest

from agent.fetch import PageError, check_public_url, fetch_page, load_saved_pages, save_pages
from agent.report import ReportSource

HTML = """<html><head><title>Main break</title><link rel="canonical" href="/main-break"></head><body>
<nav><a href="/">Home</a><a href="/about">About</a><a href="http://[bad">x</a></nav>
<article><h1>Main break</h1><p>Water service on Alder Street will be shut off on Thursday while crews replace a
cracked main. Residents should store enough water for the day.</p>
<p>The rest of the city is not affected, according to the <a href="https://city.example/notice">notice</a>.</p>
</article></body></html>"""


@pytest.fixture
def load(monkeypatch):
    """Fetch one address, with `handler` answering in place of the network."""
    def fetch(url, handler):
        monkeypatch.setattr("agent.fetch.new_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
        return fetch_page(ReportSource(1, "Given title", url))
    return fetch


@pytest.mark.parametrize("url", [
    "http://localhost/x", "http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "http://[::1]/",
    "https://[bad", "http://10.1.2.3/", "http://printer.local/", "file:///etc/passwd", "ftp://a.example/", "http://intranet.example/",
])
def test_private_addresses_are_refused(url):
    with pytest.raises(PageError):
        check_public_url(url)


def test_reads_article_text_links_and_canonical(load):
    page = load("https://news.example/a?x=1", lambda r: httpx.Response(200, html=HTML))
    assert "crews replace a" in page.text and "About" not in page.text
    assert "https://city.example/notice" in page.links
    assert page.canonical == "https://news.example/main-break"


def test_reads_plain_text(load):
    page = load("https://news.example/a.txt", lambda r: httpx.Response(200, text="Water is off on Thursday."))
    assert (page.title, page.text) == ("Given title", "Water is off on Thursday.")


@pytest.mark.parametrize("response, reason", [
    (httpx.Response(302, headers={"location": "http://127.0.0.1/admin"}), "points to a private address"),
    (httpx.Response(404), "error 404"),
    (httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF"), "not a web page"),
    (httpx.Response(200, html="<html><body></body></html>"), "no readable text"),
    (httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 5_000_001), "too large"),
    (httpx.Response(302, headers={"location": "/a"}), "too many redirects"),
])
def test_failures_say_why(load, response, reason):
    with pytest.raises(PageError, match=reason):
        load("https://news.example/a", lambda r: response)


def test_saved_pages_are_matched_by_address_and_renumbered(tmp_path):
    file = str(tmp_path / "pages.json")
    save_pages(file, [{"number": 1, "url": "https://news.example/a", "title": "A", "text": "Old"}])
    save_pages(file, [
        {"number": 1, "url": "https://news.example/a", "title": "A", "text": "New"},
        {"number": 2, "url": "https://news.example/b", "title": "B", "text": "B"},
    ])
    pages = load_saved_pages(file, [ReportSource(7, "", "http://www.news.example/a/"), ReportSource(8, "", "https://x.example")])
    assert [(p["number"], p["text"]) for p in pages] == [(7, "Old")]
