"""
Page fetching - are untrusted addresses handled safely, and failures explained?
"""

import httpx
import pytest

from agent.fetch import PageError, check_public_url, load_pages
from agent.report import ReportSource

HTML = """<html><head><title>Main break</title><link rel="canonical" href="/main-break"></head><body>
<nav><a href="/">Home</a><a href="/about">About</a><a href="http://[bad">x</a></nav>
<article><h1>Main break</h1><p>Water service on Alder Street will be shut off on Thursday while crews replace a
cracked main. Residents should store enough water for the day.</p>
<p>The rest of the city is not affected, according to the <a href="https://city.example/notice">notice</a>.</p>
</article></body></html>"""


@pytest.fixture(autouse=True)
def no_dns(monkeypatch):
    def lookup(host, port, **_):
        return [(2, 1, 6, "", ("10.0.0.5" if host.startswith("intranet") else "93.184.216.34", port))]
    monkeypatch.setattr("agent.fetch.socket.getaddrinfo", lookup)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def load(url, handler, **kwargs):
    return load_pages([ReportSource(1, "Given title", url)], client=client(handler), **kwargs)


@pytest.mark.parametrize("url", [
    "http://localhost/x", "http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "http://[::1]/",
    "https://[bad", "http://10.1.2.3/", "http://printer.local/", "file:///etc/passwd", "ftp://a.example/", "http://intranet.example/",
])
def test_private_addresses_are_refused(url):
    with pytest.raises(PageError):
        check_public_url(url)


def test_reads_article_text_links_and_canonical():
    pages, failures = load("https://news.example/a?x=1", lambda r: httpx.Response(200, html=HTML))
    assert not failures
    assert "crews replace a" in pages[0].text and "About" not in pages[0].text
    assert "https://city.example/notice" in pages[0].links
    assert pages[0].canonical == "https://news.example/main-break"


def test_reads_plain_text():
    pages, _ = load("https://news.example/a.txt", lambda r: httpx.Response(200, text="Water is off on Thursday."))
    assert (pages[0].title, pages[0].text) == ("Given title", "Water is off on Thursday.")


def test_redirect_to_a_private_address_is_refused():
    pages, failures = load(
        "https://news.example/a", lambda r: httpx.Response(302, headers={"location": "http://127.0.0.1/admin"}),
    )
    assert not pages and failures == {1: "points to a private address"}


@pytest.mark.parametrize("response, reason", [
    (httpx.Response(404), "error 404"),
    (httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF"), "not a web page"),
    (httpx.Response(200, html="<html><body></body></html>"), "no readable text"),
    (httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 5_000_001), "too large"),
    (httpx.Response(302, headers={"location": "/a"}), "too many redirects"),
])
def test_failures_say_why(response, reason):
    pages, failures = load("https://news.example/a", lambda r: response)
    assert not pages and reason in failures[1]


def test_saved_pages_are_reused(tmp_path):
    saved = str(tmp_path / "pages.json")
    load("https://news.example/a", lambda r: httpx.Response(200, html=HTML), cache_path=saved)
    pages, failures = load("https://news.example/a", lambda r: pytest.fail("fetched again"), cache_path=saved)
    assert pages[0].title == "Main break" and not failures
