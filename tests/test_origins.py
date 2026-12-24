"""
Source sharing - are repeats found, and are different pages left alone?
"""

from agent.origins import Page, compare_pages, find_page_links, group_pages, normalize_url, shared_passages

NOTICE = (
    "Water service on Alder Street will be shut off from 9 a.m. to 3 p.m. on Thursday while crews replace a "
    "cracked main. Residents should store enough water for the day. The rest of the city is not affected, and "
    "no boil order is expected once service returns in the afternoon."
)
UNRELATED = (
    "The city council voted on Monday to extend the farmers market through October. Vendors had asked for the "
    "change after a strong summer season. Parking on the north side of the square will stay free on market days, "
    "and the council will review the arrangement again before next spring."
)


def test_reprint_is_a_copy():
    link = compare_pages(Page(1, "https://a.example/1", text=NOTICE), Page(2, "https://b.example/2", text=NOTICE))
    assert link.kind == "copy"
    assert link.original is None  # nothing shows which came first, so don't guess


def test_different_stories_are_not_linked():
    assert compare_pages(
        Page(1, "https://a.example/1", text=NOTICE), Page(2, "https://b.example/2", text=UNRELATED)
    ) is None


def test_quotation_marks_show_which_page_is_quoting():
    quoted = NOTICE.split(". Residents")[0]
    article = f'{UNRELATED}\n"{quoted}," the water department said.'
    link = compare_pages(Page(1, "https://news.example/1", text=article), Page(2, "https://city.example/2", text=NOTICE))
    assert link.kind == "passage"
    assert link.original == 2
    assert "quotation marks" in link.why_original


def test_article_quoting_a_whole_notice_is_not_a_copy_of_it():
    # it adds its own reporting, so it must stay available for claims the notice doesn't cover
    link = compare_pages(
        Page(1, "https://news.example/1", text=f"{UNRELATED} {NOTICE} More rain is due at the weekend."),
        Page(2, "https://city.example/2", text=NOTICE),
    )
    assert link.kind == "passage"


def test_earlier_date_marks_the_original():
    link = compare_pages(
        Page(1, "https://a.example/1", text=NOTICE, published="2026-03-02"),
        Page(2, "https://b.example/2", text=NOTICE, published="2026-03-01"),
    )
    assert link.original == 2


def test_hyperlink_alone_does_not_merge_pages():
    a = Page(1, "https://a.example/1", text=UNRELATED, links=["https://b.example/2?utm_source=x"])
    b = Page(2, "https://b.example/2/", text=NOTICE)
    links = find_page_links([a, b])
    assert [link.kind for link in links] == ["hyperlink"]
    assert group_pages([1, 2], links) == [[1], [2]]


def test_same_figures_are_only_a_hint():
    a = Page(1, "https://a.example/1", text="Sales rose to 4,120 units, up 12.7 percent, worth $88.4 million.")
    b = Page(2, "https://b.example/2", text="Worth $88.4 million, the 4120 units sold were a 12.7 percent gain.")
    links = find_page_links([a, b])
    assert [link.kind for link in links] == ["figures"]
    assert len(group_pages([1, 2], links)) == 2


def test_site_furniture_is_not_reuse():
    footer = "Subscribe to our newsletter and accept cookies to get the best stories delivered to your inbox every week"
    assert shared_passages(f"{NOTICE} {footer}", f"{UNRELATED} {footer}") == []


def test_chain_of_copies_is_one_group():
    links = find_page_links([Page(i, f"https://s{i}.example/", text=NOTICE) for i in (1, 2, 3)])
    assert group_pages([1, 2, 3], links) == [[1, 2, 3]]


def test_normalize_url_ignores_tracking_but_keeps_real_queries():
    assert normalize_url("https://www.a.example/x/?utm_source=t#top") == normalize_url("http://a.example/x")
    assert normalize_url("https://a.example/?id=1") != normalize_url("https://a.example/?id=2")


def test_malformed_links_are_ignored():
    a = Page(1, "https://a.example/1", text=UNRELATED, links=["https://[bad", "", "mailto:x@y"])
    assert find_page_links([a, Page(2, "https://b.example/2", text=NOTICE)]) == []


def test_page_that_repeats_itself_does_not_stall():
    spam = "buy the best shoes today " * 20_000
    assert shared_passages(spam, spam)[0].words == 100_000
