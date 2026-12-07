"""The three pages from the sample store: status, tabs, every word, and every link."""

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from strawberrywatch.creek_explorer import GITHUB, create_app
from strawberrywatch.integrations.scmg_website import explorer_mount

PAGE_TEXT = json.loads((Path(__file__).parent / "page_text.json").read_text())
ROUTES = {"Today": "/", "Water chemistry": "/water-chemistry/", "About": "/about/"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
SITE = "https://www.strawberrycreek.org"


class Page(HTMLParser):
    """The visible text of a page, one piece per line, and its links as (text, href)."""

    def __init__(self, html):
        super().__init__()
        self.text, self.links = [], []
        self._open = []  # (tag, hides what's inside)
        self._link = None
        self.feed(html)

    @property
    def _hidden(self):
        return any(hides for _, hides in self._open)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self._link = [attrs.get("href"), ""]
        if tag in VOID:
            return
        # Hidden storms wait for a button press, and the menu button only shows on phones
        hides = (
            tag in ("script", "style", "title", "head")
            or "hidden" in attrs
            or "nav-toggle" in (attrs.get("class") or "")
        )
        self._open.append((tag, hides))

    def handle_endtag(self, tag):
        if tag == "a" and self._link:
            self.links.append((" ".join(self._link[1].split()), self._link[0]))
            self._link = None
        while self._open:
            if self._open.pop()[0] == tag:
                break

    def handle_data(self, data):
        if self._link is not None:
            self._link[1] += data
        words = " ".join(data.split())
        if words and not self._hidden:
            self.text.append(words)


@pytest.mark.parametrize("tab", list(ROUTES))
def test_every_page_answers_and_marks_its_tab(sample_app, tab):
    response = sample_app.test_client().get(ROUTES[tab])
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert html.count('aria-current="page"') == 2  # the top bar's StrawberryWatch and the tab
    assert f'aria-current="page">{tab}</a>' in html


@pytest.mark.parametrize("tab", list(ROUTES))
def test_every_word_matches_the_approved_text(rendered, tab):
    assert Page(rendered[ROUTES[tab]]).text == PAGE_TEXT[tab]


def test_pages_only_answer_get(sample_app):
    client = sample_app.test_client()
    for route in ROUTES.values():
        assert client.post(route).status_code == 405
        assert client.head(route).status_code == 200


def test_security_headers(sample_app):
    response = sample_app.test_client().get("/")
    assert "form-action 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "Set-Cookie" not in response.headers


def _links(rendered, route):
    return Page(rendered[route]).links


def test_top_bar_and_tabs(rendered):
    for route in ROUTES.values():
        links = _links(rendered, route)
        assert ("", f"{SITE}/") in links  # the logo
        for text, path in (
            ("Home", "/"),
            ("Analytics", "/analytics/"),
            ("Map", "/strawberry-creek-map/"),
            ("Docs", "/docs/"),
            ("Alerts", "/alerts/"),
        ):
            assert (text, SITE + path) in links
        for text, href in (
            ("StrawberryWatch", "/"),
            ("Creek Explorer", "/"),
            ("Today", "/"),
            ("Water chemistry", "/water-chemistry/"),
            ("About", "/about/"),
        ):
            assert (text, href) in links


def test_today_links(rendered):
    links = _links(rendered, "/")
    assert ("Map", f"{SITE}/strawberry-creek-map/") in links
    assert (
        "Water chemistry › Explore what's in the creek's water and what changes it!",
        "/water-chemistry/",
    ) in links
    assert (
        "About › Find out where our sensors are, how we check the data, and what the readings mean.",
        "/about/",
    ) in links
    assert (
        "Analytics › See readings by site, with downloadable data.",
        f"{SITE}/analytics/",
    ) in links


def test_water_chemistry_links(rendered):
    links = _links(rendered, "/water-chemistry/")
    assert ("Today", "/") in links
    assert ("ehs-ep@berkeley.edu", "mailto:ehs-ep@berkeley.edu") in links


def test_about_links(rendered):
    links = _links(rendered, "/about/")
    for text, anchor in (
        ("Before you use this data", "#before"),
        ("How we check the data", "#check"),
        ("Sensor status and locations", "#sensors"),
        ("What the readings mean", "#learn"),
        ("Questions", "#questions"),
        ("Who we are", "#who"),
    ):
        assert (text, anchor) in links
    for anchor in ("before", "check", "sensors", "learn", "questions", "who"):
        assert f'id="{anchor}"' in rendered["/about/"]
    expected = [
        ("Analytics", f"{SITE}/analytics/"),
        ("Map", f"{SITE}/strawberry-creek-map/"),
        ("Water chemistry", "/water-chemistry/"),
        ("Analytics page", f"{SITE}/analytics/"),
        ("StrawberryWatch on GitHub", GITHUB),
        ("Docs page", f"{SITE}/docs/"),
        ("Analytics ›", f"{SITE}/analytics/"),
        ("Docs and API ›", f"{SITE}/docs/"),
        ("Code on GitHub ›", GITHUB),
        ("Learn about Night Heron", f"{SITE}/night-heron-docs/"),
        ("Code and documentation on GitHub", GITHUB),
        (
            "strawberrycreekmonitoringgroup@gmail.com",
            "mailto:strawberrycreekmonitoringgroup@gmail.com",
        ),
    ]
    for link in expected:
        assert link in links, link


def test_on_the_website_site_links_are_relative(tmp_path):
    from tests.creek_explorer import fixture

    app = explorer_mount.make_explorer(store=fixture.build(tmp_path))
    app.extensions["creek_explorer"]["pages"].clock = fixture.clock
    html = (
        app.test_client()
        .get("/", base_url="http://localhost/strawberrywatch/explorer")
        .get_data(as_text=True)
    )
    links = Page(html).links
    assert ("Analytics", "/analytics/") in links
    assert ("Water chemistry", "/strawberrywatch/explorer/water-chemistry/") in links
    assert ("Code on GitHub ›", GITHUB) not in links  # that box is on About
    assert explorer_mount.EXPLORER_MOUNT == "/strawberrywatch/explorer"


def test_an_empty_store_still_gives_every_page(tmp_path):
    from strawberrywatch.watch.store import Store

    app = create_app(store=Store(tmp_path))
    for route in ROUTES.values():
        assert app.test_client().get(route).status_code == 200
