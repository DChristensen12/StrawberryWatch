"""Creek Explorer, the public part of StrawberryWatch: three pages about Strawberry Creek, open to anyone."""

from __future__ import annotations

import time

from flask import Flask
from jinja2 import PackageLoader

SITE = "https://www.strawberrycreek.org"
# If the repository moves to the Strawberry-Creek-Monitoring-Group organization, change it here
GITHUB = "https://github.com/DChristensen12/StrawberryWatch"
# The site's own pages, by their Django URL names, with the address each has on strawberrycreek.org
SITE_PAGES = {
    "home": "/",
    "analytics": "/analytics/",
    "map": "/strawberry-creek-map/",
    "docs": "/docs/",
    "alerts": "/alerts/",
    "night-heron-docs": "/night-heron-docs/",
}

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def full_links():
    """The site's pages as full addresses, for running Creek Explorer on its own computer."""
    return {name: SITE + path for name, path in SITE_PAGES.items()}


def create_app(store=None, inventory=None, clock=None, links=None, cutoff_mm=None):
    """Builds Creek Explorer. Arguments left out are made the way `strawberrywatch explorer` makes them."""
    from strawberrywatch import inventory as inv
    from strawberrywatch.creek_explorer.data import Readings
    from strawberrywatch.creek_explorer.pages import Pages
    from strawberrywatch.watch.store import Store

    store = store or Store()
    inventory = inventory or inv.load()

    app = Flask(__name__)
    app.config.update(DEBUG=False, PROPAGATE_EXCEPTIONS=False, TRAP_HTTP_EXCEPTIONS=False)
    app.jinja_env.lstrip_blocks = True
    app.jinja_env.trim_blocks = True
    app.jinja_loader = PackageLoader("strawberrywatch.creek_explorer")
    app.extensions["creek_explorer"] = {
        "pages": Pages(Readings(store), inventory, cutoff_mm, clock or time.time),
        "links": {**full_links(), **(links or {}), "github": GITHUB},
    }

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    from strawberrywatch.creek_explorer.routes import bp

    app.register_blueprint(bp)
    return app
