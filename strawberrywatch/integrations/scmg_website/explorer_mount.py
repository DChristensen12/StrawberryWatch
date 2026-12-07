"""Creek Explorer as the website runs it, open to anyone at /strawberrywatch/explorer/."""

from __future__ import annotations

from strawberrywatch.integrations.scmg_website import site_url

# DispatcherMiddleware tries the longest prefix first, so this sits beside the dashboard's
EXPLORER_MOUNT = "/strawberrywatch/explorer"


def make_explorer(store=None):
    """Returns Creek Explorer as a WSGI app. It has no sign-in and isn't wrapped in Gate."""
    from strawberrywatch.creek_explorer import SITE_PAGES, create_app
    from strawberrywatch.watch.store_mysql import MysqlStore

    links = {name: site_url(name, path) for name, path in SITE_PAGES.items()}
    return create_app(store=store or MysqlStore(), links=links)
