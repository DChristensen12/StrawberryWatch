"""The three pages. Read only: no sign-in, no forms, no sessions."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template

bp = Blueprint("explorer", __name__)


def _render(template, name, tab):
    explorer = current_app.extensions["creek_explorer"]
    return render_template(
        template, page=explorer["pages"].page(name), links=explorer["links"], tab=tab
    )


@bp.get("/")
def today():
    return _render("today.html", "today", "today")


@bp.get("/water-chemistry/")
def water_chemistry():
    return _render("water_chemistry.html", "water_chemistry", "water_chemistry")


@bp.get("/about/")
def about():
    return _render("about.html", "about", "about")
