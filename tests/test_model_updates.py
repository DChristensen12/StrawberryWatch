"""
Model updates, with a folder standing in for GitHub. The test runs are real.
"""

import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from strawberrywatch import inventory as inv
from strawberrywatch.dashboard import create_app, profiles, security
from strawberrywatch.dashboard.security import SiteLogin
from strawberrywatch.integrations.scmg_website import NoWatcher
from strawberrywatch.watch import model_updates as mu
from strawberrywatch.watch import models as wm
from strawberrywatch.watch import runner, sources
from strawberrywatch.watch import settings as ws
from strawberrywatch.watch import store as st

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = "water_strider_calibration.json"


@pytest.fixture(scope="module")
def models():
    return wm.registered()


def _served():
    """(model, file name) for every file a served model loads."""
    from strawberrywatch.serving import available, detector_class

    return [(model, name) for model in available() for name in detector_class(model).FILES]


def _copy_installed(folder):
    for model, name in _served():
        (folder / model).mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "checkpoints" / model / name, folder / model / name)


def _github(folder, change=None):
    """A main branch in a folder: the installed files and fingerprints, with change(files) made."""
    files = folder / mu.FILES_IN_REPO
    _copy_installed(files)
    if change:
        change(files)
    hashes = mu.installed_hashes()
    for model, name in _served():
        hashes[name] = hashlib.sha256((files / model / name).read_bytes()).hexdigest()
    listed = folder / mu.HASHES_IN_REPO
    listed.parent.mkdir(parents=True)
    listed.write_text(json.dumps(hashes))
    return mu.FolderGitHub(folder)


def _recalibrated(files):
    path = files / "water_strider" / CALIBRATION
    calibration = json.loads(path.read_text())
    calibration["made"] = "2026-10-20"
    path.write_text(json.dumps(calibration))


def _broken_cobble(files):
    weights = files / "cobble_shoal" / "cobble_shoal_weights.pt"
    weights.write_bytes(weights.read_bytes()[:4096])


def _base(tmp_path):
    """The site's checkpoints folder, as installed."""
    base = tmp_path / "checkpoints"
    _copy_installed(base)
    return base


def _store(tmp_path, models):
    store = st.Store(tmp_path / "data")
    store.set_source(sources.SITE)
    clean, _, _ = ws.check(ws.defaults(models), models, list(inv.load().sites))
    store.apply(clean)
    return store


def test_nothing_new_on_github_says_everything_is_already_up_to_date(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    result = mu.update_all(store, models, base, _github(tmp_path / "gh"), by="ana")
    assert result["headline"] == "All models are already up to date." and result["lines"] == []
    assert not (base / mu.UPDATES).exists()
    assert all(mu.current(store, m.name) is None for m in models)


def test_a_recalibration_on_main_is_checked_test_run_and_used(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    github = _github(tmp_path / "gh", _recalibrated)
    result = mu.update_all(store, models, base, github, by="ana")
    assert result["headline"] == "Updated Water Strider. The other models were already up to date."
    folder = mu.model_folder(store, "water_strider", base)
    assert folder == base / mu.UPDATES / github.latest() / "water_strider"
    assert json.loads((folder / CALIBRATION).read_text())["made"] == "2026-10-20"
    assert mu.model_folder(store, "dusk_crayfish", base) == base / "dusk_crayfish"
    # A check loads it from there, held to GitHub's fingerprints, not the installed ones
    assert runner.load_detector("water_strider", folder) is not None
    assert mu.history(store)[-1][1] == (
        f"Water Strider updated to the files from GitHub commit {github.latest()[:7]} by ana."
    )
    # Pressed again, there's no newer version
    again = mu.update_all(store, models, base, github)
    assert again["headline"] == "All models are already up to date."


def test_a_file_that_doesnt_match_its_fingerprint_is_refused(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    github = _github(tmp_path / "gh", _recalibrated)
    # Changed after its fingerprint was listed
    (tmp_path / "gh" / mu.FILES_IN_REPO / "water_strider" / CALIBRATION).write_text("{}")
    result = mu.update_all(store, models, base, github)
    assert result["headline"] == "No models were updated."
    assert result["lines"] == [
        "Water Strider wasn't updated: water_strider_calibration.json on GitHub doesn't match "
        "its listed fingerprint. It keeps the files it had."
    ]
    assert mu.current(store, "water_strider") is None


def test_a_model_that_fails_its_test_run_keeps_the_files_it_had(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    result = mu.update_all(store, models, base, _github(tmp_path / "gh", _broken_cobble))
    assert result["headline"] == "No models were updated."
    assert len(result["lines"]) == 1
    assert result["lines"][0].startswith("Cobble Shoal wasn't updated: it failed its test run")
    assert mu.current(store, "cobble_shoal") is None
    assert mu.model_folder(store, "cobble_shoal", base) == base / "cobble_shoal"


def test_undo_goes_back_to_the_files_before_the_last_update(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    mu.update_all(store, models, base, _github(tmp_path / "gh", _recalibrated), by="ana")
    assert mu.undo(store, "water_strider", by="ben")
    assert mu.model_folder(store, "water_strider", base) == base / "water_strider"
    assert not mu.undo(store, "water_strider")
    assert mu.history(store)[-1][1] == "Water Strider went back to its previous files by ben."


def test_installing_newer_files_wins_over_an_older_update(tmp_path, models, monkeypatch):
    store, base = _store(tmp_path, models), _base(tmp_path)
    mu.update_all(store, models, base, _github(tmp_path / "gh", _recalibrated))
    reinstalled = {**mu.installed_hashes(), CALIBRATION: "0" * 64}
    monkeypatch.setattr(mu, "installed_hashes", lambda: reinstalled)
    assert mu.model_folder(store, "water_strider", base) == base / "water_strider"


def test_files_that_dont_match_the_installed_list_are_replaced(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    (base / "water_strider" / CALIBRATION).write_text("{}")
    github = _github(tmp_path / "gh")
    result = mu.update_all(store, models, base, github)
    assert result["headline"] == "Updated Water Strider. The other models were already up to date."
    folder = mu.model_folder(store, "water_strider", base)
    assert folder == base / mu.UPDATES / github.latest() / "water_strider"
    assert mu.on_disk(store, "water_strider", base) == mu.running_hashes(store, "water_strider")


class History(mu.FolderGitHub):
    """A main branch with older commits behind the newest one."""

    def __init__(self, folder, older):
        super().__init__(folder)
        self.older = older

    def file_commits(self, path, ref):
        return super().file_commits(path, ref) + [
            (commit, at) for commit, at, files in self.older if path in files
        ]

    def read(self, commit, path):
        for older, _, files in self.older:
            if commit == older:
                return files[path]
        return super().read(commit, path)


def test_each_model_shows_the_last_commit_that_changed_its_files(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    path = f"{mu.FILES_IN_REPO}/water_strider/{CALIBRATION}"
    installed = (base / "water_strider" / CALIBRATION).read_bytes()
    # Main recalibrated Water Strider after commit a, which has the installed file
    folder = _github(tmp_path / "gh", _recalibrated).folder
    github = History(folder, [("a" * 40, 2000.0, {path: installed})])
    mu.update_all(store, models, base, github)
    newest = github.latest()
    assert mu.source_of(store, "water_strider")["commit"] == newest
    assert mu.source_of(store, "dusk_crayfish")["commit"] == newest
    # Undone, it's back on the installed file, last changed in a
    mu.undo(store, "water_strider")
    assert mu.source_of(store, "water_strider") is None
    hashes = mu.running_hashes(store, "water_strider")
    assert mu.source_commit(github, "water_strider", hashes, newest) == ("a" * 40, 2000.0)


def test_a_newer_commit_that_doesnt_touch_the_files_doesnt_change_their_commit(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    github = _github(tmp_path / "gh")
    mu.update_all(store, models, base, github)
    before = {m.name: mu.source_of(store, m.name) for m in models}
    assert all(s["commit"] == github.latest() for s in before.values())

    class Later(mu.FolderGitHub):
        def latest(self):
            return "c" * 40

        def file_commits(self, path, ref):
            return []

    again = mu.update_all(store, models, base, Later(tmp_path / "gh"))
    assert again["headline"] == "All models are already up to date." and again["lines"] == []
    assert {m.name: mu.source_of(store, m.name) for m in models} == before


def test_github_out_of_reach_changes_nothing(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    result = mu.update_all(store, models, base, mu.FolderGitHub(tmp_path / "gh", offline=True))
    assert result["headline"] == "Nothing changed. Couldn't reach GitHub."
    assert not (base / mu.UPDATES).exists()


def test_one_update_runs_at_a_time(tmp_path, models):
    store = _store(tmp_path, models)
    assert mu.begin(store, "ana") and not mu.begin(store, "ben")
    # One that died without saying so stops counting after a while
    assert mu.begin(store, "ben", clock=lambda: time.time() + mu.STALE_SECONDS + 1)


def test_github_reads_every_file_at_one_commit(monkeypatch):
    urls = []
    commit = "a" * 40

    class Answer:
        def __init__(self, data):
            self.data = data

        def read(self, _limit):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def fake(request, timeout):
        urls.append(request.full_url)
        return Answer(commit.encode() if "api.github.com" in request.full_url else b"{}")

    monkeypatch.setattr(mu, "_open", fake)
    github = mu.GitHub("owner/repo", "main")
    assert github.latest() == commit
    github.read(commit, "checkpoints/x.pt")
    assert urls == [
        "https://api.github.com/repos/owner/repo/commits/main",
        f"https://raw.githubusercontent.com/owner/repo/{commit}/checkpoints/x.pt",
    ]
    # A commit, not a branch name. It can't change halfway through an update
    with pytest.raises(mu.UpdateError):
        github.read("main", "checkpoints/x.pt")


def test_github_lists_the_commits_that_changed_a_file(monkeypatch):
    urls = []

    class Answer:
        def read(self, _limit):
            return json.dumps(
                [{"sha": "d" * 40, "commit": {"committer": {"date": "2026-11-24T02:16:42Z"}}}]
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def fake(request, timeout):
        urls.append(request.full_url)
        return Answer()

    monkeypatch.setattr(mu, "_open", fake)
    commits = mu.GitHub("owner/repo").file_commits("checkpoints/x/x.pt", "a" * 40)
    assert commits == [("d" * 40, 1795486602.0)]
    assert urls == [
        "https://api.github.com/repos/owner/repo/commits?path=checkpoints%2Fx%2Fx.pt"
        f"&sha={'a' * 40}&per_page=100"
    ]


def test_githubs_hourly_limit_says_when_to_try_again(monkeypatch):
    def limited(request, timeout):
        headers = {"X-RateLimit-Remaining": "0"}
        raise urllib.error.HTTPError(request.full_url, 403, "rate limit", headers, None)

    monkeypatch.setattr(mu, "_open", limited)
    with pytest.raises(mu.UpdateError, match="Try again in an hour"):
        mu.GitHub("owner/repo").file_commits("checkpoints/x/x.pt", "a" * 40)


@pytest.mark.parametrize("url", ["file:///etc/hostname", "http://example.invalid/x.pt"])
def test_only_https_is_opened(url):
    # Refused before any connection, and the test stays off the network
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        mu._open(urllib.request.Request(url), timeout=1)
    with pytest.raises(mu.UpdateError, match="couldn't reach GitHub"):
        mu.GitHub("owner/repo")._get(url)


# The page, on the website


class RightAway:
    """Runs the update before answering. A test sees the result straight away."""

    def __init__(self, models, base, github):
        self.models, self.base, self.github = models, base, github

    def start(self, store, by):
        if not mu.begin(store, by):
            return False
        mu.update_all(store, self.models, self.base, self.github, by=by)
        return True


def _client(store, models, updater, can_edit=True):
    app = create_app(
        store=store,
        models=models,
        watcher=NoWatcher(),
        profile=profiles.WEBSITE,
        signing_key="test",
        updater=updater,
    )
    client = app.test_client()
    client.environ_base.update({SiteLogin.USER: "ana", SiteLogin.CAN_EDIT: can_edit})
    return client


def _get(client, path):
    return client.get(path, base_url="https://localhost")


def _post(client, path, data, page):
    token = re.search(rb'name="csrf_token"[^>]*value="([^"]+)"', page).group(1).decode()
    return client.post(
        path,
        base_url="https://localhost",
        data={"csrf_token": token, **data},
        headers={"Referer": "https://localhost" + path},
        follow_redirects=True,
    )


def test_the_button_updates_every_model_and_says_how_it_went(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    updater = RightAway(models, base, _github(tmp_path / "gh", _recalibrated))
    client = _client(store, models, updater)
    assert 'href="/settings/models"' in _get(client, "/settings").data.decode()
    page = _get(client, "/settings/models").data
    text = page.decode()
    assert "No update has been run yet." in text and "Update all models from GitHub" in text
    assert text.count("Installed with StrawberryWatch") == len(models)
    done = _post(client, "/settings/models/update", {}, page).data.decode()
    assert "Updated Water Strider. The other models were already up to date." in done
    assert "Updated from GitHub" in done and "Undo last update" in done
    commit = mu.source_of(store, "water_strider")["commit"]
    assert f'<td class="num">{commit[:7]}, ' in done and "Not looked up yet" not in done
    assert f"Compared with the newest commit on main, {commit[:7]}." in done
    again = _post(client, "/settings/models/update", {}, done.encode()).data.decode()
    assert "All models are already up to date." in again
    back = _post(client, "/settings/models/undo", {"model": "water_strider"}, again.encode())
    assert "Water Strider is back on its previous files, from the next check." in back.data.decode()
    history = _get(client, "/history?show=changes").data.decode()
    assert "Water Strider updated to the files from GitHub commit" in history
    assert "Water Strider went back to its previous files by ana." in history


def test_view_only_accounts_see_the_status_but_no_buttons(tmp_path, models):
    store, base = _store(tmp_path, models), _base(tmp_path)
    client = _client(store, models, RightAway(models, base, None), can_edit=False)
    page = _get(client, "/settings/models").data
    assert b"Update all models from GitHub" not in page and b"Model files in use" in page
    refused = _post(client, "/settings/models/update", {}, _get(client, "/settings").data)
    assert refused.status_code == 403


def test_the_local_app_has_no_model_updates(tmp_path, models):
    store = _store(tmp_path, models)
    app = create_app(store=store, models=models, watcher=NoWatcher(), login=security.Login("t"))
    client = app.test_client()
    client.get("/login?token=t")
    assert client.get("/settings/models").status_code == 404
    assert "Model updates" not in client.get("/settings").data.decode()


def test_the_website_bar_has_the_strawberrywatch_logo(tmp_path, models):
    store = _store(tmp_path, models)
    website = _get(_client(store, models, None), "/settings").data.decode()
    assert "/static/strawberrywatch-logo.png" in website and "scmg-logo.png" not in website
    app = create_app(store=store, models=models, watcher=NoWatcher(), login=security.Login("t"))
    client = app.test_client()
    client.get("/login?token=t")
    assert "/static/scmg-logo.png" in client.get("/settings").data.decode()
