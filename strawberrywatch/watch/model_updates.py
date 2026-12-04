"""
Model updates for the website, straight from the newest files on GitHub main.

main keeps every served model file under checkpoints/, one folder per model,
with fingerprints in strawberrywatch/watch/model_files.sha256.json. An update
downloads the files whose fingerprints changed, checks each one, and test-runs
the model on a past event before switching to it. Each update gets its own
folder, and the last one can be undone. Only model files are downloaded, not code.
Each model's files are labelled with the last commit on main that changed them.

    python -m strawberrywatch.watch.model_updates --by ana
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = os.getenv("STRAWBERRYWATCH_MODELS_REPO", "DChristensen12/StrawberryWatch")
BRANCH = os.getenv("STRAWBERRYWATCH_MODELS_BRANCH", "main")
HASHES_IN_REPO = "strawberrywatch/watch/model_files.sha256.json"
FILES_IN_REPO = "checkpoints"
# Under the checkpoints folder, one folder per GitHub commit an update came from,
# with a folder per model inside
UPDATES = "updates"
# Far bigger than any model file, but stops a wrong file from filling the disk
MAX_BYTES = 200 * 1024 * 1024
TIMEOUT_SECONDS = 30
# Every registered model can score this event as shipped
TEST_EVENT = "anomaly_2025_09_10_overnight_sf"

# In the store's prefs, where all of the website's processes see it
VERSIONS = "model_versions:{}"
# The commit each set of a model's files came from, by their fingerprints
SOURCES = "model_sources:{}"
STATE = "model_update_state"
LOG = "model_update_log"
# An update still marked running after this long died without saying so
STALE_SECONDS = 15 * 60


class UpdateError(RuntimeError):
    """Something an update couldn't do, in plain words for the page."""


class NotOnGitHub(UpdateError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _open(request, timeout):
    """
    urlopen for https only. These are urlopen's own handlers minus file, ftp,
    data and plain http, so a redirect to http fails instead of downgrading.
    """
    import urllib.request

    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener.open(request, timeout=timeout)


class GitHub:
    """Files at one commit of a public repository, read without signing in."""

    def __init__(self, repo=REPO, branch=BRANCH):
        self.repo, self.branch = repo, branch

    def latest(self):
        """The branch's newest commit. Every file an update reads is from the same moment."""
        try:
            commit = self._get(
                f"https://api.github.com/repos/{self.repo}/commits/{self.branch}",
                accept="application/vnd.github.sha",
            )
            commit = commit.decode().strip()
        except UpdateError:
            # The API only allows 60 anonymous requests an hour per address, and
            # the server's address is shared. Fall back to git
            commit = self._ls_remote()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise UpdateError("GitHub didn't say which commit is newest")
        return commit

    def read(self, commit, path):
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise UpdateError("that isn't a commit")
        return self._get(f"https://raw.githubusercontent.com/{self.repo}/{commit}/{path}")

    def file_commits(self, path, ref):
        """(commit, time) for each commit up to ref that changed path, newest first."""
        import urllib.parse

        if not re.fullmatch(r"[0-9a-f]{40}", ref):
            raise UpdateError("that isn't a commit")
        query = urllib.parse.urlencode({"path": path, "sha": ref, "per_page": 100})
        data = self._get(f"https://api.github.com/repos/{self.repo}/commits?{query}")
        try:
            return [
                (c["sha"], _seconds(c["commit"]["committer"]["date"])) for c in json.loads(data)
            ]
        except (ValueError, KeyError, TypeError):
            raise UpdateError("GitHub's list of commits couldn't be read") from None

    def _get(self, url, accept=None):
        import urllib.error
        import urllib.request

        request = urllib.request.Request(url, headers={"User-Agent": "StrawberryWatch"})
        if accept:
            request.add_header("Accept", accept)
        try:
            with _open(request, TIMEOUT_SECONDS) as response:
                data = response.read(MAX_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotOnGitHub(f"{url.rsplit('/', 1)[-1]} isn't on GitHub yet") from None
            if exc.code in (403, 429) and exc.headers.get("X-RateLimit-Remaining") == "0":
                raise UpdateError(
                    "GitHub's limit of 60 lookups an hour was reached. Try again in an hour"
                ) from None
            raise UpdateError(f"GitHub answered {exc.code}") from None
        except OSError as exc:
            raise UpdateError(f"couldn't reach GitHub ({type(exc).__name__})") from None
        if len(data) > MAX_BYTES:
            raise UpdateError(f"{url.rsplit('/', 1)[-1]} is too big to be a model file")
        return data

    def _ls_remote(self):
        try:
            out = subprocess.run(
                [
                    "git",
                    "ls-remote",
                    f"https://github.com/{self.repo}",
                    f"refs/heads/{self.branch}",
                ],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            raise UpdateError("couldn't reach GitHub") from None
        return out.split()[0] if out.split() else ""


class FolderGitHub:
    """
    A fake GitHub from a folder laid out like the repository, for tests and the
    test dashboard. The commit is named after the fingerprint list. Changing a
    fingerprint makes a new commit.
    """

    def __init__(self, folder, offline=False):
        self.folder, self.offline = Path(folder), offline

    def latest(self):
        if self.offline:
            raise UpdateError("couldn't reach GitHub")
        # Only shaped like a git commit id. Nothing is checked with it
        listed = (self.folder / HASHES_IN_REPO).read_bytes()
        return hashlib.sha1(listed, usedforsecurity=False).hexdigest()

    def read(self, commit, path):
        if self.offline:
            raise UpdateError("couldn't reach GitHub")
        if commit != self.latest():
            raise UpdateError("that commit isn't here")
        file = self.folder / path
        if not file.is_file():
            raise NotOnGitHub(f"{Path(path).name} isn't on GitHub yet")
        return file.read_bytes()

    def file_commits(self, path, ref):
        # One commit, made when the fingerprint list was last written
        if self.offline:
            raise UpdateError("couldn't reach GitHub")
        if ref != self.latest() or not (self.folder / path).is_file():
            return []
        return [(ref, (self.folder / HASHES_IN_REPO).stat().st_mtime)]


def _seconds(text):
    """Seconds since 1970 from GitHub's 2026-11-24T02:16:42Z."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


# Which files each model uses


def installed_hashes():
    from strawberrywatch.watch.runner import HASHES_PATH

    return json.loads(HASHES_PATH.read_text())


def _files(name):
    from strawberrywatch.serving import detector_class

    return tuple(detector_class(name).FILES)


def updates_of(store, name):
    """Every update a model went through, oldest first."""
    try:
        return json.loads(store.pref(VERSIONS.format(name)) or "[]")
    except ValueError:
        return []


def current(store, name):
    """
    The update a model runs on, or None for the installed files. Reinstalling
    after an update wins, since it's the newer choice.
    """
    updates = updates_of(store, name)
    if not updates:
        return None
    latest = updates[-1]
    installed = installed_hashes()
    if {f: installed.get(f) for f in _files(name)} != latest.get("installed"):
        return None
    return latest


def model_folder(store, name, base=None):
    """Where a model loads its files from: its folder in its update, or its installed folder."""
    from strawberrywatch import paths

    base = Path(base or paths.checkpoints_dir())
    update = current(store, name)
    return paths.model_dir(name, base / UPDATES / update["commit"] if update else base)


def running_hashes(store, name):
    update = current(store, name)
    if update:
        return dict(update["hashes"])
    installed = installed_hashes()
    return {f: installed.get(f) for f in _files(name)}


def on_disk(store, name, base=None):
    """Fingerprints of the files a check would load, None for a missing one."""
    folder = model_folder(store, name, base)
    return {
        f: sha256((folder / f).read_bytes()) if (folder / f).is_file() else None
        for f in _files(name)
    }


def source_commit(source, name, hashes, ref):
    """
    (commit, time) of the newest commit up to ref that changed one of a model's
    files to the contents in hashes. None when one of them isn't on the branch.
    """
    found = []
    for file in _files(name):
        path = f"{FILES_IN_REPO}/{name}/{file}"
        for commit, at in source.file_commits(path, ref):
            try:
                same = sha256(source.read(commit, path)) == hashes.get(file)
            except NotOnGitHub:
                # this commit deleted it
                continue
            if same:
                found.append((at, commit))
                break
        else:
            return None
    at, commit = max(found)
    return commit, at


def _sources(store, name):
    try:
        return json.loads(store.pref(SOURCES.format(name)) or "[]")
    except ValueError:
        return []


def source_of(store, name):
    """
    {"commit", "at"} for the files a model runs on, with commit None when they
    aren't on main. None until an update has looked them up.
    """
    hashes = running_hashes(store, name)
    return next((s for s in reversed(_sources(store, name)) if s["hashes"] == hashes), None)


def _remember(store, name, hashes, found):
    commit, at = found or (None, None)
    kept = [s for s in _sources(store, name) if s["hashes"] != hashes]
    kept.append({"hashes": hashes, "commit": commit, "at": at})
    store.set_pref(SOURCES.format(name), json.dumps(kept[-20:]))


# Saved versions. One folder each under checkpoints/saved/<model>/, never edited
# after it's made, with the same file fingerprints an update keeps in hashes.json

SAVED = "saved"
MANIFEST = "manifest.json"
ORIGINS = ("shipped", "update", "workbench", "trained")


def save_version(
    name,
    title,
    folder,
    files,
    origin,
    commit,
    base=None,
    now=None,
    seed=None,
    threads=None,
    details=None,
):
    """
    Copies a model's files into a new saved folder and returns its path. seed and
    threads are the training seed and torch thread count, and details anything
    else worth keeping with it, like the training data and how it scored.
    """
    from strawberrywatch import paths

    if origin not in ORIGINS:
        raise ValueError(f"origin {origin!r} isn't one of {', '.join(ORIGINS)}")
    now = now or datetime.now().astimezone()
    root = Path(base or paths.checkpoints_dir()) / SAVED / name
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    target, count = root / f"{now:%Y-%m-%d}_{slug}", 1
    # saving again makes a new folder
    while target.exists():
        count += 1
        target = root / f"{now:%Y-%m-%d}_{slug}-{count}"
    temp = target.with_name(f".{target.name}.tmp")
    temp.mkdir(parents=True)
    hashes = {}
    for file in files:
        shutil.copy2(Path(folder) / file, temp / file)
        hashes[file] = sha256((temp / file).read_bytes())
    manifest = {
        "model": name,
        "name": title,
        "saved_at": now.isoformat(timespec="seconds"),
        "origin": origin,
        "commit": commit,
        "seed": seed,
        "threads": threads,
        "files": hashes,
    }
    if details:
        manifest["details"] = details
    (temp / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    temp.rename(target)
    return target


def saved_versions(name, base=None):
    """(folder, manifest) for each saved version of a model whose files still match, newest first."""
    from strawberrywatch import paths

    root = Path(base or paths.checkpoints_dir()) / SAVED / name
    out = []
    for folder in sorted(root.iterdir(), reverse=True) if root.is_dir() else []:
        path = folder / MANIFEST
        if folder.name.startswith(".") or not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        files = manifest.get("files", {})
        if all(
            (folder / f).is_file() and sha256((folder / f).read_bytes()) == h
            for f, h in files.items()
        ):
            out.append((folder, manifest))
    return sorted(out, key=lambda pair: pair[1]["saved_at"], reverse=True)


# An update


def test_run(name, folder):
    """
    Loads a model from a new folder and scores the past event like a check
    would. Raises UpdateError if it can't.
    """
    from strawberrywatch import inventory as inv
    from strawberrywatch.serving import detector_class
    from strawberrywatch.watch import runner, sources

    cls = detector_class(name)
    try:
        hashes = json.loads((Path(folder) / runner.HASHES).read_text())
        runner.verify_files(cls, folder, hashes)
        detector = cls.load(folder)
        replay = sources.ReplaySource(TEST_EVENT)
        start, end = replay.window(None)
        tables = replay.tables(list(inv.load().sites), start, end)
        scores = detector.scores(tables, replay.weather(start, end))
    except Exception as exc:
        logger.warning("%s failed its test run: %s", name, exc, exc_info=True)
        raise UpdateError(
            f"it failed its test run ({type(exc).__name__}). Either its files on GitHub "
            "are broken, or they need a newer StrawberryWatch installed first"
        ) from None
    if not scores:
        raise UpdateError("its test run gave no scores")


def _download(source, commit, model, files, wanted, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        data = source.read(commit, f"{FILES_IN_REPO}/{model}/{name}")
        if sha256(data) != wanted[name]:
            raise UpdateError(f"{name} on GitHub doesn't match its listed fingerprint")
        part = folder / f".{name}.part"
        part.write_bytes(data)
        part.replace(folder / name)


def update_all(store, models, base, source, by=None, test=test_run, clock=time.time):
    """
    Updates every registered model to the newest files on GitHub. Returns what
    the page shows, and keeps a copy in the store.
    """
    started = clock()
    try:
        commit = source.latest()
        remote = json.loads(source.read(commit, HASHES_IN_REPO))
        if not isinstance(remote, dict):
            raise ValueError
    except (UpdateError, ValueError) as exc:
        return _finish(store, by, started, None, f"Nothing changed. {_said(exc)}", [])

    from strawberrywatch.watch import runner

    updated, problems, unlooked = [], [], []
    for model in models:
        folder = Path(base) / UPDATES / commit / model.name
        files = _files(model.name)
        wanted = {f: remote.get(f) for f in files}
        running = running_hashes(store, model.name)
        # Up to date means the files a check loads are main's too
        if wanted == running and on_disk(store, model.name, base) == running:
            known = source_of(store, model.name)
            if known is None or known["commit"] is None:
                try:
                    found = source_commit(source, model.name, running, commit)
                    _remember(store, model.name, running, found)
                except UpdateError as exc:
                    unlooked.append(
                        f"Couldn't look up which GitHub commit {model.title}'s files are from: {exc}."
                    )
            continue
        try:
            if None in wanted.values():
                missing = ", ".join(f for f, h in wanted.items() if h is None)
                raise UpdateError(f"{missing} isn't listed in the fingerprints on GitHub")
            if not (folder / runner.HASHES).exists():
                folder.mkdir(parents=True, exist_ok=True)
                (folder / runner.HASHES).write_text(json.dumps(remote, indent=2, sort_keys=True))
            _download(source, commit, model.name, files, wanted, folder)
            found = source_commit(source, model.name, wanted, commit)
            if found is None:
                raise UpdateError("GitHub's history of its files couldn't be found")
            test(model.name, folder)
        except UpdateError as exc:
            problems.append(f"{model.title} wasn't updated: {exc}. It keeps the files it had.")
            continue
        installed = installed_hashes()
        updates = updates_of(store, model.name) + [
            {
                "commit": commit,
                "at": clock(),
                "by": by,
                "hashes": wanted,
                "installed": {f: installed.get(f) for f in files},
            }
        ]
        _remember(store, model.name, wanted, found)
        store.set_pref(VERSIONS.format(model.name), json.dumps(updates))
        _log(
            store,
            clock(),
            f"{model.title} updated to the files from GitHub commit {found[0][:7]}",
            by,
        )
        updated.append(model.title)

    if updated:
        headline = f"Updated {_join(updated)}."
        if not problems:
            headline += " The other models were already up to date."
    elif problems:
        headline = "No models were updated."
    else:
        headline = "All models are already up to date."
    return _finish(store, by, started, commit, headline, problems + unlooked)


def undo(store, name, by=None, clock=time.time):
    """Put a model back on the files it had before its last update. False when there's no update to undo."""
    if current(store, name) is None:
        return False
    updates = updates_of(store, name)[:-1]
    store.set_pref(VERSIONS.format(name), json.dumps(updates))
    title = name.replace("_", " ").title()
    _log(store, clock(), f"{title} went back to its previous files", by)
    return True


def _join(titles):
    return titles[0] if len(titles) == 1 else ", ".join(titles[:-1]) + " and " + titles[-1]


def _said(exc):
    text = (
        str(exc) if isinstance(exc, UpdateError) else "GitHub's fingerprint list couldn't be read"
    )
    return text[0].upper() + text[1:] + "."


def _log(store, at, text, by):
    try:
        entries = json.loads(store.pref(LOG) or "[]")
    except ValueError:
        entries = []
    entries.append({"at": at, "text": f"{text}{f' by {by}' if by else ''}."})
    store.set_pref(LOG, json.dumps(entries[-200:]))


def history(store):
    """(when, sentence) for each update and undo, for History."""
    try:
        return [(e["at"], e["text"]) for e in json.loads(store.pref(LOG) or "[]")]
    except (ValueError, KeyError, TypeError):
        return []


# Whether one is running


def state(store):
    try:
        return json.loads(store.pref(STATE) or "{}")
    except ValueError:
        return {}


def is_running(store, clock=time.time):
    now = state(store)
    return bool(now.get("running")) and clock() - now.get("started_at", 0) < STALE_SECONDS


def begin(store, by, clock=time.time):
    """Mark an update as running, unless one already is. False when one is."""
    if is_running(store, clock):
        return False
    store.set_pref(STATE, json.dumps({"running": True, "by": by, "started_at": clock()}))
    return True


def _finish(store, by, started, commit, headline, lines):
    result = {
        "running": False,
        "by": by,
        "started_at": started,
        "finished_at": time.time(),
        "commit": commit,
        "headline": headline,
        "lines": lines,
    }
    store.set_pref(STATE, json.dumps(result))
    return result


class ChildUpdater:
    """Runs each update in its own process. No page waits on it, and a crash only ends the update."""

    def start(self, store, by):
        if not begin(store, by):
            return False
        # Output goes where the site's own log goes
        subprocess.Popen(
            [sys.executable, "-m", "strawberrywatch.watch.model_updates", "--by", by or ""],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True


class ThreadUpdater:
    """On a thread of this process, for the test dashboard and its stand-in GitHub."""

    def __init__(self, models, base, source, test=test_run):
        self.models, self.base, self.source, self.test = models, Path(base), source, test

    def start(self, store, by):
        if not begin(store, by):
            return False
        threading.Thread(
            target=update_all,
            args=(store, self.models, self.base, self.source),
            kwargs={"by": by, "test": self.test},
            daemon=True,
        ).start()
        return True


def main(argv=None):
    from strawberrywatch import paths
    from strawberrywatch.watch import models as watch_models
    from strawberrywatch.watch.store_mysql import MysqlStore

    parser = argparse.ArgumentParser(description="Update the website's models from GitHub.")
    parser.add_argument("--by", default="", help="who pressed the button")
    args = parser.parse_args(argv)
    store = MysqlStore()
    began = time.time()
    try:
        result = update_all(
            store, watch_models.registered(), paths.checkpoints_dir(), GitHub(), by=args.by or None
        )
    except Exception as exc:
        logger.exception("model update failed")
        _finish(
            store,
            args.by or None,
            began,
            None,
            "The update stopped with an error. Models it already updated keep their new files.",
            [type(exc).__name__],
        )
        return 1
    logger.info("model update: %s", result["headline"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    raise SystemExit(main())
