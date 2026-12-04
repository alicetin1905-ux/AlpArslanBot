"""Publish a read-only snapshot of the dashboard to GitHub Pages.

    python -m btcbot publish            # once (the first time: log in to GitHub when git asks)
    python -m btcbot publish --loop     # every publish.interval_minutes (or publish.enabled in `run`)

The bot keeps running on your own computer; GitHub Pages can only serve files.
Each publish writes index.html + data/*.json (the same data the local dashboard
API serves) to the branch `publish.branch` (gh-pages) as a single commit that is
replaced every time, so the repository does not grow.

Everything on that page is PUBLIC: balance, trades, agent scores and config.
No API keys or .env values are ever written.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

from .dashboard.server import INDEX, Dashboard

log = logging.getLogger(__name__)

HOURS = (6, 24, 72, 168, 720)
MAX_DETAIL_POINTS = 250
STATIC_MARKER = '<meta name="btcbot-static" content="1">'


def _thin(points: list, n: int) -> list:
    if len(points) <= n:
        return points
    step = len(points) / n
    return [points[int(i * step)] for i in range(n)] + [points[-1]]


def _write(path: Path, obj) -> int:
    data = json.dumps(obj, default=str, separators=(",", ":")).encode()
    path.write_bytes(data)
    return len(data)


def build_snapshot(cfg: dict, out_dir: Path, interval_minutes: float) -> dict:
    """Write index.html and data/*.json for a static, read-only dashboard."""
    out_dir = Path(out_dir)
    data = out_dir / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    dash = Dashboard(cfg)
    dash.token = None
    size = 0
    state = dash.state()
    state.update(published_at=int(time.time() * 1000), publish_interval=float(interval_minutes) * 60,
                 static=True, paused=state.get("paused"), closing=False)
    size += _write(data / "state.json", state)
    for h in HOURS:
        size += _write(data / f"series-{h}.json", dash.series(h))
    names = ["trade"] + [a["name"] for a in state.get("agents", [])]
    for name in names:
        for h in HOURS:
            try:
                a = dash.agent(name, h)
            except KeyError:
                continue
            if a.get("detail_series"):
                a["detail_series"] = {k: _thin(v, MAX_DETAIL_POINTS) for k, v in a["detail_series"].items()}
            size += _write(data / f"agent-{name}-{h}.json", a)
    size += _write(data / "reports.json", dash.report_files())
    html = INDEX.read_text(encoding="utf-8").replace("<head>", "<head>\n" + STATIC_MARKER, 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("")
    return {"files": len(list(data.iterdir())) + 1, "bytes": size + len(html)}


def _git(repo: Path, *args: str, interactive: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if not interactive:
        env["GIT_TERMINAL_PROMPT"] = "0"          # never hang in the background waiting for a password
    return subprocess.run(["git", *args], cwd=repo, env=env, check=check, text=True,
                          stdout=subprocess.PIPE if not interactive else None,
                          stderr=subprocess.PIPE if not interactive else None)


def remote_url(project_dir: Path = Path(".")) -> str:
    out = subprocess.run(["git", "remote", "get-url", "origin"], cwd=project_dir, check=True,
                         text=True, stdout=subprocess.PIPE).stdout.strip()
    if not out:
        raise RuntimeError("geen git-remote 'origin' gevonden")
    return out


def pages_url(remote: str) -> str | None:
    """https://<owner>.github.io/<repo>/ for a GitHub remote."""
    r = remote.strip().removesuffix(".git")
    for prefix in ("https://github.com/", "git@github.com:", "ssh://git@github.com/"):
        if r.startswith(prefix):
            owner, _, repo = r[len(prefix):].partition("/")
            if owner and repo:
                return f"https://{owner.lower()}.github.io/{repo}/"
    return None


def push(work: Path, remote: str, branch: str, interactive: bool = False) -> None:
    """Commit the contents of `work` as the only commit on `branch` and force-push it."""
    if not (work / ".git").exists():
        _git(work, "init", "-q")
        _git(work, "config", "user.name", "AlpArslanBot")
        _git(work, "config", "user.email", "publish@alparslanbot.invalid")
    _git(work, "checkout", "-q", "-B", branch)
    _git(work, "add", "-A")
    has_head = _git(work, "rev-parse", "--verify", "-q", "HEAD", check=False).returncode == 0
    msg = "Dashboard snapshot " + time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if has_head:
        _git(work, "commit", "-q", "--amend", "--allow-empty", "-m", msg)
    else:
        _git(work, "commit", "-q", "--allow-empty", "-m", msg)
    res = _git(work, "push", "-q", "-f", remote, f"{branch}:{branch}", interactive=interactive, check=False)
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()
        raise RuntimeError("git push mislukt" + (": " + err[-1] if err else "") +
                           " - draai `python -m btcbot publish` één keer met de hand en log in bij GitHub")


def publish_once(cfg: dict, interactive: bool = False) -> str | None:
    pc = cfg.get("publish") or {}
    work = Path(pc.get("dir", ".publish"))
    work.mkdir(parents=True, exist_ok=True)
    info = build_snapshot(cfg, work, float(pc.get("interval_minutes", 10)))
    remote = pc.get("remote") or remote_url()
    push(work, remote, pc.get("branch", "gh-pages"), interactive=interactive)
    url = pages_url(remote)
    log.info("dashboard gepubliceerd (%d bestanden, %.1f MB)%s", info["files"], info["bytes"] / 1e6,
             f" -> {url}" if url else "")
    return url


def publish_forever(cfg: dict, skip_first: bool = False) -> None:
    interval = float((cfg.get("publish") or {}).get("interval_minutes", 10)) * 60
    if skip_first:
        time.sleep(interval)
    while True:
        started = time.monotonic()
        try:
            publish_once(cfg)
        except Exception as exc:
            log.warning("publiceren mislukt: %s", exc)
        time.sleep(max(30.0, interval - (time.monotonic() - started)))
