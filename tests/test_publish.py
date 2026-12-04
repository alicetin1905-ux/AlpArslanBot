import json
import subprocess

from btcbot.publish import build_snapshot, pages_url, push
from tests.test_dashboard import dash  # noqa: F401  (fixture)


def test_pages_url():
    assert pages_url("https://github.com/Alicetin1905-ux/AlpArslanBot.git") == \
        "https://alicetin1905-ux.github.io/AlpArslanBot/"
    assert pages_url("git@github.com:owner/repo.git") == "https://owner.github.io/repo/"
    assert pages_url("/some/local/path.git") is None


def test_snapshot_is_static_and_has_no_secrets(dash, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DASHBOARD_TOKEN", "supergeheim")
    info = build_snapshot(dash.cfg, tmp_path, interval_minutes=10)
    html = (tmp_path / "index.html").read_text()
    assert '<meta name="btcbot-static" content="1">' in html and (tmp_path / ".nojekyll").exists()
    state = json.loads((tmp_path / "data" / "state.json").read_text())
    assert state["static"] is True and state["publish_interval"] == 600
    for name in ("trade", "trend", "open_interest"):
        for h in (6, 24, 72, 168, 720):
            assert (tmp_path / "data" / f"agent-{name}-{h}.json").exists()
    assert json.loads((tmp_path / "data" / "series-24.json").read_text())["rows"]
    everything = "".join(p.read_text() for p in (tmp_path / "data").iterdir())
    assert "supergeheim" not in everything and "supergeheim" not in html
    assert info["files"] == len(list((tmp_path / "data").iterdir())) + 1


def test_push_keeps_a_single_commit(dash, tmp_path):  # noqa: F811
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work = tmp_path / "work"
    work.mkdir()
    for _ in range(3):
        build_snapshot(dash.cfg, work, 10)
        push(work, str(remote), "gh-pages")
    log = subprocess.run(["git", "--git-dir", str(remote), "log", "--oneline", "gh-pages"],
                         check=True, text=True, stdout=subprocess.PIPE).stdout.strip().splitlines()
    assert len(log) == 1
    files = subprocess.run(["git", "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "gh-pages"],
                           check=True, text=True, stdout=subprocess.PIPE).stdout.split()
    assert "index.html" in files and "data/state.json" in files
