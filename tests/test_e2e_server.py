"""The browser tests' server keeps its invented data on the project's drive and tidies up after itself."""

import os
import time
from pathlib import Path

from assistant.config import ROOT
from tests import e2e_server


def test_the_browser_test_server_keeps_its_data_inside_the_project() -> None:
    # Not %TEMP% on C:, where every killed server used to leave a folder behind (round 4, row 4.28).
    assert e2e_server.TEMP_ROOT.is_relative_to(ROOT)


def test_folders_left_by_killed_servers_are_removed_and_fresh_ones_kept(tmp_path: Path) -> None:
    old = tmp_path / "pgpt-e2e-old"
    old.mkdir()
    (old / "app.db").write_text("invented")
    fresh = tmp_path / "pgpt-e2e-new"  # a server that may still be running
    fresh.mkdir()
    other = tmp_path / "keep-me"
    other.mkdir()
    now = time.time()
    os.utime(old, (now - 7 * 3600, now - 7 * 3600))
    e2e_server.clean_leftovers(tmp_path, now)
    assert not old.exists() and fresh.exists() and other.exists()
