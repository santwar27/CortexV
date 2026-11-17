"""Morning briefings older than ~1 month are pruned (Pedro, 17/11/26)."""
from datetime import datetime, timezone

import src.daily_driver as dd


def test_old_briefings_pruned_recent_and_other_files_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "_BRIEFINGS_DIR", str(tmp_path))
    for name in ("2026-06-05.md", "2026-10-16.md", "2026-10-17.md",
                 "2026-11-16.md", "notes.md", "2026-13-40.md"):
        (tmp_path / name).write_text("x")
    now = datetime(2026, 11, 17, 8, 0, tzinfo=timezone.utc)
    assert dd._write_briefing("hoje", now)
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["2026-10-17.md", "2026-11-16.md", "2026-11-17.md",
                    "2026-13-40.md", "notes.md"]


def test_missing_dir_is_harmless(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "_BRIEFINGS_DIR", str(tmp_path / "nope"))
    assert dd._prune_old_briefings(datetime(2026, 11, 17, tzinfo=timezone.utc)) == 0
