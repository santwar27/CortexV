"""Nightly Palace snapshots older than 30 days are pruned (Pedro, 17/11/26)."""
from datetime import datetime, timedelta, timezone

from src.core.studier import NightlyStudier


def test_old_backups_pruned_others_kept(tmp_path):
    today = datetime.now(timezone.utc).date()
    old = (today - timedelta(days=31)).isoformat() + ".db"
    edge = (today - timedelta(days=30)).isoformat() + ".db"
    recent = today.isoformat() + ".db"
    for name in (old, edge, recent, "memory_db", "chromadb_x.tar.gz", "2026-13-40.db"):
        (tmp_path / name).write_text("x")
    st = NightlyStudier.__new__(NightlyStudier)
    assert st._prune_old_backups(tmp_path) == 1
    left = {p.name for p in tmp_path.iterdir()}
    assert old not in left
    assert {edge, recent, "memory_db", "chromadb_x.tar.gz", "2026-13-40.db"} <= left


def test_missing_dir_is_harmless(tmp_path):
    st = NightlyStudier.__new__(NightlyStudier)
    assert st._prune_old_backups(tmp_path / "nope") == 0
