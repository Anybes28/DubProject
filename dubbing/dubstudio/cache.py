"""Small persistent caches. Keys include file revisions, never giant file contents."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from .storage import settings

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"


def revision(path):
    if not path:
        return None
    path = Path(path)
    try:
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    except OSError:
        return [str(path), "missing"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class TextCache:
    def __init__(self, path=None):
        path = Path(path or CACHE_DIR / "ocr.sqlite3")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10)
        self.path = path
        self.max_bytes = min(64*1048576,settings()['limit_mb']*1048576//4)
        self.db.execute('PRAGMA busy_timeout=100')
        self.db.execute("CREATE TABLE IF NOT EXISTS frames (key TEXT PRIMARY KEY, text TEXT, confidence REAL)")
        self.writes = 0
        self.writable = True

    def get(self, key):
        try:
            return self.db.execute("SELECT text,confidence FROM frames WHERE key=?", (key,)).fetchone()
        except sqlite3.Error:
            return None

    def put(self, key, text, confidence):
        if not self.writable:
            return
        try:
            self.db.execute("INSERT OR REPLACE INTO frames VALUES (?,?,?)", (key, text, confidence))
            self.writes += 1
            if self.writes % 100 == 0:
                self.db.commit()
                self.trim()
        except sqlite3.Error:
            self.db.rollback()
            self.writable = False

    def trim(self):
        pages = self.db.execute('PRAGMA page_count').fetchone()[0]
        page_size = self.db.execute('PRAGMA page_size').fetchone()[0]
        if pages*page_size > self.max_bytes:
            rows = self.db.execute('SELECT COUNT(*) FROM frames').fetchone()[0]
            keep = max(0,int(rows*self.max_bytes/(pages*page_size)*.7))
            self.db.execute('DELETE FROM frames WHERE rowid NOT IN (SELECT rowid FROM frames ORDER BY rowid DESC LIMIT ?)',(keep,))
            self.db.commit()
            self.db.execute('VACUUM')

    def close(self):
        try:
            self.db.commit()
            if self.writable:
                self.trim()
            if self.path.exists():
                self.path.touch()
        except (sqlite3.Error,OSError):
            pass
        finally:
            self.db.close()
