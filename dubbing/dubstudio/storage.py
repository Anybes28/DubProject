"""Bounded, regenerable caches. Never delete models, samples, projects or exports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {'limit_mb':512,'age_days':14}
LOCK = threading.RLock()
_last_prune = 0.0


def settings(root=None):
    root = Path(root or ROOT)
    try:
        value = json.loads((root/'data/cache-settings.json').read_text(encoding='utf-8'))
        return {'limit_mb':max(32,min(32768,int(value['limit_mb']))),
                'age_days':max(0,min(365,int(value['age_days'])))}
    except (OSError,ValueError,TypeError,KeyError):
        return dict(DEFAULTS)


def save_settings(limit_mb,age_days,root=None):
    if not 32 <= int(limit_mb) <= 32768 or not 0 <= int(age_days) <= 365:
        raise ValueError('Лимит кэша: 32–32768 МБ; срок: 0–365 дней (0 отключает удаление по возрасту).')
    path = Path(root or ROOT)/'data/cache-settings.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'limit_mb':int(limit_mb),'age_days':int(age_days)}),encoding='utf-8')
    temporary.replace(path)


def _safe(path, root):
    # Resolve each actual file, and reject reparse points/junctions at every level.
    base = root.resolve()
    if not path.resolve().is_relative_to(base):
        return False
    current = path
    while current != root and current != current.parent:
        if current.is_symlink() or current.is_junction():
            return False
        current = current.parent
    return current == root


def _walk(folder,root):
    if not folder.exists() or not _safe(folder,root):
        return
    for parent,dirs,names in os.walk(folder,followlinks=False):
        parent = Path(parent)
        dirs[:] = [name for name in dirs if _safe(parent/name,root)]
        for name in names:
            path = parent/name
            if _safe(path,root) and path.is_file():
                yield path


def inventory(root=None,include_tests=True):
    root = Path(root or ROOT).absolute()
    groups = {'ocr':[],'speech':[],'proxies':[],'tests':[]}
    for path in (root/'data/cache').glob('ocr.sqlite3*'):
        if path.name in ('ocr.sqlite3','ocr.sqlite3-journal','ocr.sqlite3-wal','ocr.sqlite3-shm') and path.is_file() and _safe(path,root):
            groups['ocr'].append(path)
    for kind in ('speech','proxies'):
        folder = root/'data/cache'/kind
        suffixes = {'.wav','.tmp'} if kind == 'speech' else {'.mp4'}
        groups[kind] = [path for path in _walk(folder,root) if path.suffix.lower() in suffixes
                        or kind=='speech' and path.name.endswith('.check.json')]
    # These are generated test outputs, only removable by explicit UI selection.
    folders = [*root.glob('validation*'), *(root/'workspace').glob('validation*')] if include_tests else []
    for folder in folders:
        if folder.is_dir():
            groups['tests'].extend(_walk(folder,root))
        elif folder.suffix.lower() == '.png' and _safe(folder,root):
            groups['tests'].append(folder)
    result = {}
    for kind,paths in groups.items():
        result[kind] = []
        for path in paths:
            try:
                stamp = path.stat()
                result[kind].append((path,stamp.st_size,stamp.st_mtime))
            except OSError:
                pass
    return result


def clear_cache(kinds,root=None,protected=()):
    root = Path(root or ROOT).absolute()
    removed,freed,skipped = 0,0,[]
    protected = {Path(path).resolve() for path in protected if path}
    with LOCK:
        groups = inventory(root,include_tests='tests' in kinds)
        for kind in kinds:
            rows = groups.get(kind,[])
            # Never remove a journal if the corresponding DB could not be removed.
            if kind == 'ocr':
                rows.sort(key=lambda item:item[0].name != 'ocr.sqlite3')
            blocked_db = False
            for path,size,stamp in rows:
                if blocked_db or path.resolve() in protected:
                    skipped.append(str(path))
                    continue
                try:
                    if not _safe(path,root):
                        raise OSError('Unsafe cache path')
                    path.unlink()
                    removed += 1
                    freed += size
                except OSError:
                    skipped.append(str(path))
                    if kind == 'ocr':
                        blocked_db = True
    return {'removed':removed,'freed':freed,'skipped':skipped}


def prune_cache(root=None,protected=(),throttle=False):
    global _last_prune
    now = time.time()
    with LOCK:
        if throttle and now-_last_prune < 5:
            return
        _last_prune = now
        root = Path(root or ROOT).absolute()
        config = settings(root)
        groups = inventory(root,include_tests=False)
        protected = {Path(path).resolve() for path in protected if path}
        # OCR is independently bounded by TextCache; it may be open elsewhere.
        ocr_size = sum(size for _,size,_ in groups['ocr'])
        rows = sorted(groups['speech']+groups['proxies'],key=lambda item:item[2])
        size = ocr_size+sum(row[1] for row in rows)
        cap = config['limit_mb']*1048576
        for path,length,stamp in rows:
            expired = config['age_days'] and now-stamp > config['age_days']*86400
            if (size <= cap and not expired) or path.resolve() in protected:
                continue
            # In-flight atomic writes are protected by name; stale temp files expire.
            if (path.suffix == '.tmp' or '.part.' in path.name) and now-stamp < 86400:
                continue
            try:
                if _safe(path,root):
                    path.unlink()
                    size -= length
            except OSError:
                pass
        return size


def format_bytes(size):
    return f'{size/1073741824:.2f} ГБ' if size >= 1073741824 else f'{size/1048576:.1f} МБ'
