"""Partitioned metadata indexes for chamber status and Overview date options.

Indexes live beside archives so copies remain portable. No raw arrays, sensor
names, model objects or global history index are stored or required here.
"""
from contextlib import closing
import zipfile
import datetime as dt
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from src.app.equipment_dashboard import equipment_id, row_equipment

_LOG = logging.getLogger(__name__)
DB_NAME = '.chamber_status_v1.sqlite3'


def _signature(path):
    stat = path.stat()
    return json.dumps([stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])


def directory_rows(directory, read_row):
    """Reopen only new/replaced NPZs; stat discovery also detects manual deletion."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    paths = sorted(directory.glob('*.npz'))
    if not paths:
        return []
    connection = None
    cached = {}
    try:
        connection = sqlite3.connect(str(directory / DB_NAME), timeout=1)
        connection.execute('CREATE TABLE IF NOT EXISTS metadata (archive TEXT PRIMARY KEY, signature TEXT NOT NULL, payload TEXT NOT NULL)')
        cached = {name: (signature, payload) for name, signature, payload in connection.execute('SELECT archive, signature, payload FROM metadata')}
    except sqlite3.Error as error:
        _LOG.warning('Chamber status metadata cache unavailable: %s', error)
        if connection is not None:
            connection.close()
        connection = None
    result, changed, seen = [], [], set()
    try:
        for path in paths:
            seen.add(path.name)
            try:
                signature = _signature(path)
                hit = cached.get(path.name)
                row = None
                if hit and hit[0] == signature:
                    try:
                        row = json.loads(hit[1])
                        if not isinstance(row, dict):
                            row = None
                    except (ValueError, TypeError):
                        pass
                if row is None:
                    row = read_row(path)
                    # Do not publish data read while another process replaced the archive.
                    if signature != _signature(path):
                        continue
                    changed.append((path.name, signature, json.dumps(row, ensure_ascii=False)))
                result.append(row)
            except (OSError, ValueError, KeyError, EOFError, TypeError, AttributeError, zipfile.BadZipFile):
                # Broken/transient archives are retried rather than cached as healthy.
                continue
        if connection is not None:
            try:
                connection.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?,?)', changed)
                connection.executemany('DELETE FROM metadata WHERE archive=?', [(name,) for name in cached if name not in seen])
                connection.commit()
            except sqlite3.Error as error:
                _LOG.warning('Chamber status cache update skipped: %s', error)
        return result
    finally:
        if connection is not None:
            connection.close()


def selected_directories(archive, equipment, model_ids, start=None, end=None):
    """Enumerate date names only; never traverse other model/equipment partitions."""
    archive = Path(archive)
    if not archive.is_dir():
        return
    equipment = equipment_id(equipment)
    first = start.date() if start is not None else None
    last = (end - dt.timedelta(microseconds=1)).date() if end is not None else None
    scopes = sorted({'model_' + hashlib.sha256(mid.encode('utf-8')).hexdigest()[:24] for mid in model_ids})
    owner = 'equipment_' + hashlib.sha256(equipment.encode('utf-8')).hexdigest()[:24] if equipment else None
    for root in sorted(archive.iterdir()):
        try:
            day = dt.date.fromisoformat(root.name)
        except ValueError:
            continue
        if not root.is_dir() or first is not None and day < first or last is not None and day > last:
            continue
        yield root  # Legacy flat archives.
        for scope in scopes:
            model = root / scope
            yield model
            if owner:
                yield model / owner
            elif model.is_dir():
                yield from sorted(model.glob('equipment_*'))


def partition_signature(archive, equipment, model_ids, start=None, end=None):
    """Cheap response invalidation without opening NPZs or global history."""
    digest = hashlib.sha256()
    for directory in selected_directories(archive, equipment, model_ids, start, end):
        if directory.is_dir():
            for path in sorted(directory.glob('*.npz')):
                try:
                    digest.update(json.dumps([str(path), _signature(path)], separators=(',', ':')).encode())
                except FileNotFoundError:
                    continue
    return digest.hexdigest()


def window_rows(archive, equipment, model_ids, read_row, start=None, end=None):
    rows = []
    for directory in selected_directories(archive, equipment, model_ids, start, end):
        for row in directory_rows(directory, read_row):
            if equipment and row_equipment(row) != equipment_id(equipment):
                continue
            try:
                stamp = dt.datetime.fromisoformat(str(row.get('ts') or ''))
                if (start is None or start <= stamp) and (end is None or stamp < end):
                    rows.append(row)
            except (TypeError, ValueError):
                continue
    return rows


def recent_rows(archive, now, equipment, model_ids, read_row):
    return window_rows(archive, equipment, model_ids, read_row,
                       now-dt.timedelta(hours=1), now+dt.timedelta(microseconds=1))


def publish(path, row):
    """Publish writer-owned metadata without rereading the finished NPZ."""
    path = Path(path)
    try:
        with closing(sqlite3.connect(str(path.parent / DB_NAME), timeout=1)) as connection, connection:
            connection.execute('CREATE TABLE IF NOT EXISTS metadata (archive TEXT PRIMARY KEY, signature TEXT NOT NULL, payload TEXT NOT NULL)')
            connection.execute('INSERT OR REPLACE INTO metadata VALUES (?,?,?)',
                               (path.name, _signature(path), json.dumps(row, ensure_ascii=False)))
    except (OSError, sqlite3.Error) as error:
        # The derived cache must never turn a successful inspection into a failure.
        _LOG.warning('Chamber status metadata publication skipped: %s', error)
