"""Durable measured step summaries; raw archive arrays are never stored here."""
import atexit
from collections import OrderedDict
from contextlib import closing, contextmanager
from contextvars import ContextVar
import threading
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import zlib
from src import sensor_names as SN

from src.app import sensor_differences as stats
from src.app import summary_projection as projections

FORMAT_VERSION = 1
CYLINDER_PAIR = ('d_001_PV', 'd_004_PV')
_LOG = logging.getLogger(__name__)
_WRITE_LOCK = threading.RLock()
_WRITE_STORES = OrderedDict()
_DIGESTS = OrderedDict()
_DIGEST_LOCK = threading.RLock()


def close_stores(directory=None):
    """Close bounded writers before retention removes an archive directory (Windows)."""
    parent = Path(directory).resolve() if directory is not None else None
    with _WRITE_LOCK:
        for path in list(_WRITE_STORES):
            if parent is None or parent == path.parent or parent in path.parents:
                connection, _ = _WRITE_STORES.pop(path)
                connection.close()


atexit.register(close_stores)


def _write_store(path):
    # Keep WAL writers open: opening/closing each wafer forces a checkpoint/fsync.
    path = path.resolve()
    identity = (path.stat().st_dev, path.stat().st_ino) if path.is_file() else None
    cached = _WRITE_STORES.pop(path, None)
    if cached is not None and cached[1] == identity:
        _WRITE_STORES[path] = cached
        return cached[0]
    if cached is not None:
        cached[0].close()
    connection = sqlite3.connect(str(path), timeout=1, check_same_thread=False)
    try:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('PRAGMA synchronous=NORMAL')
        connection.execute("""CREATE TABLE IF NOT EXISTS step_summaries (
            archive TEXT PRIMARY KEY, signature TEXT NOT NULL, policy TEXT NOT NULL,
            source TEXT NOT NULL, source_signature TEXT NOT NULL, payload BLOB NOT NULL)""")
        if 'identity' not in {row[1] for row in connection.execute('PRAGMA table_info(step_summaries)')}:
            try:
                connection.execute("ALTER TABLE step_summaries ADD COLUMN identity TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError:
                # Another process may have upgraded the copied DB first.
                if 'identity' not in {row[1] for row in connection.execute('PRAGMA table_info(step_summaries)')}:
                    raise
        if 'payload_token' not in {row[1] for row in connection.execute('PRAGMA table_info(step_summaries)')}:
            try:
                connection.execute("ALTER TABLE step_summaries ADD COLUMN payload_token TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError:
                if 'payload_token' not in {row[1] for row in connection.execute('PRAGMA table_info(step_summaries)')}:
                    raise
        # Legacy writers may replace/update payloads without knowing this column.
        # INSERT OR REPLACE uses the empty default; UPDATE invalidates the token.
        connection.execute("""CREATE TRIGGER IF NOT EXISTS step_summary_payload_token_invalidate
            AFTER UPDATE OF payload ON step_summaries
            BEGIN UPDATE step_summaries SET payload_token='' WHERE archive=NEW.archive; END""")
        connection.commit()
        st = path.stat()
        _WRITE_STORES[path] = (connection, (st.st_dev, st.st_ino))
        while len(_WRITE_STORES) > 8:
            _WRITE_STORES.popitem(last=False)[1][0].close()
        return connection
    except Exception:
        connection.close()
        raise



def policy_key():
    policy = [FORMAT_VERSION, stats.VALVE_PHASE_VERSION, stats.VALVE_PHASE_MARGIN,
              stats.VALVE_PHASE_SCOPE, stats.PHASE_VALVES, stats.SENSOR_ALIASES, stats.PAIRS, CYLINDER_PAIR]
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


def signature(path):
    path = Path(path)
    try:
        st = path.stat()
        return json.dumps([str(path.resolve()), st.st_size, st.st_mtime_ns,
                           st.st_ctime_ns, st.st_ino], separators=(',', ':'))
    except OSError:
        return None


def database_path(path):
    # Archives already live in model/date scopes; equipment is part of their identity.
    return Path(path).parent / '.step_summaries.sqlite3'


def content_digest(path, expected):
    """Bounded streaming hash; no NPZ decode, arrays, inference or statistics."""
    if expected is None or signature(path) != expected:
        return None
    with _DIGEST_LOCK:
        cached = _DIGESTS.get(expected)
        if cached is not None:
            _DIGESTS.move_to_end(expected)
            return cached
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if signature(path) != expected:
        return None
    value = digest.hexdigest()
    with _DIGEST_LOCK:
        _DIGESTS[expected] = value
        while len(_DIGESTS) > 512:
            _DIGESTS.popitem(last=False)
    return value


def _portable_identity(path, before, source='', source_before=''):
    archive_hash = content_digest(path, before)
    source_hash = content_digest(source, source_before) if source else ''
    if not archive_hash or source and not source_hash:
        return None
    try:
        relative = Path(os.path.relpath(source, Path(path).parent)).as_posix() if source else ''
    except ValueError:  # Separate Windows drives cannot have a relative path.
        relative = ''
    return dict(version=1, archive_sha256=archive_hash, source_sha256=source_hash,
                source_relative=relative)


def requested_pairs(pairs):
    return list(stats.PAIRS) + [tuple(p) for p in (pairs or []) if tuple(p) not in stats.PAIRS]


def make_snapshot(archive, pairs=None):
    """Use exactly the existing finite-only statistics and original step boundaries."""
    import re
    import numpy as np
    extras = [CYLINDER_PAIR] + [tuple(p) for p in (pairs or []) if tuple(p) != CYLINDER_PAIR]
    summary = stats.difference_series(archive, pairs=extras)
    meta = archive['meta']
    full = archive.get('trend_actual') is not None and archive.get('trend_step') is not None
    arrays = [(archive['trend_actual'], meta.get('trend_sensor_cols', []))] if full else [
        (archive.get('actual'), meta.get('sensor_cols', [])),
        (archive.get('rca_insen'), meta.get('rca_in_cols', []))]
    count = len(archive['trend_actual'] if full else archive['actual'])
    keys = []
    for array, names in arrays:
        if array is None:
            continue
        array = np.asarray(array)
        if array.ndim != 2 or array.shape != (count, len(names)):
            continue
        for name in names:
            key = stats._sensor_key(name)
            if not re.fullmatch(r'\d+', str(name).strip()) and key not in keys:
                keys.append(key)
    return dict(summary=summary, sensor_keys=keys,
                meta={k: meta[k] for k in ('step_timing', 'source_path') if k in meta})


def project(snapshot, pairs=None, sensors=None):
    """Project a full summary without changing scalar, alias or pair semantics."""
    snapshot = SN.normalize(snapshot)
    summary = dict(snapshot['summary'])
    if 'sensor_series' in summary:
        snapshot['sensor_keys'] = [stats._sensor_key(row['sensor']) for row in summary['sensor_series']]
    available = {(s['left'], s['right']): s for s in summary.get('series', [])}
    wanted = requested_pairs([[SN.name(name) for name in pair] for pair in (pairs or [])])
    if any(pair not in available for pair in wanted):
        return None  # Unseen arbitrary sensor differences need their exact covariance.
    summary['series'] = [available[pair] for pair in wanted]
    if sensors is not None:
        selected = {stats._sensor_key(SN.name(s)) for s in sensors}
        rows = summary.get('sensor_series', [])
        keys = snapshot.get('sensor_keys', [])
        if len(rows) != len(keys):
            return None
        summary['sensor_series'] = [row for row, key in zip(rows, keys)
                                    if key in selected or stats._sensor_key(row['sensor']) in selected]
    return dict(summary=summary, meta=dict(snapshot['meta']))


_READ_BATCH = ContextVar('step_summary_read_batch', default=None)


def _record_columns(connection, projection_only=False):
    columns = {r[1] for r in connection.execute('PRAGMA table_info(step_summaries)')}
    token = ('payload_token' in columns and connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='step_summary_payload_token_invalidate'"
    ).fetchone() is not None)
    payload = 'NULL' if projection_only and token else 'payload'
    return ('signature, policy, source, source_signature, ' + payload
            + (', identity' if 'identity' in columns else ", ''")
            + (', payload_token' if token else ", ''"))


class _ReadBatch:
    """Request-local readers; cached compressed records never exceed 8 MiB."""
    def __init__(self, projection_only=False):
        self.projection_only = projection_only
        self.connections = OrderedDict()
        self.records = OrderedDict()
        self.bytes = 0
        self.limit = 8 * 1024 * 1024

    def connection(self, db):
        if db in self.connections:
            self.connections.move_to_end(db)
            return self.connections[db]
        connection = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=.25)
        try:
            columns = _record_columns(connection, self.projection_only)
        except Exception:
            connection.close()
            raise
        self.connections[db] = (connection, columns)
        while len(self.connections) > 8:
            self.connections.popitem(last=False)[1][0].close()
        return connection, columns

    def prefetch(self, paths):
        groups = {}
        for path in paths:
            path = Path(path)
            groups.setdefault(database_path(path), set()).add(path.name)
        # Oversized payloads are read on demand through the shared connection.
        # CASE avoids fetching a large BLOB only to discard/re-read it later.
        count = max(1, sum(len(names) for names in groups.values()))
        payload_limit = max(0, self.limit // count - 1024)
        for db, names in groups.items():
            if not db.is_file():
                continue
            try:
                connection, columns = self.connection(db)
                names = sorted(names)
                for start in range(0, len(names), 64):
                    batch = names[start:start+64]
                    prefetch_columns = columns.replace('payload,', 'CASE WHEN length(payload)<=? THEN payload ELSE NULL END,', 1)
                    values = ([payload_limit] if 'length(payload)' in prefetch_columns else []) + batch
                    cursor = connection.execute('SELECT archive, ' + prefetch_columns +
                        ' FROM step_summaries WHERE archive IN (' + ','.join('?' for _ in batch) + ')', values)
                    for record in cursor:
                        try:
                            size = sum(len(v) for v in record[1:] if isinstance(v, (str, bytes))) + 1024
                            if record[5] is None and not self.projection_only:
                                continue
                        except TypeError:
                            continue
                        if size > self.limit:
                            continue
                        while self.records and self.bytes + size > self.limit:
                            _, old = self.records.popitem(last=False)
                            self.bytes -= old[1]
                        self.records[(db, record[0])] = (record[1:], size)
                        self.bytes += size
            except (OSError, sqlite3.Error):
                continue

    def get(self, db, archive):
        found = self.records.pop((db, archive), None)
        if found is not None:
            self.bytes -= found[1]
            return found[0]
        connection, columns = self.connection(db)
        return connection.execute('SELECT ' + columns + ' FROM step_summaries WHERE archive=?', (archive,)).fetchone()

    def close(self):
        for connection, _ in self.connections.values():
            connection.close()
        self.connections.clear()
        self.records.clear()
        self.bytes = 0


@contextmanager
def read_batch(paths, projection_only=False):
    """Share one schema check/reader per DB and prefetch only this HTTP batch."""
    existing = _READ_BATCH.get()
    if existing is not None:
        yield existing
        return
    reader = _ReadBatch(projection_only)
    token = _READ_BATCH.set(reader)
    try:
        reader.prefetch(paths)
        yield reader
    finally:
        _READ_BATCH.reset(token)
        reader.close()


def _projected_snapshot(db, archive, token, sensors):
    reader = _READ_BATCH.get()
    if reader is not None:
        connection, _ = reader.connection(db)
        return projections.read(connection, archive, token, sensors, stats._sensor_key)
    with closing(sqlite3.connect(str(db), timeout=.25)) as connection:
        return projections.read(connection, archive, token, sensors, stats._sensor_key)


def _publish_projection(connection, archive, token, encoded):
    # Optional derived blocks must never roll back a durable inspection summary.
    connection.execute('SAVEPOINT sensor_projection')
    try:
        projections.publish(connection, archive, token, encoded)
        connection.execute('RELEASE sensor_projection')
    except sqlite3.Error:
        connection.execute('ROLLBACK TO sensor_projection')
        connection.execute('RELEASE sensor_projection')


def _prepare_projection(db, archive, payload, snapshot, token):
    encoded = projections.blocks(snapshot)
    if encoded is None:
        return
    try:
        with _WRITE_LOCK:
            connection = _write_store(db)
            with connection:
                current = connection.execute('SELECT payload FROM step_summaries WHERE archive=?',
                                             (archive,)).fetchone()
                if current and current[0] == payload:
                    _publish_projection(connection, archive, token, encoded)
                    connection.execute('UPDATE step_summaries SET payload_token=? WHERE archive=?', (token, archive))
    except (OSError, sqlite3.Error):
        pass  # Read-only copied databases still use the authoritative payload.


def load(path, pairs=None, sensors=None, source_resolver=None, enrich_legacy=True, _force_payload=False):
    """Reuse copied summaries only after verifying their complete file contents."""
    sensors = None if sensors is None else [SN.name(name) for name in sensors]
    path = Path(path)
    before = signature(path)
    db = database_path(path)
    if before is None or not db.is_file():
        return None
    try:
        reader = _READ_BATCH.get()
        if reader is not None and not _force_payload:
            row = reader.get(db, path.name)
        else:
            with closing(sqlite3.connect(str(db), timeout=.25)) as connection:
                row = connection.execute('SELECT ' + _record_columns(connection, sensors is not None and not _force_payload) +
                    ' FROM step_summaries WHERE archive=?', (path.name,)).fetchone()
        if not row or row[1] != policy_key():
            return None
        identity = json.loads(row[5]) if row[5] else None
        moved = row[0] != before
        if moved and (not identity or identity.get('version') != 1 or
                      content_digest(path, before) != identity.get('archive_sha256')):
            return None
        source, source_before = row[2], row[3]
        if source:
            resolved = source_resolver('' if moved else source) if source_resolver else None
            if resolved is not None:
                source = str(Path(resolved).resolve())
            elif moved and identity and identity.get('source_relative'):
                candidate = path.parent / identity['source_relative']
                if candidate.is_file():
                    source = str(candidate.resolve())
            source_before = signature(source)
            if source_before is None:
                return None
            if source_before != row[3] and (not identity or
                    content_digest(source, source_before) != identity.get('source_sha256')):
                return None
        token = (row[6] or (projections.digest(row[4]) if row[4] is not None else None)) if sensors is not None else None
        snapshot = _projected_snapshot(db, path.name, token, sensors) if sensors is not None and token else None
        if snapshot is None:
            if row[4] is None:
                return load(path, pairs, sensors, source_resolver, enrich_legacy, _force_payload=True)
            snapshot = json.loads(zlib.decompress(row[4]))
            if sensors is not None:
                _prepare_projection(db, path.name, row[4], snapshot, token)
        elif sensors is not None and not row[6] and row[4] is not None:
            # Upgrade an existing projection once; legacy/read-only DBs stay valid.
            _prepare_projection(db, path.name, row[4], json.loads(zlib.decompress(row[4])), token)
        if source and 'source_path' in snapshot['meta']:
            snapshot['meta']['source_path'] = source
        result = project(snapshot, pairs, sensors)
        if signature(path) != before or source and signature(source) != source_before:
            return None
        if result is None:
            return None
        # Enrich an old DB only while its original signatures still match.
        # A legacy row copied before enrichment falls back once, never trusts
        # filename, size or timestamps as proof that its payload is identical.
        if identity is None and enrich_legacy:
            identity = _portable_identity(path, before, source, source_before)
        if identity and (not row[5] or moved or source_before != row[3]):
            try:
                updated = dict(identity)
                if source:
                    try:
                        updated['source_relative'] = Path(os.path.relpath(source, path.parent)).as_posix()
                    except ValueError:
                        updated['source_relative'] = ''
                with _WRITE_LOCK:
                    connection = _write_store(db)
                    with connection:
                        if signature(path) == before and (not source or signature(source) == source_before):
                            connection.execute('UPDATE step_summaries SET signature=?, source=?, source_signature=?, identity=? ' +
                                ('WHERE archive=? AND signature=? AND policy=? AND source_signature=? AND ' +
                                 ('payload_token=?' if row[4] is None else 'payload=?')),
                                (before, source, source_before, json.dumps(updated), path.name, row[0], row[1], row[3], row[6] if row[4] is None else row[4]))
            except (OSError, sqlite3.Error):
                pass  # A read-only copied DB can still yield verified statistics.
        return result if signature(path) == before and (not source or signature(source) == source_before) else None
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, zlib.error):
        return None  # An unavailable summary store never hides a valid raw archive.


def save(path, snapshot, source=None, expected_signature=None, expected_source_signature=None):
    """Atomically replace one summary; only complete physical sensor blocks qualify."""
    path = Path(path)
    summary = snapshot.get('summary', {})
    if summary.get('sensor_scope') != 'full_block' or summary.get('zero_step_version') != 1:
        return False
    before = signature(path)
    if before is None or expected_signature is not None and before != expected_signature:
        return False
    source_path = str(Path(source).resolve()) if source is not None else ''
    source_signature = signature(source_path) if source_path else ''
    if source_path and (source_signature is None or expected_source_signature is not None and source_signature != expected_source_signature):
        return False
    try:
        identity = _portable_identity(path, before, source_path, source_signature)
        if identity is None:
            return False
        payload = zlib.compress(json.dumps(snapshot, ensure_ascii=False, allow_nan=False,
                                           separators=(',', ':')).encode(), level=1)
        token = projections.digest(payload)
        encoded = projections.blocks(snapshot)
        with _WRITE_LOCK:
            connection = _write_store(database_path(path))
            with connection:
                if signature(path) != before or source_path and signature(source_path) != source_signature:
                    return False
                connection.execute('INSERT OR REPLACE INTO step_summaries '
                    '(archive, signature, policy, source, source_signature, payload, identity, payload_token) VALUES (?,?,?,?,?,?,?,?)',
                    (path.name, before, policy_key(), source_path, source_signature, payload, json.dumps(identity), token))
                if encoded is not None:
                    _publish_projection(connection, path.name, token, encoded)
        return True
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return False


def persist_arrays(path, arrays):
    """Run inside the archive writer, reusing its arrays instead of opening the NPZ."""
    if 'trend_actual' not in arrays or 'trend_step' not in arrays or 'meta_json' not in arrays:
        return False
    before = signature(path)
    try:
        meta = json.loads(bytes(arrays['meta_json']).decode('utf-8'))
        archive = dict(meta=meta, **{k: arrays[k] for k in
                       ('step', 'actual', 'trend_actual', 'trend_step', 'rca_io', 'rca_insen') if k in arrays})
        return save(path, make_snapshot(archive), expected_signature=before)
    except Exception:  # Archive durability and inspection must not depend on derived data.
        _LOG.exception('Step summary could not be prepared for %s', path)
        return False
