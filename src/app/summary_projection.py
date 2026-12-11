"""Disposable sensor blocks derived from an existing, verified summary payload.

Keep the portable summary authoritative. Blocks are tied to its exact bytes, so
old/read-only databases continue to work and no raw measurements are retained.
"""
import hashlib
import json
import sqlite3
import zlib
from src import sensor_names as SN

BLOCK_SIZE = 8
VERSION = 1


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def encode(value):
    return zlib.compress(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    separators=(',', ':')).encode(), level=1)


def decode(value):
    return json.loads(zlib.decompress(value))


def blocks(snapshot):
    rows = snapshot['summary'].get('sensor_series', [])
    keys = snapshot.get('sensor_keys', [])
    if len(keys) != len(rows):
        return None
    common = dict(snapshot, summary=dict(snapshot['summary']))
    common['summary'].pop('sensor_series', None)
    common['sensor_keys'] = []
    common['_projection'] = dict(version=VERSION, keys=keys,
                               labels=[row['sensor'] for row in rows])
    return [(-1, encode(common))] + [
        (start // BLOCK_SIZE, encode(rows[start:start + BLOCK_SIZE]))
        for start in range(0, len(rows), BLOCK_SIZE)]


def publish(connection, archive, token, encoded):
    connection.execute('CREATE TABLE IF NOT EXISTS step_summary_projections ('
                       'archive TEXT NOT NULL, token TEXT NOT NULL, block INTEGER NOT NULL,'
                       'payload BLOB NOT NULL, PRIMARY KEY(archive,block))')
    connection.execute('DELETE FROM step_summary_projections WHERE archive=?', (archive,))
    connection.executemany('INSERT INTO step_summary_projections VALUES(?,?,?,?)',
                          [(archive, token, block, payload) for block, payload in encoded])


def read(connection, archive, token, sensors, sensor_key):
    """Return only matching physical sensors, preserving source order and aliases."""
    try:
        found = connection.execute('SELECT payload FROM step_summary_projections '
                                   'WHERE archive=? AND block=-1 AND token=?',
                                   (archive, token)).fetchone()
        if not found:
            return None
        common = decode(found[0])
        if not isinstance(common, dict) or not isinstance(common.get('summary'), dict):
            return None
        common = SN.normalize(common)
        schema = common.pop('_projection')
        if (not isinstance(schema, dict) or schema['version'] != VERSION or
                not isinstance(schema['keys'], list) or not isinstance(schema['labels'], list) or
                len(schema['keys']) != len(schema['labels'])):
            return None
        schema['labels'] = [SN.name(label) for label in schema['labels']]
        schema['keys'] = [sensor_key(label) for label in schema['labels']]
        wanted = {sensor_key(name) for name in sensors}
        indices = [i for i, (key, label) in enumerate(zip(schema['keys'], schema['labels']))
                   if key in wanted or sensor_key(label) in wanted]
        selected_blocks = sorted({i // BLOCK_SIZE for i in indices})
        rows = {}
        if selected_blocks:
            records = connection.execute('SELECT block,payload FROM step_summary_projections '
                'WHERE archive=? AND token=? AND block IN (' +
                ','.join('?' for _ in selected_blocks) + ')', [archive, token] + selected_blocks)
            rows = {block: SN.normalize(decode(payload)) for block, payload in records}
            if len(rows) != len(selected_blocks):
                return None
        selected = [rows[i // BLOCK_SIZE][i % BLOCK_SIZE] for i in indices]
        if any(not isinstance(row, dict) or row['sensor'] != schema['labels'][i]
               for row, i in zip(selected, indices)):
            return None
        common['summary']['sensor_series'] = selected
        common['sensor_keys'] = [schema['keys'][i] for i in indices]
        return common
    except (sqlite3.Error, ValueError, KeyError, TypeError, IndexError, zlib.error):
        return None
