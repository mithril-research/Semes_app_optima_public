"""Selected sensors decode bounded DB blocks without trusting stale projections."""
import json
import sqlite3
from unittest.mock import patch

from src.app import persisted_trends as store
from src.app import summary_projection as projections
from tests.test_persisted_trends import fixture_archive, close_summary_handles


def test_selected_reads_never_decode_full_payload_and_preserve_aliases(tmp_path):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    with sqlite3.connect(store.database_path(path)) as db:
        payload = db.execute('SELECT payload FROM step_summaries').fetchone()[0]
    original = store.zlib.decompress
    def narrow_only(blob, *args):
        assert blob != payload, 'selected sensor reopened full summary'
        return original(blob, *args)
    with patch.object(store.zlib, 'decompress', side_effect=narrow_only):
        for sensors in ([], ['P1'], ['T1'], ['missing'], ['T1', 'P1']):
            result = store.load(path, sensors=sensors)
            assert result == store.project(snapshot, sensors=sensors)
    assert store.load(path) == store.project(snapshot)


def test_legacy_projection_built_once_and_survives_reader_restart(tmp_path):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    with sqlite3.connect(store.database_path(path)) as db:
        db.execute('DROP TABLE step_summary_projections')
        payload = db.execute('SELECT payload FROM step_summaries').fetchone()[0]
    reads = []
    original = store.zlib.decompress
    def decode(blob, *args):
        if blob == payload: reads.append(1)
        return original(blob, *args)
    with patch.object(store.zlib, 'decompress', side_effect=decode):
        assert store.load(path, sensors=['P1']) == store.project(snapshot, sensors=['P1'])
        store.close_stores()
        assert store.load(path, sensors=['T1']) == store.project(snapshot, sensors=['T1'])
        assert store.load(path, sensors=[]) == store.project(snapshot, sensors=[])
    assert len(reads) == 1


def test_replaced_parent_payload_cannot_use_old_blocks(tmp_path):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    snapshot['summary']['sensor_series'][0]['step_stats']['1']['mean'] = 9876
    with sqlite3.connect(store.database_path(path)) as db:
        db.execute('UPDATE step_summaries SET payload=?', (projections.encode(snapshot),))
    assert store.load(path, sensors=['P1']) == store.project(snapshot, sensors=['P1'])


def test_corrupt_or_missing_blocks_fall_back_and_repair(tmp_path):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    for mutation in ("UPDATE step_summary_projections SET payload=x'00' WHERE block=0",
                     'DELETE FROM step_summary_projections WHERE block=0'):
        with sqlite3.connect(store.database_path(path)) as db: db.execute(mutation)
        assert store.load(path, sensors=['P1']) == store.project(snapshot, sensors=['P1'])
        with sqlite3.connect(store.database_path(path)) as db:
            assert db.execute('SELECT count(*) FROM step_summary_projections').fetchone()[0] == 2


def test_readonly_old_db_still_returns_same_result(tmp_path, monkeypatch):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    with sqlite3.connect(store.database_path(path)) as db: db.execute('DROP TABLE step_summary_projections')
    monkeypatch.setattr(store, '_write_store', lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError('readonly')))
    assert store.load(path, sensors=['T1']) == store.project(snapshot, sensors=['T1'])


def test_selected_blocks_preserve_order_and_eight_sensor_bound(tmp_path):
    from copy import deepcopy
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    row = snapshot['summary']['sensor_series'][0]
    rows = [dict(deepcopy(row), sensor='Sensor_'+str(i)) for i in range(25)]
    snapshot['sensor_keys'] = [store.stats._sensor_key(row['sensor']) for row in rows]
    snapshot['summary']['sensor_series'] = rows
    assert store.save(path, snapshot)
    sizes = []
    original = projections.decode
    def decode(blob):
        result = original(blob)
        if isinstance(result, list): sizes.append(len(result))
        return result
    with patch.object(projections, 'decode', side_effect=decode):
        assert store.load(path, sensors=['Sensor_24', 'Sensor_9']) == store.project(snapshot, sensors=['Sensor_24', 'Sensor_9'])
    assert sizes == [8, 1]


def test_projection_write_failure_does_not_rollback_parent(tmp_path, monkeypatch):
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    monkeypatch.setattr(projections, 'publish', lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError('failed')))
    assert store.save(path, snapshot)
    assert store.load(path, sensors=['P1']) == store.project(snapshot, sensors=['P1'])


def test_concurrent_selected_reads_do_not_share_mutable_results(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path, archive, _ = fixture_archive(tmp_path)
    snapshot = store.make_snapshot(archive)
    assert store.save(path, snapshot)
    def query(i):
        sensors = ['P1'] if i % 2 else ['T1']
        with store.read_batch([path]):
            result = store.load(path, sensors=sensors)
        assert result == store.project(snapshot, sensors=sensors)
        result['summary']['sensor_series'][0]['step_stats'].clear()
        result['summary']['process_steps'].clear()
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(query, range(32)))
    assert store.load(path, sensors=['P1']) == store.project(snapshot, sensors=['P1'])


def test_selected_projection_still_checks_archive_source_and_policy(tmp_path, monkeypatch):
    path, archive, _ = fixture_archive(tmp_path)
    source = tmp_path / 'raw.csv'; source.write_text('original')
    assert store.save(path, store.make_snapshot(archive), source=source)
    assert store.load(path, sensors=['T1'])
    source.write_text('updated')
    assert store.load(path, sensors=['T1']) is None
    assert store.save(path, store.make_snapshot(archive), source=source)
    monkeypatch.setattr(store, 'FORMAT_VERSION', 999)
    assert store.load(path, sensors=['T1']) is None
    monkeypatch.setattr(store, 'FORMAT_VERSION', 1)
    path.unlink()
    assert store.load(path, sensors=['T1']) is None
