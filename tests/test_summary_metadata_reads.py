"""Projection hits must not transfer or hash their authoritative parent BLOB."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import pytest
from src.app import persisted_trends as store
from src.app import summary_projection as projections
from tests.test_persisted_trends import fixture_archive, close_summary_handles


@pytest.mark.parametrize('batched',[False,True])
def test_projection_hit_never_fetches_or_hashes_parent(tmp_path,batched,monkeypatch):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot)
    queries=[];connect=sqlite3.connect
    def traced(*args,**kwargs):
        db=connect(*args,**kwargs);db.set_trace_callback(queries.append);return db
    monkeypatch.setattr(store.sqlite3,'connect',traced)
    monkeypatch.setattr(projections,'digest',lambda payload:(_ for _ in ()).throw(AssertionError('parent hashed')))
    from contextlib import nullcontext
    with store.read_batch([path],projection_only=True) if batched else nullcontext():
        for sensors in [['P1'],['T1'],[],['missing']]:
            assert store.load(path,sensors=sensors)==store.project(snapshot,sensors=sensors)
    parent_selects=[sql for sql in queries if 'SELECT' in sql.upper() and 'FROM step_summaries' in sql]
    assert parent_selects and all('NULL' in sql and 'payload_token' in sql for sql in parent_selects)
    assert not any('length(payload)' in sql for sql in parent_selects)


def test_old_schema_upgrades_once_without_losing_other_sensors(tmp_path):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot);store.close_stores()
    db_path=store.database_path(path)
    with sqlite3.connect(db_path) as db:
        db.execute('DROP TRIGGER step_summary_payload_token_invalidate')
        db.execute('ALTER TABLE step_summaries DROP COLUMN payload_token')
    assert store.load(path,sensors=['P1'])==store.project(snapshot,sensors=['P1'])
    with sqlite3.connect(db_path) as db:
        assert db.execute('SELECT payload_token FROM step_summaries').fetchone()[0]
    with patch.object(projections,'digest',side_effect=AssertionError('repeat parent hash')):
        for sensors in [['T1'],[],['P1','T1']]:
            assert store.load(path,sensors=sensors)==store.project(snapshot,sensors=sensors)


def test_legacy_writer_update_and_replace_invalidate_saved_token(tmp_path):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot)
    for replace in [False,True]:
        snapshot['summary']['sensor_series'][0]['step_stats']['1']['mean']+=10
        with sqlite3.connect(store.database_path(path)) as db:
            if replace:
                db.execute('INSERT OR REPLACE INTO step_summaries (archive,signature,policy,source,source_signature,payload,identity) SELECT archive,signature,policy,source,source_signature,?,identity FROM step_summaries',(projections.encode(snapshot),))
            else:db.execute('UPDATE step_summaries SET payload=?',(projections.encode(snapshot),))
            assert db.execute('SELECT payload_token FROM step_summaries').fetchone()[0]==''
        assert store.load(path,sensors=['P1'])==store.project(snapshot,sensors=['P1'])
        assert store.load(path,sensors=['T1'])==store.project(snapshot,sensors=['T1'])


def test_missing_blocks_fallback_fetches_parent_then_repairs(tmp_path):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot)
    with sqlite3.connect(store.database_path(path)) as db:db.execute('DELETE FROM step_summary_projections WHERE block=0')
    with store.read_batch([path],projection_only=True):
        assert store.load(path,sensors=['T1'])==store.project(snapshot,sensors=['T1'])
    with patch.object(projections,'digest',side_effect=AssertionError('parent rehashed')):
        assert store.load(path,sensors=['P1'])==store.project(snapshot,sensors=['P1'])


def test_full_read_inside_metadata_batch_falls_back_safely(tmp_path):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot)
    with store.read_batch([path],projection_only=True):
        assert store.load(path)==store.project(snapshot)


def test_copied_schema_without_invalidation_trigger_cannot_trust_token(tmp_path):
    path,arch,_=fixture_archive(tmp_path);snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot);store.close_stores()
    snapshot['summary']['sensor_series'][0]['step_stats']['1']['mean']+=50
    with sqlite3.connect(store.database_path(path)) as db:
        db.execute('DROP TRIGGER step_summary_payload_token_invalidate')
        db.execute('UPDATE step_summaries SET payload=?',(projections.encode(snapshot),))
    assert store.load(path,sensors=['P1'])==store.project(snapshot,sensors=['P1'])
    assert store.load(path,sensors=['T1'])==store.project(snapshot,sensors=['T1'])


def test_selected_reads_and_concurrent_saves_never_mix_parent_and_blocks(tmp_path):
    from copy import deepcopy
    path,arch,_=fixture_archive(tmp_path);one=store.make_snapshot(arch);two=deepcopy(one)
    two['summary']['sensor_series'][0]['step_stats']['1']['mean']+=100
    assert store.save(path,one)
    expected=[store.project(v,sensors=['P1']) for v in [one,two]]
    def writer():
        for i in range(20):assert store.save(path,[one,two][i%2])
    def reader():
        for i in range(30):
            with store.read_batch([path],projection_only=True):result=store.load(path,sensors=['P1'])
            # A contended optional cache can miss; it must never return mixed data.
            assert result is None or result in expected
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(writer),pool.submit(reader),pool.submit(reader)]
        for f in futures:f.result()
