"""Durable physical step summaries must match raw computations across restarts."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from src import sensor_names as SN
from src.app import persisted_trends as store
from src.app.sensor_differences import TrendSummaryCache, difference_series


def fixture_archive(tmp_path, filename='wafer.npz', offset=0):
    path=tmp_path/filename;path.parent.mkdir(parents=True,exist_ok=True)
    step=np.repeat([0,1,2,0,3,4,0],5)
    actual=np.arange(len(step)*4,dtype=np.float32).reshape(-1,4)+offset
    actual[8,0]=np.nan;actual[9,1]=np.inf
    names=['P1','T1','d_001_PV','d_004_PV']
    meta=dict(model='m',trend_sensor_cols=names,sensor_cols=['P1'],trend_zero_version=1,
              step_timing=dict(version=3,steps={'1':{'seconds':5},'2':{'seconds':5},'3':{'seconds':5},'4':{'seconds':5}}))
    arch=dict(meta=meta,step=step,actual=actual[:,:1],trend_actual=actual,trend_step=step)
    arrays=dict(**{k:v for k,v in arch.items() if k!='meta'},meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
    np.savez_compressed(path,**arrays)
    return path,arch,arrays


def server_function(name):
    tree=ast.parse(Path('src/app/server.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    fn.decorator_list=[]
    for arg in fn.args.args:arg.annotation=None
    fn.returns=None
    return compile(ast.Module(body=[fn],type_ignores=[]),'<actual-server>','exec')


def summary_reader(path):
    ns=dict(SN=SN,np=np,json=json,_archive_path=lambda *a:path,_model_id=lambda:'m',
            _TREND_SUMMARY_CACHE=TrendSummaryCache(),_ARCHIVE_Q=None,
            _trend_original_path=lambda *a:None)
    exec(server_function('_trend_summary'),ns)
    return ns


def test_archive_writer_prepares_summary_database_without_reopening_npz(tmp_path):
    import os,threading
    from src.app.server import _archive_history_row
    path,arch,arrays=fixture_archive(tmp_path)
    ns=dict(SN=SN,Path=Path,np=np,json=json,os=os,_HIST_LOCK=threading.Lock(),_HIST_IDX={},
            _archive_history_row=_archive_history_row)
    exec(server_function('_atomic_savez'),ns)
    with patch.object(np,'load',side_effect=AssertionError('writer must reuse arrays')):
        ns['_atomic_savez'](path,arrays)
    assert store.database_path(path).exists()
    assert ns['_HIST_IDX']['revision']==1


def test_sensor_selections_and_cylinder_share_one_durable_snapshot(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    assert store.persist_arrays(path,arrays)
    with patch.object(np,'load',side_effect=AssertionError('raw archive opened')),\
         patch('src.app.sensor_differences.difference_series',side_effect=AssertionError('statistics recalculated')):
        for sensors in (None,[],['T1'],['P1','T1'],['missing']):
            # Compute expected outside the patched implementation below.
            value=store.load(path,pairs=[store.CYLINDER_PAIR],sensors=sensors)
            assert value is not None
            names=[row['sensor'] for row in value['summary']['sensor_series']]
            assert names==(['P1','T1',*store.CYLINDER_PAIR] if sensors is None else [s for s in ['P1','T1',*store.CYLINDER_PAIR] if s in sensors])
            assert value['summary']['series'][-1]['left']==store.CYLINDER_PAIR[0]
    with sqlite3.connect(str(store.database_path(path))) as connection:
        assert connection.execute('SELECT count(*) FROM step_summaries').fetchone()[0]==1


def test_fresh_reader_uses_db_across_sensor_choices_and_ram_reset(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    reader=summary_reader(path)
    assert reader['_trend_summary']('2026-11-30','wafer',summary_sensors=['T1'])['summary']==difference_series(arch,summary_sensors=['T1'])
    assert store.database_path(path).exists()
    expected=difference_series(arch,summary_sensors=['P1'])
    with patch.object(np,'load',side_effect=AssertionError('fresh process must use persisted statistics')):
        assert summary_reader(path)['_trend_summary']('2026-11-30','wafer',summary_sensors=['P1'])['summary']==expected


def test_alias_and_boundary_zero_projection_matches_original(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    arch['meta']['trend_sensor_cols'][0]='p_008_PV'
    arrays['meta_json']=np.frombuffer(json.dumps(arch['meta']).encode(),dtype=np.uint8)
    np.savez_compressed(path,**arrays);assert store.persist_arrays(path,arrays)
    for selected in (['p_008_PV'],['p_008_PV'],['T1'],[],None):
        result=store.load(path,sensors=selected)['summary']
        assert result==difference_series(arch,summary_sensors=selected)
        assert result['zero_steps']==['zero_start','zero_end']
        assert '0' not in result['sensor_series'][0]['step_stats'] if result['sensor_series'] else True


def test_reinspection_replaces_same_size_summary_and_rejects_old_writer(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);assert store.persist_arrays(path,arrays)
    old=store.make_snapshot(arch);before=store.signature(path)
    path,updated,arrays=fixture_archive(tmp_path,offset=100)
    assert store.load(path) is None
    assert not store.save(path,old,expected_signature=before)
    assert store.persist_arrays(path,arrays)
    assert store.load(path)['summary']==difference_series(updated)


def test_missing_archive_and_policy_changes_never_use_stale_summaries(tmp_path,monkeypatch):
    path,arch,arrays=fixture_archive(tmp_path);assert store.persist_arrays(path,arrays)
    monkeypatch.setattr(store,'FORMAT_VERSION',999)
    assert store.load(path) is None
    monkeypatch.setattr(store,'FORMAT_VERSION',1)
    path.unlink();assert store.load(path) is None


def test_models_and_equipment_paths_are_isolated(tmp_path):
    for folder,offset in [('A/model_1',0),('B/model_1',100),('A/model_2',200)]:
        path,arch,arrays=fixture_archive(tmp_path/folder,offset=offset)
        assert store.persist_arrays(path,arrays)
        assert store.load(path)['summary']==difference_series(arch)
    assert len(list(tmp_path.rglob('.step_summaries.sqlite3')))==3


def test_source_dependency_invalidates_completed_legacy_summary(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);source=tmp_path/'raw.csv';source.write_text('first')
    snapshot=store.make_snapshot(arch)
    assert store.save(path,snapshot,source=source)
    assert store.load(path)
    before=store.signature(source);source.write_text('changed source')
    assert store.load(path) is None
    assert not store.save(path,snapshot,source=source,expected_source_signature=before)


def test_broken_database_falls_back_to_original_calculation(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    store.database_path(path).write_bytes(b'broken database')
    assert store.load(path) is None
    assert summary_reader(path)['_trend_summary']('2026-11-30','w')['summary']==difference_series(arch)


def test_arbitrary_difference_is_calculated_once_then_reused(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);assert store.persist_arrays(path,arrays)
    pair=[['P1','T1']];assert store.load(path,pair) is None
    reader=summary_reader(path)
    assert reader['_trend_summary']('2026-11-30','w',pairs=pair)['summary']==difference_series(arch,pairs=pair)
    with patch.object(np,'load',side_effect=AssertionError('custom pair reopened archive')):
        assert reader['_trend_summary']('2026-11-30','w',pairs=pair)['summary']==difference_series(arch,pairs=pair)


def test_concurrent_queries_and_writes_keep_valid_independent_results(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);assert store.persist_arrays(path,arrays)
    def work(i):
        if i%4==0:store.persist_arrays(path,arrays)
        result=store.load(path)
        assert result['summary']==difference_series(arch)
        result['summary']['process_steps'].clear()
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(work,range(24)))
    assert store.load(path)['summary']['process_steps']==[1,2,3,4]


def test_incomplete_measurement_block_is_not_frozen_as_complete(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    arch.pop('trend_actual');arch.pop('trend_step')
    assert not store.save(path,store.make_snapshot(arch))
    assert store.load(path) is None


@pytest.fixture(autouse=True)
def close_summary_handles():
    store.close_stores()
    yield
    store.close_stores()


def test_old_archive_is_completed_from_csv_once_and_reused_in_memory(tmp_path):
    import pandas as pd
    from src.data import step_timing
    from src.trend_sensors import trend_measurements, attach_trend_measurements
    path,arch,arrays=fixture_archive(tmp_path)
    source=tmp_path/'original.csv';source.write_text('original data')
    old_arrays={k:v for k,v in arrays.items() if k not in ('trend_actual','trend_step')}
    np.savez_compressed(path,**old_arrays)
    frame=pd.DataFrame({'Time':np.arange(len(arch['step'])), 'ProcessStep':arch['step'],
                        'P1':arch['trend_actual'][:,0], 'T1':arch['trend_actual'][:,1],
                        '9000002':np.zeros(len(arch['step']))})
    expected=difference_series(attach_trend_measurements(dict(meta=arch['meta'],step=arch['step']),trend_measurements(frame)),summary_sensors=['T1'])
    first=summary_reader(path);first['_trend_original_path']=lambda *args:source
    with patch('src.data._read_csv',return_value=frame) as csv:
        result=first['_trend_summary']('2026-11-30','w',summary_sensors=['T1'])
        assert csv.call_count==1 and result['summary']==expected
        assert result['meta']['step_timing']==step_timing(frame)
    store.close_stores()
    restarted=first
    with patch.object(np,'load',side_effect=AssertionError('old archive reopened')), patch('src.data._read_csv',side_effect=AssertionError('CSV reopened')):
        assert restarted['_trend_summary']('2026-11-30','w',summary_sensors=['T1'])==result
    source.write_text('replacement source')
    assert store.load(path) is None


def test_retention_closes_writer_handles_and_does_not_retain_raw_arrays(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    assert store.persist_arrays(path,arrays)
    assert len(store._WRITE_STORES)==1
    store.close_stores(tmp_path)
    assert not store._WRITE_STORES
    with sqlite3.connect(str(store.database_path(path))) as connection:
        raw=connection.execute('SELECT payload FROM step_summaries').fetchone()[0]
    import zlib
    snapshot=json.loads(zlib.decompress(raw))
    assert not any(name in snapshot for name in ('actual','expected','z','trend_actual','rca_io'))
    assert store.load(path)


def test_real_step_time_http_endpoint_uses_persisted_statistics(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from src.app import server
    path,arch,arrays=fixture_archive(tmp_path)
    assert store.persist_arrays(path,arrays)
    store.close_stores()
    monkeypatch.setattr(server,'ENGINE',SimpleNamespace(pinned=lambda:nullcontext()))
    monkeypatch.setattr(server,'_model_id',lambda:'m')
    if hasattr(server,'_view_model_id'):monkeypatch.setattr(server,'_view_model_id',lambda:'m')
    monkeypatch.setattr(server,'_archive_path',lambda *args:path)
    monkeypatch.setattr(server,'_current_history_wafer_ids',lambda:frozenset(['wafer']))
    monkeypatch.setattr(server,'_TREND_SUMMARY_CACHE',TrendSummaryCache())
    client=TestClient(server.app)
    with patch.object(np,'load',wraps=np.load) as raw_reads:
        response=client.post('/api/scatter/step-times',json=dict(model_id='m',wafers=[dict(date='2026-11-30',wid='wafer')],summary_sensors=['T1']))
    assert response.status_code==200,response.text
    assert raw_reads.call_count == 0
    row=response.json()['wafers'][0]
    assert list(row['sensor_metrics']['mean'])==['T1']
    expected=difference_series(arch,summary_sensors=['T1'])['sensor_series'][0]['step_stats']
    assert row['peaks']['T1']=={step:values['max'] for step,values in expected.items()}
    assert row['sensor_metrics']['mean']['T1']=={step:values['mean'] for step,values in expected.items()}
    assert row['step_timing']==arch['meta']['step_timing']
    assert row['summary_sensors']==['T1'] and 'sensor_series' not in row
    with patch.object(server,'_wafer_step_timing',side_effect=AssertionError('sensor addition reopened Time data')), patch.object(np,'load',wraps=np.load):
        extra=client.post('/api/scatter/step-times',json=dict(model_id='m',wafers=[dict(date='2026-11-30',wid='wafer')],summary_sensors=['T1'],summary_only=True))
    assert extra.status_code==200,extra.text
    added=extra.json()['wafers'][0]
    assert added['sensor_metrics']==row['sensor_metrics'] and added['peaks']==row['peaks']
    assert 'step_timing' not in added and 'cylinder_difference' not in added
