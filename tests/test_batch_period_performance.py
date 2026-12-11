"""Batched DB reads and server-side period pruning preserve statistics and scope."""
import ast
import datetime as dt
import json
import shutil
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from src.app import persisted_trends as store
from src.app.history_periods import HistoryPeriods
from test_persisted_trends import fixture_archive


def archives(folder, count=64):
    first, arch, _=fixture_archive(folder, '0.npz')
    snapshot=store.make_snapshot(arch)
    paths=[first]
    for i in range(1,count):
        path=folder/f'{i}.npz';shutil.copy2(first,path);paths.append(path)
    for path in paths:assert store.save(path,snapshot)
    return paths


def test_64_wafers_use_one_connection_schema_check_and_select(tmp_path):
    paths=archives(tmp_path)
    expected=[store.load(path,sensors=['T1']) for path in paths]
    connect=sqlite3.connect;calls=[];queries=[]
    def opened(*args,**kwargs):
        calls.append(args[0]);conn=connect(*args,**kwargs);conn.set_trace_callback(queries.append);return conn
    with patch.object(store.sqlite3,'connect',opened):
        with store.read_batch(paths) as reader:
            actual=[store.load(path,sensors=['T1']) for path in paths]
            assert reader.bytes==0
    assert actual==expected
    assert len(calls)==1
    assert sum(q.startswith('PRAGMA table_info') for q in queries)==1
    assert sum(q.startswith('SELECT ') for q in queries)==1
    assert not reader.connections and store._READ_BATCH.get() is None


def test_multiple_db_files_remain_isolated_and_changed_files_are_rejected(tmp_path):
    a=archives(tmp_path/'a',4);b=archives(tmp_path/'b',4)
    with store.read_batch(a+b) as reader:
        assert len(reader.connections)==2
        a[0].write_bytes(b'changed archive')
        assert store.load(a[0]) is None
        assert all(store.load(p) is not None for p in a[1:]+b)
    assert store.load(a[0]) is None


def test_compressed_prefetch_respects_budget_and_falls_back_to_same_reader(tmp_path):
    paths=archives(tmp_path,8);reader=store._ReadBatch();reader.limit=1024
    reader.prefetch(paths)
    assert reader.bytes<=reader.limit
    token=store._READ_BATCH.set(reader)
    try:
        assert all(store.load(p,sensors=['T1']) is not None for p in paths)
    finally:
        store._READ_BATCH.reset(token);reader.close()
    assert not reader.records and not reader.connections


def timestamp(value):return dt.datetime.fromisoformat(value)


def test_period_union_inclusive_boundaries_timezone_and_microseconds():
    base=int(dt.datetime(2026,12,1,tzinfo=dt.timezone.utc).timestamp()*1000)
    ranges=HistoryPeriods(json.dumps([[base,base+1000],[base+3000,base+4000]]),'Asia/Seoul')
    for value in ['2026-12-01T09:00:00','2026-12-01T09:00:01','2026-12-01T09:00:04.000999',
                  '2026-12-01T00:00:03Z','2026-12-01T09:00:04+09:00']:
        assert ranges.matches({'ts':value},timestamp)
    for value in ['2026-12-01T09:00:02','2026-12-01T09:00:04.001','2026-11-30T23:59:59Z','invalid']:
        def tolerant(v):
            try:return timestamp(v)
            except ValueError:return None
        assert not ranges.matches({'ts':value},tolerant)


@pytest.mark.parametrize('value',['[]','{}','[[3,2]]','[[true,4]]','[[0,"1"]]','[[0,NaN]]'])
def test_invalid_periods_rejected(value):
    with pytest.raises(ValueError):HistoryPeriods(value)


def test_only_4000_matching_rows_reach_score_restoration():
    base=dt.datetime(2026,12,1)
    rows=[{'wafer_id':str(i),'model':'current' if i%2==0 else 'other','ts':(base+dt.timedelta(seconds=i)).isoformat()} for i in range(16000)]
    start=int(base.replace(tzinfo=dt.timezone.utc).timestamp()*1000)
    periods=HistoryPeriods(json.dumps([[start+8000*1000,start+15999*1000]]),'UTC')
    scored=[]
    ns=dict(_HIST_LOCK=threading.RLock(),_model_id=lambda:'current',ENGINE=object(),EquipmentEngineRouter=type('Unused',(),{}),_indexed_history=lambda:{'rows':rows},
            _raw_history_matching_rows=lambda values,snapshot:[r for r in values if r['model']=='current'],
            _relive_rows=lambda values:scored.extend(values) or values,_parse_ts=timestamp)
    node=next(n for n in ast.parse(Path('src/app/server.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_history_for_periods')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<period-history>','exec'),ns)
    result=ns['_history_for_periods'](periods)
    assert len(result)==len(scored)==4000
    assert all(8000<=int(r['wafer_id'])<16000 and r['model']=='current' for r in result)


def test_period_cohort_cache_reuses_same_window_but_not_same_count_other_window():
    rows=[{'wafer_id':str(i),'ts':f'2026-12-01T00:00:0{i}'} for i in range(6)]
    snapshot={'rows':rows};calls=[]
    ns=dict(ENGINE=object(),EquipmentEngineRouter=type('Unused',(),{}),_HIST_LOCK=threading.RLock(),
            _model_id=lambda:'current',_indexed_history=lambda:snapshot,
            _raw_history_matching_rows=lambda values,snapshot:values,
            _relive_rows=lambda values:calls.append(values) or values,_parse_ts=timestamp)
    node=next(n for n in ast.parse(Path('src/app/server.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_history_for_periods')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<period-history>','exec'),ns)
    base=1796083200000
    first=HistoryPeriods(json.dumps([[base,base+1000]]),'UTC')
    second=HistoryPeriods(json.dumps([[base+4000,base+5000]]),'UTC')
    assert [r['wafer_id'] for r in ns['_history_for_periods'](first)]==['0','1']
    ns['_history_for_periods'](first)
    assert calls[0] is calls[1]
    assert [r['wafer_id'] for r in ns['_history_for_periods'](second)]==['4','5']
    assert calls[2] is not calls[1]
    assert snapshot['periods'].size<=8*1024*1024


def test_corrupt_db_payload_does_not_abort_other_batch_rows(tmp_path):
    paths=archives(tmp_path,2)
    with sqlite3.connect(store.database_path(paths[0])) as connection:
        connection.execute('UPDATE step_summaries SET payload=42 WHERE archive=?',(paths[0].name,))
    with store.read_batch(paths):
        assert store.load(paths[0]) is None
        assert store.load(paths[1]) is not None
