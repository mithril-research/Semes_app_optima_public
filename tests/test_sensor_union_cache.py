"""Incremental sensor reuse, lossless packed RAM, and bounded eviction."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path
import numpy as np
from src.app.sensor_differences import TrendSummaryCache, difference_series, _PackedSensorSummary
from tests.test_persisted_trends import fixture_archive, summary_reader
from tests.test_all_sensor_disk_cache import page, prepare_all


def test_sensor_choices_reuse_one_full_database_snapshot(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);reader=summary_reader(path)
    original=difference_series
    with patch('src.app.sensor_differences.difference_series',wraps=original) as compute:
        first=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
        assert compute.call_count==1
        for selected in (['P1','T1'],None,['T1']):
            result=reader['_trend_summary']('2026-12-01','w',summary_sensors=selected)
            assert result['summary']==original(arch,summary_sensors=selected)
        assert compute.call_count==1
    with patch.object(np,'load',side_effect=AssertionError('DB-backed sensor reopened NPZ')):
        assert reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])==first


def test_new_difference_snapshot_is_saved_and_reused(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);reader=summary_reader(path)
    reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    expected=difference_series(arch,pairs=[['P1','T1']],summary_sensors=['T1'])
    result=reader['_trend_summary']('2026-12-01','w',pairs=[['P1','T1']],summary_sensors=['T1'])
    assert result['summary']==expected
    with patch.object(np,'load',side_effect=AssertionError('saved difference reopened archive')):
        assert summary_reader(path)['_trend_summary']('2026-12-01','w',pairs=[['P1','T1']],summary_sensors=['T1'])['summary']==expected


def test_archive_generation_invalidates_union(tmp_path):
    path, arch, arrays=fixture_archive(tmp_path);reader=summary_reader(path)
    before=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    changed=dict(arrays,trend_actual=arrays['trend_actual']+100)
    np.savez_compressed(path,**changed)
    after=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    assert before!=after
    assert after['summary']==difference_series(dict(arch,trend_actual=changed['trend_actual']),summary_sensors=['T1'])


def test_compact_storage_is_lossless_and_smaller_than_json():
    sensors=[dict(sensor='sensor_'+str(i),step_stats={str(step):dict(mean=i+step*.123456789012345,
        min=-step-.123456789012345,max=step+.987654321098765,std=.123456789012345,count=500)
        for step in range(80)}) for i in range(12)]
    result=dict(meta={},summary=dict(sensor_series=sensors,series=[],missing=None))
    packed=_PackedSensorSummary();packed.merge(result,None)
    assert packed.select([],None)==result
    assert len(packed)<len(json.dumps(result,separators=(',',':')).encode())
    special=dict(meta={},summary=dict(sensor_series=[dict(sensor='x',step_stats={'zero_start':dict(mean=None,min=-0.,max=1.2345678901234567,count=2**53+7)})],series=[]))
    packed=_PackedSensorSummary();packed.merge(special,None)
    assert packed.select([],None)==special
    assert np.signbit(packed.select([],None)['summary']['sensor_series'][0]['step_stats']['zero_start']['min'])


def test_union_budget_and_concurrent_requests_are_consistent(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);reader=summary_reader(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda names:reader['_trend_summary']('2026-12-01','w',summary_sensors=names),[['T1'],['T1','P1']]))
    assert results[0]['summary']==difference_series(arch,summary_sensors=['T1'])
    assert results[1]['summary']==difference_series(arch,summary_sensors=['T1','P1'])
    cache=reader['_TREND_SUMMARY_CACHE']
    assert cache.size==sum(len(value) for value in cache.entries.values())<=cache.max_bytes
    cache=TrendSummaryCache(max_bytes=1)
    reader['_TREND_SUMMARY_CACHE']=cache
    assert reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])['summary']==results[0]['summary']
    assert cache.size==0 and not cache.entries


def test_browser_compact_rows_preserve_values_and_reduce_estimate(page):
    result=page.evaluate('''()=>{
      var u=FullAnalysis.utils,row=JSON.parse(JSON.stringify(rows[waferHistory[0].wafer_id]));
      ['mean','min','std','count'].forEach(function(field){Object.keys(row.sensor_metrics[field]).forEach(function(name){for(var i=6;i<=80;i++)row.sensor_metrics[field][name][i]=field==='count'?700:i*.123456789012345;});});
      Object.keys(row.peaks).forEach(function(name){for(var i=6;i<=80;i++)row.peaks[name][i]=i*.987654321098765;});
      row.sensor_metrics.mean.T_950.zero_start=null;
      var packed=u.compactSummaryRow(row);return {same:JSON.stringify(packed)===JSON.stringify(row),before:u.memoryBytes(row),after:u.memoryBytes(packed)};
    }''')
    assert result['same']
    assert result['after']<result['before'],result


def test_favorites_are_prefetched_after_selected_before_other_sensors(page):
    page.evaluate('''async()=>{
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      s.favoriteOverrides={P_950:true,S_950:false,d_001_PV:false,d_004_PV:false};
      s.backgroundBudgetBytes=64*1024*1024;
      FullAnalysis.setSelection({analysis:{points:waferHistory.filter(p=>p.tool==='EQ_A')}},'fixture');await FullAnalysis.init();
    }''')
    page.wait_for_function('FullAnalysis.state.backgroundQuery&&!FullAnalysis.state.backgroundQuery.active')
    bodies=page.evaluate('requests.map(r=>r.summary_sensors||null)')
    favorite=next(i for i,names in enumerate(bodies) if names and 'P_950' in names and 'T_950' not in names)
    broad=next(i for i,names in enumerate(bodies) if names is None)
    assert favorite<broad
    assert all(names==['T_950'] for names in bodies[:favorite])
    assert page.evaluate("FullAnalysis.state.history.every(p=>p.tool==='EQ_A')")


def test_alias_and_canonical_choices_share_cache_and_exact_values(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    arch['meta']['trend_sensor_cols'][0]='p_vesself'
    arrays['meta_json']=np.frombuffer(json.dumps(arch['meta']).encode(),dtype=np.uint8)
    np.savez_compressed(path,**arrays)
    reader=summary_reader(path)
    for selected in (['p_vesself'],['p_008_PV'],[],None):
        actual=reader['_trend_summary']('2026-12-01','w',summary_sensors=selected)
        assert actual['summary']==difference_series(arch,summary_sensors=selected)


def test_default_differences_can_be_omitted_from_response_and_reused_from_db(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path);reader=summary_reader(path)
    actual=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'],include_default_pairs=False)
    assert actual['summary']['series']==[]
    expected=difference_series(arch,summary_sensors=['T1'])
    assert actual['summary']['sensor_series']==expected['sensor_series']
    with patch.object(np,'load',side_effect=AssertionError('default pairs must reuse persisted snapshot')):
        assert reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])['summary']==expected


def test_restored_and_changed_csv_invalidates_legacy_sensor_union(tmp_path):
    import pandas as pd
    path,arch,arrays=fixture_archive(tmp_path)
    np.savez_compressed(path,**{k:v for k,v in arrays.items() if k not in ('trend_actual','trend_step')})
    source=tmp_path/'source.csv'
    reader=summary_reader(path)
    reader['_trend_original_path']=lambda *args:source if source.exists() else None
    first=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    assert not first['summary']['sensor_series']
    frame=pd.DataFrame({'Time':np.arange(len(arch['step'])),'ProcessStep':arch['step'],
                        'P1':arch['trend_actual'][:,0],'T1':arch['trend_actual'][:,1],
                        '9000002':np.zeros(len(arch['step']))})
    source.write_text('restored')
    with patch('src.data._read_csv',return_value=frame):
        restored=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    assert restored['summary']['sensor_series']
    source.write_text('changed source contents')
    changed=frame.copy();changed['T1']+=1000
    with patch('src.data._read_csv',return_value=changed):
        updated=reader['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])
    before=restored['summary']['sensor_series'][0]['step_stats']
    after=updated['summary']['sensor_series'][0]['step_stats']
    assert all(after[step]['mean']==stat['mean']+1000 for step,stat in before.items())
