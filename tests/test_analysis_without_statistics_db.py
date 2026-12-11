"""Server summaries use SQLite first; browser statistics stay in RAM."""
import json
import os
import threading
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock
import numpy as np

from src.app.sensor_differences import TrendSummaryCache, difference_series
from tests.test_trend_request_performance import functions
from tests.test_all_sensor_disk_cache import page


def test_archive_writer_prepares_db_and_lookup_avoids_original_arrays(tmp_path, monkeypatch):
    from src.app import persisted_trends as store
    path=tmp_path/'w.npz'
    meta={'sensor_cols':['P1'],'trend_sensor_cols':['P1','T1'],'trend_zero_version':1}
    arrays=dict(meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8),
                actual=np.ones((12,1)),step=np.repeat([1,2],6),
                trend_actual=np.arange(24,dtype=float).reshape(12,2),trend_step=np.repeat([1,2],6))
    ns=dict(np=np,json=json,Path=Path,os=os,_HIST_LOCK=threading.RLock(),_HIST_IDX={},
            _archive_path=lambda *args:path,_model_id=lambda:'m',_ARCHIVE_Q=None,
            _TREND_SUMMARY_CACHE=TrendSummaryCache(),_trend_original_path=lambda *args:None)
    exec(functions('_atomic_savez','_trend_summary'),ns)
    ns['_atomic_savez'](path,arrays)
    expected=difference_series(dict(meta=meta,**{k:v for k,v in arrays.items() if k!='meta_json'}))
    assert store.database_path(path).exists()
    def forbidden(*args,**kwargs):raise AssertionError('valid DB lookup must not reopen or recalculate originals')
    monkeypatch.setattr(np,'load',forbidden)
    monkeypatch.setattr('src.app.sensor_differences.difference_series',forbidden)
    assert ns['_trend_summary']('2026-12-01','w')['summary']==expected
    store.close_stores()


def test_foreground_prefetch_and_new_sensor_never_open_indexeddb(page):
    page.evaluate('''async()=>{
      window.statisticsDBOpens=0;
      IDBFactory.prototype.open=function(){statisticsDBOpens++;throw Error('statistics database forbidden');};
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      s.backgroundBudgetBytes=64*1024*1024;
      FullAnalysis.setSelection({analysis:{points:waferHistory.filter(p=>p.tool==='EQ_A')}},'fixture');
      await FullAnalysis.init();
    }''')
    page.wait_for_function('FullAnalysis.state.backgroundQuery&&!FullAnalysis.state.backgroundQuery.active')
    assert page.evaluate('FullAnalysis.state.backgroundQuery.phase')=='complete'
    assert page.evaluate('statisticsDBOpens')==0
    before=page.evaluate('requests.length')
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate('requests.length')==before
    assert page.evaluate('statisticsDBOpens')==0
    assert page.evaluate("FullAnalysis.state.history.every(p=>p.tool==='EQ_A')")
