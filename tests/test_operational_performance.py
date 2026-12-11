"""Operational optimizations preserve values, freshness, order and isolation."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import datetime as dt
import pytest
from src.app import server as s
from src.app.runtime_cache import cached_text_parser, HistoryIndex


def test_timestamp_cache_preserves_parser_inputs_and_bounds():
    calls=[]
    def parse(value):calls.append(value);return value
    cached=cached_text_parser(parse,maxsize=2)
    assert cached(None)=='None' and cached([])=='[]' and cached(None)=='None'
    assert calls==['None','[]']
    cached('new');cached([]);assert cached.cache_info().currsize==2
    assert len(calls)==4


def test_actual_timestamp_cache_preserves_invalid_and_timezone_values():
    values=[None,[],{},'bad','2026-11-26T12:30:00','2026-11-26T12:30:00+09:00']
    for value in values:
        expected=None
        try:expected=dt.datetime.fromisoformat(str(value))
        except (TypeError,ValueError):pass
        assert s._parse_ts(value)==expected
    s._parse_ts.cache_clear()
    for _ in range(20):s._parse_ts('2026-11-26T12:30:00')
    assert s._parse_ts.cache_info().misses==1 and s._parse_ts.cache_info().hits==19


@pytest.mark.parametrize('n',[0,1,30,500])
def test_recent_window_matches_full_sort_and_parses_each_row_once(n,monkeypatch):
    now=dt.datetime(2026,11,26);rows=[]
    for i in range(150):
        rows.append(dict(wafer_id=str(i%100),ts=(now-dt.timedelta(minutes=i)).isoformat()))
    rows.append(dict(wafer_id='invalid',ts='bad'))
    original=s._parse_ts;calls=Counter()
    def parse(value):calls[value]+=1;return original(value)
    monkeypatch.setattr(s,'_parse_ts',parse)
    latest={}
    for row in rows:
        previous=latest.get(row['wafer_id'])
        if previous is None or row['ts']>=previous['ts']:latest[row['wafer_id']]=row
    times=sorted([v for v in (original(row['ts']) for row in latest.values()) if v],reverse=True)
    expected=times[min(len(times),max(1,n))-1]
    assert s._recent_n_window(rows,n,now)==(expected,now)
    assert sum(calls.values())==len(latest) and max(calls.values())==1


def test_original_aggregate_skips_auxiliary_package_traversal(monkeypatch,tmp_path):
    monkeypatch.setattr(s,'_indexed_history',lambda:dict(generation=('rows',1),equipment={}))
    monkeypatch.setattr(s,'_agg_sig',lambda:('model','rule'))
    monkeypatch.setattr(s,'APP_CONFIG_FILE',tmp_path/'config.json')
    def forbidden(*args):raise AssertionError('raw cards must not scan auxiliary packages')
    monkeypatch.setattr(s.ISCORE,'status_versions',forbidden)
    for name,params in [('overview',('custom','day','original','A')),('dispersion',('all','month','original','A'))]:
        assert s._aggregate_cache_key(name,params)==s._aggregate_cache_key(name,params)


def test_nonlog_entries_do_not_trigger_metadata_probes(monkeypatch):
    probed=[]
    class Entry:
        def __init__(self,name):self.name=name;self.suffix=Path(name).suffix
        def is_file(self):probed.append(self.name);return not self.name.startswith('directory')
    entries=[Entry('other.txt'),Entry('image.png'),Entry('a.log'),Entry('b.LOG'),Entry('directory.log')]
    monkeypatch.setattr(Path,'rglob',lambda *args:iter(entries))
    monkeypatch.setattr(s,'_exists_bounded',lambda *args:True)
    monkeypatch.setattr(s,'_LOG_COUNT_CACHE',{})
    assert s._count_logs_cached('/synthetic')==2
    assert probed==['a.log','b.LOG','directory.log']
    assert s._count_logs_cached('/synthetic')==2 and len(probed)==3


def test_duplicate_trend_request_reads_once_and_returns_detached_rows(monkeypatch):
    monkeypatch.setattr(s,'_view_model_id' if hasattr(s,'_view_model_id') else '_model_id',lambda:'fixture')
    monkeypatch.setattr(s,'_current_history_wafer_ids',lambda:frozenset(['wafer']))
    calls=[]
    def summary(date,wid,**kwargs):calls.append((date,wid));return dict(summary={'series':[{'left':'a','right':'b','x':[1]}]},meta={})
    monkeypatch.setattr(s,'_trend_summary',summary)
    item=SimpleNamespace(date='2026-11-26',wid='wafer')
    req=SimpleNamespace(model_id='fixture',wafers=[item,item],pairs=[],summary_sensors=None)
    result=s._scatter_trend_rows(req,include_timing=False)['wafers']
    assert len(calls)==1 and len(result)==2 and result[0]==result[1]
    result[0]['series'][0]['x'].append(2);assert result[1]['series'][0]['x']==[1]


def test_membership_cache_reuses_set_and_invalidates_same_count(monkeypatch):
    history=dict(rows={0:dict(wafer_id='old',equipment='A')},revision=1,sorted=None);index=HistoryIndex();calls=[]
    monkeypatch.setattr(s,'_indexed_history',lambda:index.get(history))
    monkeypatch.setattr(s,'_view_model_id' if hasattr(s,'_view_model_id') else '_model_id',lambda:'fixture')
    def raw():calls.append(1);return list(history['rows'].values())
    monkeypatch.setattr(s,'_raw_history_for_current_model',raw)
    first=s._current_history_wafer_ids()
    for _ in range(100):assert s._current_history_wafer_ids() is first
    assert len(calls)==1 and first==frozenset(['old'])
    history.update(rows={0:dict(wafer_id='new',equipment='A')},revision=2,sorted=None)
    assert s._current_history_wafer_ids()==frozenset(['new']) and len(calls)==2


@pytest.mark.parametrize('endpoint',['api_overview','api_dispersion'])
def test_overview_cache_skips_repeat_work_and_refreshes_revision(monkeypatch,tmp_path,endpoint):
    from src.app.runtime_cache import JsonResponseCache
    snapshot=dict(generation=('fixture',1),equipment={})
    monkeypatch.setattr(s,'_indexed_history',lambda:snapshot)
    monkeypatch.setattr(s,'_agg_sig',lambda:('model','rule'))
    monkeypatch.setattr(s,'APP_CONFIG_FILE',tmp_path/'app.json')
    monkeypatch.setattr(s,'_AGG_CACHE',JsonResponseCache())
    monkeypatch.setattr(s.ISCORE,'status_versions',lambda *args:{})
    monkeypatch.setattr(s,'_auxiliary_config',lambda:{})
    if hasattr(s,'EQUIPMENT_MODELS'):
        monkeypatch.setattr(s,'EQUIPMENT_MODELS',SimpleNamespace(path=tmp_path/'models.json',load=lambda:{}))
        monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',SimpleNamespace(path=tmp_path/'registry.json',load=lambda:{'slots':[]}))
    calls=[]
    def history():calls.append(1);return []
    monkeypatch.setattr(s,'_history_for_current_model',history)
    monkeypatch.setattr(s,'_raw_history_for_current_model',history)
    monkeypatch.setattr(s,'_overview_model_rows',lambda rows,model:rows)
    params=dict(rng='custom',scale='day',start='2026-11-01',end='2026-11-02',score_model='integrated')
    query=getattr(s,endpoint)
    if endpoint=="api_chamber_status":params=dict(equipment="A")
    first=query(**params);second=query(**params)
    assert first==second and len(calls)==1
    snapshot['generation']=('fixture',2);query(**params)
    assert len(calls)==2


@pytest.mark.parametrize('path',['/api/scatter','/api/overview','/api/dispersion','/api/history/range',
    '/api/scatter/sensors','/api/scatter/sensors-max','/api/scatter/steps','/api/full-analysis/revision',
    '/api/sensors','/api/overview/options','/api/calendar/day/2026-11-26','/api/overview/sessions/EQUIPMENT_A'])
def test_large_json_compression_is_lossless_and_negotiated(path):
    from fastapi.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.middleware import Middleware
    from src.app.trend_transport import TrendResponseCompression
    payload={'points':[{'x':i,'value':.5,'chamber':'CHAMBER_A'} for i in range(1000)]}
    app=Starlette(routes=[Route('/{path:path}',lambda request:JSONResponse(payload))],middleware=[Middleware(TrendResponseCompression)])
    client=TestClient(app)
    plain=client.get(path,headers={'Accept-Encoding':'identity'})
    compressed=client.get(path,headers={'Accept-Encoding':'gzip'})
    assert plain.json()==compressed.json()==payload
    assert 'content-encoding' not in plain.headers and compressed.headers['content-encoding']=='gzip'
    assert int(compressed.headers['content-length'])<len(plain.content)*.25
    untouched=client.get('/api/progress',headers={'Accept-Encoding':'gzip'})
    assert 'content-encoding' not in untouched.headers


def test_calendar_latest_date_matches_full_date_sort(monkeypatch):
    rows=[dict(wafer_id=str(i),date=day,ts=day+'T12:00:00',score=.3,threshold=1.,band='ok') for i,day in enumerate(['2026-10-03','2026-12-01','2026-10-03','2026-09-30'])]
    function='_calendar_history_rows' if hasattr(s,'_calendar_history_rows') else '_history_for_current_model'
    monkeypatch.setattr(s,function,lambda:rows)
    result=s._calendar_month('2026-10')
    assert result['latest_date']==sorted({row['date'] for row in rows})[-1]
    assert result['days'][0]['count']==2 and result['days'][0]['date']=='2026-10-03'
    rows.clear();assert s._calendar_month('2026-10')['latest_date'] is None
