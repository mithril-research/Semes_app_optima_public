"""Invalidation and bounded-memory contracts for OPTIMA's runtime caches."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pytest
from src.app.runtime_cache import JsonFileCache, HistoryIndex, JsonResponseCache


def test_file_read_once_and_detached_copies(tmp_path):
    path=tmp_path/'settings.json';path.write_text('{"slots":[1]}')
    cache=JsonFileCache();value=cache.read(path);value['slots'].append(2)
    for _ in range(100):assert cache.read(path)=={'slots':[1]}
    assert cache.reads==1 and cache.hits==100
    other=tmp_path/'replacement';other.write_text('{"slots":[2]}');other.replace(path)
    assert cache.read(path)=={'slots':[2]} and cache.reads==2
    path.unlink();assert cache.read(path)=={}
    path.write_text('{"slots":[3]}');assert cache.read(path)=={'slots':[3]}
    path.write_text('bad json')
    with pytest.raises(ValueError):cache.read(path)
    cache.write(path,{'slots':[4]});assert cache.read(path)=={'slots':[4]}
    assert not list(tmp_path.glob('*.tmp'))


def test_concurrent_reads_decode_only_once(tmp_path):
    path=tmp_path/'settings.json';path.write_text('{"model":"A"}')
    cache=JsonFileCache()
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(lambda _:cache.read(path),range(64)))==[{'model':'A'}]*64
    assert cache.reads==1


def test_history_index_revision_same_count_and_epoch():
    index=HistoryIndex();history=dict(rows={0:dict(wafer_id='a',equipment='A',ts='2'),1:dict(wafer_id='b',equipment='B',ts='1')},revision=1,epoch='initial')
    first=index.get(history)
    assert [r['wafer_id'] for r in first['rows']]==['b','a']
    assert first['owners']=={'a':'A','b':'B'} and len(first['equipment']['A'])==1
    for _ in range(100):assert index.get(history) is first
    assert index.builds==1
    history['rows'][0]=dict(wafer_id='a2',equipment='A',ts='2');history.update(revision=2,sorted=None)
    second=index.get(history);assert second is not first and 'a2' in second['owners'] and 'a' not in second['owners']
    assert first['owners']['a']=='A'  # old concurrent request keeps its snapshot
    history.update(epoch='restart',sorted=None);assert index.get(history) is not second


def test_response_lru_ttl_mutation_and_byte_limit():
    clock=[0.];cache=JsonResponseCache(max_bytes=100,max_entries=2,clock=lambda:clock[0])
    cache.put('a',{'x':[1]},10);result=cache.get('a');result['x'].append(2)
    assert cache.get('a')=={'x':[1]}
    cache.put('b',{},10);cache.get('a');cache.put('c',{},10)
    assert cache.get('b') is None and cache.get('a') is not None
    cache.put('large',{'x':'a'*200},10);assert cache.get('large') is None
    cache.put('nan',{'x':float('nan')},10);assert cache.get('nan') is None
    clock[0]=10;assert cache.get('a') is None
    assert cache.size<=100 and len(cache.entries)<=2
    cache.clear();assert cache.size==0


@pytest.fixture
def aggregate_setup(tmp_path,monkeypatch):
    from src.app import server as s
    from src.app.equipment_models import EquipmentEngineRouter, EquipmentModelStore
    from src.app.equipment_dashboard import EquipmentRegistry
    from types import SimpleNamespace
    root=s.Engine();root.model=SimpleNamespace();root.bundle_id='fixture';root.threshold=1.
    monkeypatch.setattr(s,'ENGINE',EquipmentEngineRouter(root))
    monkeypatch.setattr(s,'EQUIPMENT_MODELS',EquipmentModelStore(tmp_path/'models.json'))
    monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',EquipmentRegistry(tmp_path/'registry.json'))
    monkeypatch.setattr(s,'APP_CONFIG_FILE',tmp_path/'app.json')
    monkeypatch.setattr(s,'_APP_CONFIG_READER',JsonFileCache())
    monkeypatch.setattr(s,'_AGG_CACHE',JsonResponseCache())
    s._AGG_REQUESTS.set(None)
    monkeypatch.setattr(s,'_hist_index_ensure',lambda:None)
    monkeypatch.setattr(s,'_HIST_IDX',dict(rows={},revision=1,epoch='fixture',sorted=None))
    monkeypatch.setattr(s,'_HISTORY_INDEX',HistoryIndex())
    auxiliary={'version':1}
    monkeypatch.setattr(s.ISCORE,'status_versions',lambda *args:dict(auxiliary))
    return s,auxiliary


def test_aggregate_invalidation_same_count_config_model_auxiliary(aggregate_setup):
    s,aux=aggregate_setup;params=('custom','day','R','begin','end','dsv1')
    def save():
        assert s._agg_cached('dispersion',params,0) is None
        s._agg_store('dispersion',params,0,{'n':1});assert s._agg_cached('dispersion',params,0)=={'n':1}
    save()
    assert s._agg_cached('dispersion',params+('other',),0) is None
    s._HIST_IDX.update(revision=2,sorted=None);save()
    s._APP_CONFIG_READER.write(s.APP_CONFIG_FILE,{'score_mode':'raw','anything':2});save()
    aux['version']=2;save()
    s.ENGINE.root.bundle_id='different';s.ENGINE.root._history_identity=None;save()
    # A concurrent old request must not cache data under the new generation.
    stale=('custom','new');assert s._agg_cached('dispersion',stale,0) is None
    s._HIST_IDX.update(revision=3,sorted=None);s._agg_store('dispersion',stale,0,{'old':True})
    assert s._agg_cached('dispersion',stale,0) is None


def test_overview_hit_skips_history_filter_and_auxiliary_calibration(aggregate_setup,monkeypatch):
    s,aux=aggregate_setup;calls={'history':0,'scores':0}
    def history():calls['history']+=1;return []
    def scores(rows,model):calls['scores']+=1;return rows
    monkeypatch.setattr(s,'_raw_history_for_current_model',history)
    monkeypatch.setattr(s,'_overview_model_rows',scores)
    params=dict(rng='custom',scale='day',start='2026-11-01',end='2026-11-02',score_model='integrated')
    first=s.api_overview(**params);second=s.api_overview(**params)
    assert first==second and calls=={'history':1,'scores':1}
    s._HIST_IDX.update(revision=2,sorted=None);s.api_overview(**params)
    assert calls=={'history':2,'scores':2}


def test_relative_aggregate_expires_for_clock_based_windows(aggregate_setup):
    s,_=aggregate_setup;clock=[0.];s._AGG_CACHE.clock=lambda:clock[0]
    params=('1h','day');s._agg_cached('overview',params,0);s._agg_store('overview',params,0,{'n':1})
    clock[0]=1.9;assert s._agg_cached('overview',params,0)=={'n':1}
    clock[0]=2.1;assert s._agg_cached('overview',params,0) is None
