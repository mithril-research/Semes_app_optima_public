"""Six chamber requests share one bounded raw-history preparation."""
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import pytest
from test_runtime_cache import aggregate_setup
from test_overview_query_work import wafer


def setup_query(server, monkeypatch):
    calls=[];guard=Lock()
    rows=[wafer('w'+str(i),'2026-12-01T12:00:00','dsv'+str(i)) for i in range(1,7)]
    def history(*args):
        with guard:calls.append(args)
        time.sleep(.02)
        return rows
    monkeypatch.setattr(server,'_raw_history_for_current_model',history)
    monkeypatch.setattr(server,'_relive_rows',lambda selected:selected)
    monkeypatch.setattr(server,'_overview_model_rows',lambda selected,model:selected)
    args=dict(rng='custom',scale='day',start='2026-12-01',end='2026-12-01T23:59:59',score_model='integrated',chambers=','.join('dsv'+str(i) for i in range(1,7)))
    return calls,args


def test_six_concurrent_chambers_prepare_history_once(aggregate_setup,monkeypatch):
    server,_=aggregate_setup;calls,args=setup_query(server,monkeypatch);barrier=Barrier(6)
    def query(i):
        barrier.wait()
        return server.api_overview(**args,partition_chamber='dsv'+str(i))
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(query,range(1,7)))
    assert len(calls)==1
    for i,result in enumerate(results,1):
        assert result['summary']['total']==1
        assert [lane['chamber'] for lane in result['lanes']]==['dsv'+str(i)]
    cache=server._indexed_history()['overview_inputs']
    assert cache.size<=cache.max_bytes and len(cache)==1


def test_shared_input_invalidates_history_config_model_and_expiry(aggregate_setup,monkeypatch):
    server,_=aggregate_setup;calls,args=setup_query(server,monkeypatch)
    def query(ch):return server.api_overview(**args,partition_chamber=ch)
    query('dsv1');query('dsv2');assert len(calls)==1
    server._HIST_IDX['revision']+=1
    query('dsv3');assert len(calls)==2
    server._APP_CONFIG_READER.write(server.APP_CONFIG_FILE,{'changed':1})
    query('dsv4');assert len(calls)==3
    server.ENGINE.root.bundle_id='changed';server.ENGINE.root._history_identity=None
    query('dsv5');assert len(calls)==4
    cache=server._indexed_history()['overview_inputs'];cache.clock=lambda:time.monotonic()+3
    query('dsv6');assert len(calls)==5


def test_shared_input_does_not_reuse_other_equipment_or_period(aggregate_setup,monkeypatch):
    server,_=aggregate_setup;calls,args=setup_query(server,monkeypatch)
    server.api_overview(**args,equipment='A',partition_chamber='dsv1')
    server.api_overview(**args,equipment='B',partition_chamber='dsv2')
    server.api_overview(**dict(args,start='2026-11-01'),equipment='A',partition_chamber='dsv3')
    assert len(calls)==3
    assert calls[0]==({'A'},) and calls[1]==({'B'},)


def test_failed_history_preparation_is_not_cached(aggregate_setup,monkeypatch):
    server,_=aggregate_setup;calls,args=setup_query(server,monkeypatch)
    original=server._raw_history_for_current_model
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda *args:(_ for _ in ()).throw(RuntimeError('failed')))
    with pytest.raises(RuntimeError):server.api_overview(**args,partition_chamber='dsv1')
    monkeypatch.setattr(server,'_raw_history_for_current_model',original)
    assert server.api_overview(**args,partition_chamber='dsv1')['summary']['total']==1
    assert len(calls)==1


def test_cache_charges_borrowed_containers_and_respects_budget(aggregate_setup,monkeypatch):
    server,_=aggregate_setup
    row=wafer('w','2026-12-01T12:00:00')
    row['large_existing_score_payload']='x'*(4*1024*1024)
    calls=[]
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda *args:(calls.append(1) or [row]))
    args=('custom','day','all','2026-12-01','2026-12-02','','',1,'',__import__('datetime').datetime(2026,12,9))
    prepared=server._overview_shared_input(*args)
    assert prepared['rows'][0] is prepared['groups']['dsv1'][0] is row
    cache=server._indexed_history()['overview_inputs']
    assert cache.size<10000
    assert server._overview_shared_input(*args) is prepared and len(calls)==1
    cache.clear();cache.max_bytes=1
    server._overview_shared_input(*args);server._overview_shared_input(*args)
    assert len(cache)==0 and len(calls)==3
