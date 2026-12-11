"""Cache budgets release old objects without deleting archives or response values."""
import ast
import gc
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import weakref

import numpy as np
import pytest
from src.app.runtime_cache import ByteBoundedMap, estimated_bytes, trim_records


def test_response_lru_is_bounded_by_bytes_even_below_entry_limit():
    cache=ByteBoundedMap(max_bytes=24000,max_entries=16)
    class Payload(dict):pass
    previous=[]
    for month in range(30):
        data=Payload(month=month,values=list(range(240)))
        previous.append(weakref.ref(data));cache[('month',month)]=data
        assert cache.size<=24000 and len(cache)<=16
    del data;gc.collect()
    assert cache.evictions>0 and sum(ref() is not None for ref in previous)==len(cache)
    assert cache[('month',29)]['values']==list(range(240))
    cache.clear();gc.collect();assert cache.size==0 and all(ref() is None for ref in previous)


def test_oversize_response_is_not_retained_and_ttl_expires():
    now=[0];cache=ByteBoundedMap(max_bytes=3000,ttl=5,clock=lambda:now[0])
    payload={'points':list(range(2000))};cache['large']=payload
    assert len(cache)==0 and payload['points'][-1]==1999
    cache['small']={'points':[1,2,3]};now[0]=6
    assert cache.get('small') is None and cache.size==0


def test_recent_raw_records_obey_count_and_byte_limits():
    records={str(i):{'io':np.ones((256,),dtype=np.float64)} for i in range(8)}
    used=trim_records(records,max_entries=100,max_bytes=6000)
    assert used<=6000 and 0<len(records)<8 and '7' in records
    assert '0' not in records
    records['oversize']={'io':np.ones(10000)}
    used=trim_records(records,max_entries=1,max_bytes=6000)
    assert used<=6000 and len(records)==1 and 'oversize' not in records


def test_array_views_count_the_backing_storage_once():
    array=np.ones(4096,dtype=np.float64)
    assert estimated_bytes({'view':array[:1]})>=array.nbytes
    assert estimated_bytes([array,array])<2*estimated_bytes(array)


def test_trim_recs_uses_byte_budget_when_count_limit_disabled(monkeypatch):
    tree=ast.parse(Path('src/app/server.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_trim_recs')
    ns=dict(os=os,STATE={'recs':{'one':{'actual':np.ones(8192)}}},RECS_MAX=0)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<trim>','exec'),ns)
    monkeypatch.setenv('IO_RECS_MAX_BYTES','1024');ns['_trim_recs']()
    assert not ns['STATE']['recs']


@pytest.mark.skipif(not shutil.which('gjs'),reason='requires SpiderMonkey')
def test_frontend_cache_budgets_and_cancel_release_heavy_references():
    module=Path('src/app/static/full_analysis.js').read_text()
    js='var window={};\n'+module+r'''
var app=window.FullAnalysis,u=app.utils,state=app.state;
function ok(v,m){if(!v)throw Error(m);}
function point(id){return {date:'2026-11-30',wafer_id:id};}
function row(n){return {sensor_metrics:{mean:{T:{1:n}},min:{T:{1:n-1}},std:{T:{1:1}},count:{T:{1:10}}},peaks:{T:{1:n+1}}};}
var cache={},unit=u.memoryBytes(row(1));state.summaryBudgetBytes=unit*3;state.backgroundBudgetBytes=unit*2;state.source={_stepTimingRows:cache};
for(var i=0;i<40;i++){
 var p=point('month'+i),k=JSON.stringify([p.date,p.wafer_id]);u.setSummaryScope(cache,[p]);
 u.storeSummary(cache,k,row(i),false);
 ok(u.analysisMemory().summaryBytes<=state.summaryBudgetBytes,'old months fit resident budget');
 ok(cache[k].sensor_metrics.mean.T[1]===i,'current analysis value is unchanged');
}
ok(Object.keys(cache).length<=3&&u.analysisMemory().evictions>0,'old periods are evicted, not retained indefinitely');
var currentKey=JSON.stringify(['2026-11-30','month39']),before=cache[currentKey];
ok(!u.storeSummary(cache,'too-large',{text:'x'.repeat(unit*4)},true),'background cannot exceed its budget');
ok(cache[currentKey]===before,'background never discards the displayed measurement');
var calls=0,job={active:true,points:Array.from({length:10},()=>point('old')),source:{_stepTimingRows:cache},controller:{abort:()=>calls++}};state.backgroundQuery=job;
u.cancelBackgroundQuery();
ok(calls===1&&state.backgroundQuery===null&&job.points.length===0&&job.source===null&&job.controller===null,'cancel releases old points, source and controller ownership');
print('PASS bounded repeated-month cache and canceled owners');
'''
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'memory.js';path.write_text(js)
        done=subprocess.run(['gjs',str(path)],text=True,capture_output=True,timeout=20)
    assert done.returncode==0,done.stdout+done.stderr


def test_equipment_history_budget_belongs_to_router_not_model(monkeypatch):
    from types import SimpleNamespace
    from src.app.equipment_models import EquipmentEngineRouter
    root=SimpleNamespace(ready=True,threshold=1,thresholds={},chamber_engines={})
    router=EquipmentEngineRouter(root)
    fn=next(n for n in ast.parse(Path('src/app/server.py').read_text()).body
            if isinstance(n,ast.FunctionDef) and n.name=='_relive_rows')
    fn.decorator_list=[]
    ns=dict(List=list,Dict=dict,ENGINE=router,EquipmentEngineRouter=EquipmentEngineRouter,
            _score_mode=lambda:'raw',_display_rule=lambda:{'mode':'raw','bands':{}},
            _model_id=lambda:'fixture',_recipe_mult_sig=lambda:(),_disp_sig=lambda rule:(),
            _HIST_IDX={'revision':1})
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<history>','exec'),ns)
    monkeypatch.setenv('IO_HISTORY_CACHE_BYTES','3000')
    for number in range(30):
        with router.using_equipment(str(number)):
            rows=[];result=ns['_relive_rows'](rows)
            assert ns['_relive_rows'](rows) is result
    assert isinstance(router._history_caches,ByteBoundedMap)
    assert router._history_caches.size<=3000 and router._history_caches.evictions>0
    assert not hasattr(root,'_history_caches')
