import sys,json,time,statistics,tempfile,datetime as dt,random
from pathlib import Path
from types import SimpleNamespace
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
from src.app import server as s

def measure(fn,n=9):
    elapsed=[]
    for _ in range(n):
        start=time.perf_counter();fn();elapsed.append((time.perf_counter()-start)*1000)
    return round(statistics.median(elapsed),4)
now=dt.datetime(2026,11,26,12);points=[dict(wafer_id='W'+str(i),ts=(now-dt.timedelta(minutes=i)).isoformat(),date='2026-11-26',equipment='EQUIP_A',model='fixture',recipe='R',chamber='dsv1',score=.5,threshold=1.,verdict='OK') for i in range(4000)]
random.Random(17).shuffle(points)
# Exclude model inference and physical archives: measure the selected server paths.
s._model_id=lambda:'fixture'
if hasattr(s,'_view_model_id'):s._view_model_id=lambda:'fixture'
s._hist_index_ensure=lambda:None;s._HIST_IDX=dict(rows={i:p for i,p in enumerate(points)},sorted=None,revision=1,epoch='fixture')
s._relive_rows=lambda rows:rows
if hasattr(s,'EQUIPMENT_MODELS'):s.EQUIPMENT_MODELS=SimpleNamespace(load=lambda:{})
ids=(lambda:s._current_history_wafer_ids()) if hasattr(s,'_current_history_wafer_ids') else (lambda:frozenset(str(r.get('wafer_id')) for r in s._history_for_current_model()))
assert len(ids())==4000
result={'root':str(root),'fixture_wafers':4000,'inference_included':False,'timestamp_parse_4000_ms':measure(lambda:[s._parse_ts(p['ts']) for p in points]),'recent30_ms':measure(lambda:s._recent_n_window(points,30,now)),'membership_4000_ms':measure(ids),'membership_count':len(ids()),'recent30_start':s._recent_n_window(points,30,now)[0].isoformat()}
from src.app.sensor_differences import TrendSummaryCache
with tempfile.TemporaryDirectory() as folder:
    path=Path(folder)/'archive';path.write_bytes(b'a');cache=TrendSummaryCache();payload={'rows':[{'date':'2026-11-26','wid':str(i),'stats':{'mean':.5,'max':1.,'min':0.}} for i in range(4000)]}
    cache.get(path,'m',lambda:payload);assert cache.get(path,'m',lambda:None)==payload
    result['summary_cache_bytes']=cache.size
print(json.dumps(result));Path(sys.argv[2]).write_text(json.dumps(result,indent=2))
