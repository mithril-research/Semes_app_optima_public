"""Manual synthetic benchmark: python THIS.py REPO OUTPUT_JSON SHARED_FIXTURES. No inference."""
import sys,os,json,time,statistics,hashlib,tempfile,datetime as dt
from pathlib import Path
from unittest.mock import patch
ROOT=Path(sys.argv[1]);OUT=Path(sys.argv[2]);FIX=Path(sys.argv[3]);FIX.mkdir(parents=True,exist_ok=True)
state=tempfile.TemporaryDirectory(prefix='optima-perf-state-');os.environ['IO_STATE_DIR']=state.name;os.environ['IO_AUTOWATCH']='0';os.environ['IO_MODEL_AUTO_APPLY']='0';sys.path.insert(0,str(ROOT))
import numpy as np
from src.app import integrated_scores as a,score_scaling as ss,server as s
from src.app.runtime_cache import HistoryIndex
contract=dict(version=1,method='linear_threshold_anchored',source='train_normal',input_score='threshold_ratio',lower_anchor=.4,threshold_anchor=1.,output_threshold=1.,denominator=.6,clip_below_zero=True,clip_above=False)
for kind,folder,meta in [('step_time','스텝시간','step_time_meta.json'),('cylinder','실린더','golden_meta.json')]:
 root=FIX/'보조모델'/folder;root.mkdir(parents=True,exist_ok=True)
 if not (root/meta).exists():
  info={'stats_path':'stats.npz','model_path':'model.joblib','combined_score_scaling':dict(contract,input_score='max_threshold_ratio')}
  (root/meta).write_text(json.dumps({'group_by':'all','models':{'all':info}}))
  (root/'onnx_manifest.json').write_text(json.dumps({'models':{'all':{'onnx_path':'model.onnx'}}}))
  (root/'model.onnx').write_bytes(bytes(range(256))*32768)
  (root/'model.joblib').write_bytes(b'fixture-not-for-inference')
  np.savez(root/'stats.npz',values=np.arange(4000,dtype=np.float32))
  (root/'score_scaling.json').write_text(json.dumps({'groups':{'R'+str(i):{'combined_score_scaling':contract} for i in range(200)},'notes':'x'*262144}))
step=FIX/'보조모델/스텝시간';cyl=FIX/'보조모델/실린더';config={'_auxiliary_mode':'integrated','_tcn_roots':{'DSV'+str(i):str(step) for i in range(1,7)},'_tcn_threshold_modes':{'DSV'+str(i):'global' for i in range(1,7)},'_tcn_model_identity':'fixture'}
timing_samples=[]
def measure(fn,n=9):
 times=[]
 for _ in range(n):
  start=time.perf_counter();fn();times.append((time.perf_counter()-start)*1000)
 timing_samples.append([round(t,4) for t in times])
 return round(statistics.median(times),4)
def counted(fn):
 counts={'path_open':0,'path_stat':0,'rglob':0,'scaling_read':0};oldopen=Path.open;oldstat=Path.stat;oldglob=Path.rglob;oldread=ss.read
 def op(path,*args,**kw):counts['path_open']+=1;return oldopen(path,*args,**kw)
 def st(path,*args,**kw):counts['path_stat']+=1;return oldstat(path,*args,**kw)
 def gl(path,*args,**kw):counts['rglob']+=1;return oldglob(path,*args,**kw)
 def rd(*args,**kw):counts['scaling_read']+=1;return oldread(*args,**kw)
 with patch.object(Path,'open',op),patch.object(Path,'stat',st),patch.object(Path,'rglob',gl),patch.object(ss,'read',rd):fn()
 return counts
result={'fixture_only':True,'inference_included':False,'os_disk_cache_controlled':False,'rows':4000}
a._CACHE.clear();result['cold_artifact_ms']=measure(lambda:(a._CACHE.clear(),a.artifact_digests(step)),3)
result['cold_artifact_operations']=counted(lambda:(a._CACHE.clear(),a.artifact_digests(step)))
result['artifact_hashes']=a.artifact_digests(step)
a.versions(FIX,config)
result['versions_warm_ms']=measure(lambda:a.versions(FIX,config))
result['versions_operations']=counted(lambda:a.versions(FIX,config))
versions=a.versions(FIX,config)
for row in versions.values():row.pop('locations',None)
result['versions_checksum']=hashlib.sha256(json.dumps(versions,sort_keys=True).encode()).hexdigest()
result['scaling_context_ms']=measure(lambda:ss.context(step,'step_time'))
values=[i/1000 for i in range(4000)]
result['scale_4000_ms']=measure(lambda:[ss.scale(value,contract,'threshold_ratio') for value in values])
result['scale_checksum']=hashlib.sha256(json.dumps([ss.scale(value,contract,'threshold_ratio') for value in values]).encode()).hexdigest()
rows=[dict(wafer_id='W'+str(i),equipment='EQ_A',chamber='dsv'+str(i%6+1),recipe='R'+str(i%10),ts=(dt.datetime(2026,11,10)+dt.timedelta(minutes=i)).isoformat()) for i in range(4000)]
history=dict(rows={i:r for i,r in enumerate(rows)},revision=1,epoch='fixture',sorted=None);index=HistoryIndex()
s._raw_history_for_current_model=lambda:rows;s._view_model_id=lambda:'fixture';s._model_id=lambda:'fixture';s._indexed_history=lambda:index.get(history)
s.APP_CONFIG_FILE=Path(state.name)/'app.json'
s._hist_index_ensure=lambda:None
fn=lambda:s.api_overview_options(equipment='EQ_A',rng='custom',start='2026-11-01T00:00:00',end='2026-11-26T23:59:59')
clear_options=lambda:getattr(s,'_OVERVIEW_OPTIONS_CACHE',None) and s._OVERVIEW_OPTIONS_CACHE.clear()
result['options_cold_4000_ms']=measure(lambda:(clear_options(),fn()))
result['options_4000_ms']=measure(fn)
result['options_result']=fn()
result['timing_samples_ms']=dict(zip(['cold_artifact','versions_warm','scaling_context','scale_4000','options_cold_4000','options_warm_4000'],timing_samples))
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False))
state.cleanup()
