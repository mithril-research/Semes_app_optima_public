import json
from types import SimpleNamespace
import numpy as np
import pytest
from src.app.app_sensor_scores import model_sensor_sigma, sensor_scores

@pytest.mark.parametrize('val,recipe,per,expected',[
 ({'threshold_sigma':2.1,'threshold':4},'R',False,2.1),
 ({'threshold':{'threshold_sigma':2.2}},'R',False,2.2),
 ({'threshold_sigma':3.5,'threshold_sigma_requested':99},'R',False,3.5),
 ({'threshold_sigma_requested':99},'R',False,3.5),
 ({'threshold_sigma':2,'threshold_sigma_by_recipe':{'R':4}},'R',True,4),
 ({'threshold_sigma':2,'threshold_sigma_by_recipe':{'R':4}},'R',False,2),
 ({'threshold_sigma':2,'threshold_sigma_by_recipe':{'R':'bad'}},'R',True,2),
 ({'threshold_sigma':float('nan')},'R',False,3.5),
 ({'threshold_sigma':True},'R',False,3.5),
 ({'threshold_sigma':-1},'R',False,3.5),
 ({'threshold_sigma':0},'R',False,0),
])
def test_saved_actual_sigma(tmp_path,val,recipe,per,expected):
 path=tmp_path/'best_search.json';path.write_text(json.dumps({'best':{'val':val}}))
 assert model_sensor_sigma(tmp_path,recipe,per_recipe=per)==expected
 # Actual loaded artifact wins over an unrelated file in the same folder.
 (tmp_path/'search_best.json').write_text(json.dumps({'best':{'val':{'threshold_sigma':99}}}))
 assert model_sensor_sigma(tmp_path,recipe,config=path,per_recipe=per)==expected

def reference():
 return np.array([[[1,2],[3,4]],[[3,4],[5,6]]],float),np.array([1,2]),['T1','P1'],dict(score_topk=0,score_resid_agg='sum',score_time_avg=False,score_final_avg=False)

def test_reference_sum_then_std_and_selected_axes():
 ref=reference()
 result=sensor_scores('.',[[6,4],[4,2]],[2,1],['P1','T1'],sigma=2,reference=ref,selected_steps=[1,2],selected_sensors=['T1'])
 row=result['sensors'][0]
 assert row['train_mean']==6 and row['train_std']==2 and row['threshold_raw']==10
 assert row['selected_score']==6 and row['ratio']==.6
 sub=sensor_scores('.',[[6,4],[4,2]],[2,1],['P1','T1'],sigma=2,reference=ref,selected_steps=[1],selected_sensors=['T1'])
 assert sub['sensors'][0]['threshold_raw']==4 and sub['sensors'][0]['ratio']==.5

def test_zero_threshold_is_unavailable():
 ref=list(reference());ref[0][:]=0
 row=sensor_scores('.',[[1,1]],[1],['T1','P1'],reference=ref)['sensors'][0]
 assert row['ratio'] is None and row['score'] is None and row['verdict']=='NA'

def test_archived_sigma_mismatch_recomputes_without_changing_verdict(tmp_path,monkeypatch):
 from src.app import server as s
 import src.app.app_sensor_scores as scoring
 (tmp_path/'search_best.json').write_text(json.dumps({'best':{'val':{'threshold_sigma':2}}}))
 arch=dict(meta=dict(recipe='R',sensor_cols=['T1','P1'],app_sensor_scores={'method':'train_ok_step_sensor_sigma','sigma':3.5,'sensors':[{'ratio':999}]},n_tp=2,tcn_score_settings={'score_norm':'none','score_agg_enabled':False},score_components={'tcn':{'score':10,'threshold':8}}),app_score_level=np.array([[2.,1.],[3.,4.]]),step=np.array([1,2]))
 monkeypatch.setattr(s,'ENGINE',SimpleNamespace(art=tmp_path,artifact=None,threshold_mode='global',model=SimpleNamespace(sensor_cols=['T1','P1'])))
 monkeypatch.setattr(s,'_load_archive',lambda *a:arch)
 monkeypatch.setattr(scoring,'load_reference',lambda *a:reference())
 result=s._archive_app_sensor_scores('date','wid',wafer_basis=True)
 assert result['sigma']==2 and result['sensors'][0]['ratio']==.5
 assert result['inspection_ratio']==1.25 and result['total_ratio']==1.25
 assert result['contribution_sensors'][0]['ratio']==5/8
