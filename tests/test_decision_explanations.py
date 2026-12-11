import copy
import numpy as np
import pytest
from src.app.app_sensor_scores import wafer_sensor_contributions, selected_wafer_score, AppScoreUnavailable
from src.app.integrated_scores import cylinder_channel_contributions
from src.app import score_scaling as scaling


def archive(norm='none'):
    level=np.array([[0.,0.],[2.,1.],[3.,4.],[0.,0.]])
    denominator=2 if norm in ('time','final') else 1
    return dict(meta=dict(sensor_cols=['T1','P1'],n_tp=2,tcn_score_settings=dict(score_norm=norm,score_agg_enabled=False),
                          score_components={'tcn':dict(score=10/denominator,threshold=8,ratio=10/denominator/8)}),
                step=np.array([0,1,2,0]),app_score_level=level)


@pytest.mark.parametrize('norm',['none','time','final'])
def test_tcn_all_and_partial_use_recorded_threshold(norm):
    arch=archive(norm)
    original=copy.deepcopy(arch)
    result=wafer_sensor_contributions(arch,{'sensors':[dict(sensor='T1',ratio=9.)]})
    assert sum(row['ratio'] for row in result['sensors'])==result['inspection_ratio']
    full=wafer_sensor_contributions(arch,selected_steps=[1,2],selected_sensors=['T1','P1'])
    assert full['total_score']==arch['meta']['score_components']['tcn']['score']
    assert full['total_threshold']==8 and full['full_selection']
    part=wafer_sensor_contributions(arch,selected_steps=[2],selected_sensors=['P1'])
    assert part['total_score']==(4 if norm=='none' else 2)
    assert part['total_ratio']==part['total_score']/8 and part['score_basis']=='selected_contribution'
    assert result['sensors'][0]['diagnostic_ratio']==9
    assert arch['meta']==original['meta'] and np.array_equal(arch['app_score_level'],original['app_score_level'])


@pytest.mark.parametrize('problem',['override','nonadditive','legacy','mismatch','weighting'])
def test_unverifiable_partial_selection_is_not_a_new_sigma_verdict(problem):
    arch=archive()
    if problem=='override':arch['meta']['score_overridden']=True
    if problem=='nonadditive':arch['meta']['tcn_score_settings'].update(score_agg_enabled=True,resid_agg='max')
    if problem=='legacy':arch.pop('app_score_level')
    if problem=='mismatch':arch['meta']['score_components']['tcn']['score']=20
    if problem=='weighting':arch['meta']['score_sensor_weight_profile']={'version':1}
    diagnostic={'available':True,'sensors':[dict(sensor='T1',ratio=10)],'total_threshold':.1,'total_ratio':100}
    part=selected_wafer_score(arch,diagnostic,[1],['T1'])
    assert not part['available'] and part['total_ratio'] is None and part['contribution_note']
    full=selected_wafer_score(arch,diagnostic,[1,2],['T1','P1'])
    assert full['available'] and full['total_threshold']==8
    assert full['total_ratio']==arch['meta']['score_components']['tcn']['score']/8
    assert not full['contribution_available']


def test_cylinder_sensor_max_uses_global_component_not_cell_thresholds():
    matrices={'shape':np.array([[2.,5.],[8.,3.]]),'offset':np.array([[6.,3.],[2.,1.]])}
    channels=cylinder_channel_contributions(matrices,{'shape':10.,'offset':4.},['c1','c2'],['1','2'],'all')
    assert channels[0]['raw_ratio']==1.5 and channels[0]['step']==1 and channels[0]['component']=='offset'
    assert max(c['raw_ratio'] for c in channels)==max(matrices['shape'].max()/10,matrices['offset'].max()/4)
    assert matrices['shape'][1,0]==8


def test_cylinder_channel_scaling_matches_whole_max():
    from src.app.integrated_scores import unavailable
    channels=[dict(sensor='c1',raw_ratio=.7),dict(sensor='c2',raw_ratio=1.6)]
    components=dict(tcn=unavailable('no'),step_time=unavailable('no'),cylinder=dict(available=True,current_model_status='current',selection_mode='chamber',group='all',raw_ratio=1.6,channel_contributions=channels))
    from tests.test_integrated_scores import scaling_info
    contract=scaling_info()['combined_score_scaling']
    current=dict(selection_mode='chamber',normalization={'cylinder':{'groups':{'all':contract},'digest':'fixture'}})
    decorated=scaling.decorate(components,current,{})['cylinder']
    assert decorated['scaling_applied'],decorated
    assert max(c['normalized_ratio'] for c in decorated['channel_contributions'])==decorated['normalized_ratio']


def test_http_selection_scatter_and_cards_share_inspection_threshold(monkeypatch):
    from src.app import server as s
    from fastapi.testclient import TestClient
    arch=archive()
    monkeypatch.setattr(s,'_view_model_id',lambda:'decision-fixture')
    monkeypatch.setattr(s,'_current_history_wafer_ids',lambda:{'W'})
    monkeypatch.setattr(s,'_load_archive',lambda date,wid:arch)
    monkeypatch.setattr(s,'api_overview',lambda *a,**kw:dict(bounds=['2026-12-01T00:00:00','2026-12-02T00:00:00'],bands={'crit':3,'warn':2},lanes=[dict(chamber='dsv1')]))
    monkeypatch.setattr(s,'api_scatter',lambda **kw:dict(points=[dict(wafer_id='W',chamber='dsv1',ts='2026-12-01T12:00:00')]))
    client=TestClient(s.app)
    for steps,sensors,expected in [([1,2],['T1','P1'],1.25),([2],['P1'],.5)]:
        selection=dict(model_id='decision-fixture',steps=steps,sensors=sensors)
        response=client.post('/api/scatter/steps',json=dict(selection,wafers=[dict(wid='W',date='2026-12-01')]))
        assert response.status_code==200,response.text
        row=response.json()['wafers'][0]
        assert row['ratio']==expected and row['threshold']==8
        response=client.post('/api/overview/selection',json=selection)
        assert response.status_code==200,response.text
        card=response.json()['lanes'][0]['cells'][0]
        assert card['total']==1 and card['bad']==int(expected>=1)
    arch['meta']['score_overridden']=True
    partial=client.post('/api/scatter/steps',json=dict(selection,wafers=[dict(wid='W',date='2026-12-01')])).json()['wafers'][0]
    assert partial['ratio'] is None and partial['missing']
    full=client.post('/api/scatter/steps',json=dict(selection,steps=[1,2],sensors=['T1','P1'],wafers=[dict(wid='W',date='2026-12-01')])).json()['wafers'][0]
    assert full['ratio']==1.25 and full['full_selection']


def test_missing_inspection_never_promotes_sigma_to_wafer_verdict():
    arch=archive();arch['meta'].pop('score_components')
    result=selected_wafer_score(arch,dict(available=True,sensors=[dict(sensor='T1',ratio=9)],total_ratio=9))
    assert result['total_ratio'] is None
    assert not result['contribution_available'] and result['contribution_note']


def test_absent_model_steps_contribute_zero_without_rejecting_full_selection():
    arch=archive()
    full=selected_wafer_score(arch,steps=[1,2,3],sensors=['T1','P1'])
    assert full['contribution_available'] and full['full_selection'] and full['total_ratio']==1.25
    partial=selected_wafer_score(arch,steps=[2,3],sensors=['P1'])
    assert partial['contribution_available'] and partial['total_ratio']==.5
