"""Cylinder uses >1 raw; TCN/StepTime keep >=1, independent of displayed rounding."""
import copy
import json
import pytest
from src.app import integrated_scores as scoring,score_scaling as scaling
from test_overview_score_models import fixture_api,overview,row
from test_score_normalization import contract


def component(value,raw=None,**kwargs):
    return dict(available=True,ratio=value,scaling_applied=True,normalized_ratio=value,
                raw_ratio=value if raw is None else raw,**kwargs)

@pytest.mark.parametrize('mode',['val-search','normal-calibration'])
@pytest.mark.parametrize('raw,expected',[(.9996,'OK'),(1.,'OK'),(1.0004,'NG')])
def test_boundary_all_python_surfaces(mode,raw,expected):
    c=component(raw,calibration_mode=mode,threshold=1.,raw_score=raw)
    normal=component(.5);components={'tcn':normal,'step_time':normal,'cylinder':c};before=copy.deepcopy(components)
    combined=scoring.combine(normal,normal,c)
    assert combined['integrated']['ratio']==raw
    assert combined['integrated']['verdict']==expected and combined['cylinder']['verdict']==expected
    projected=scaling.normalized_integrated(components)
    assert projected['ratio']==raw and projected['verdict']==expected
    archived=scoring.archived({'score_components':dict(components,integrated=dict(ratio=raw,verdict='NG'))})
    assert archived['integrated']['ratio']==raw and archived['integrated']['verdict']==expected
    r=row(cylinder=c,tcn=normal,step_time=normal)
    for model in ('cylinder','integrated'):
        ns=fixture_api([r]);rows=ns['_overview_model_rows']([r],model)
        assert rows[0]['verdict']==expected and rows[0]['band']==('caution' if expected=='NG' else 'ok')
        data=overview(ns,model)
        assert data['summary']['bad']==data['hour']['bad']==data['lanes'][0]['cells'][0]['bad']==int(expected=='NG')
    assert components==before

@pytest.mark.parametrize('kind',['tcn','step_time'])
def test_other_model_at_one_remains_ng_even_when_cylinder_wins_tie(kind):
    components={'tcn':component(.5),'step_time':component(.5),'cylinder':component(1)}
    components[kind]=component(1)
    assert scoring.combine(**components)['integrated']['verdict']=='NG'
    assert scaling.normalized_integrated(components)['verdict']=='NG'

@pytest.mark.parametrize('raw,display,verdict',[(1.,2.,'OK'),(1.0004,.9,'NG'),(.9996,1.1,'OK')])
def test_cylinder_decision_uses_raw_not_normalized_value(raw,display,verdict):
    c=component(display,raw)
    combined=scoring.combine(scoring.unavailable('none'),scoring.unavailable('none'),c)
    assert combined['integrated']['ratio']==display and combined['integrated']['verdict']==verdict
    projected=scaling.normalized_integrated({'cylinder':c})
    assert projected['ratio']==display and projected['verdict']==verdict
    result=fixture_api([])['_overview_model_rows']([row(cylinder=c)],'cylinder')[0]
    assert result['score']==display and result['verdict']==verdict
    assert (result['band']=='ok')==(verdict=='OK')


def test_zero_threshold_infinite_remains_ng():
    c=dict(available=True,ratio=None,ratio_infinite=True,raw_ratio=None,raw_ratio_infinite=True,
           normalized_ratio=None,normalized_ratio_infinite=True,scaling_applied=True)
    assert scaling.model_verdict('cylinder',c)=='NG'
    assert scaling.normalized_integrated({'cylinder':c})['verdict']=='NG'
    result=scoring.combine(scoring.unavailable('none'),scoring.unavailable('none'),c)
    assert result['integrated']['verdict']=='NG' and result['integrated']['ratio_infinite']

@pytest.mark.parametrize('mode',['val-search','normal-calibration'])
@pytest.mark.parametrize('raw,expected',[(.9996,'OK'),(1.,'OK'),(1.0004,'NG')])
def test_archive_decoration_keeps_score_and_threshold(mode,raw,expected):
    c=dict(available=True,ratio=raw,raw_ratio=raw,raw_score=raw,threshold=1.,group='all',calibration_mode=mode,
           current_model_status='current',selection_mode='chamber',stored_result=True)
    current=dict(selection_mode='chamber',normalization={'cylinder':{'groups':{'all':contract('max_threshold_ratio')}}})
    source={'tcn':scoring.unavailable('none'),'step_time':scoring.unavailable('none'),'cylinder':c}
    original=copy.deepcopy(source)
    result=scaling.decorate(source,current,{})
    assert result['cylinder']['raw_ratio']==raw and result['cylinder']['threshold']==1
    assert result['cylinder']['verdict']==result['normalized_integrated']['verdict']==expected
    assert result['cylinder']['normalized_ratio']==scaling.scale(raw,contract('max_threshold_ratio'),'max_threshold_ratio')
    assert source==original
