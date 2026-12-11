"""Per-chamber responses preserve the full selection's shared time buckets."""
import datetime as dt
import pytest
from src.app import server as s
from test_overview_prepared_index import prepared_setup
from test_chamber_status_store import write, scoped


@pytest.mark.parametrize('rng',['custom','all','recent30'])
def test_parts_match_bulk_counts_and_keep_shared_bounds(prepared_setup,monkeypatch,rng):
    root=prepared_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    for i in range(35):
        stamp=now-dt.timedelta(hours=i*2)
        path=scoped(root,stamp)/f'a{i}.npz';meta=write(path,stamp)
    path=scoped(root,now)/'b.npz';meta=write(path,now);meta['chamber']='dsv2'
    import numpy as np,json
    np.savez_compressed(path,meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
    query=dict(equipment='A',rng=rng,scale='day',score_model='integrated',chambers='dsv1,dsv2',
               start=(now-dt.timedelta(days=5)).isoformat(),end=now.isoformat())
    full=s.api_overview(**query)
    converted=[]
    def convert(rows,mode):
        converted.extend(r['chamber'] for r in rows)
        return [dict(r,band='ok',ratio_thr=.5,score=.5,threshold=1.,verdict='OK') for r in rows]
    monkeypatch.setattr(s,'_overview_model_rows',convert)
    parts=[s.api_overview(**query,partition_chamber=ch) for ch in ['dsv1','dsv2']]
    assert all(p['bounds']==full['bounds'] and p['buckets']==full['buckets'] for p in parts)
    assert all(len(p['lanes'])==len(p['hour_chambers'])==1 for p in parts)
    assert set(parts[0]['chamber_summaries'])=={'dsv1'} and set(parts[1]['chamber_summaries'])=={'dsv2'}
    for field in ['total','good','bad','na','caution','warn','crit']:
        assert sum(p['summary'][field] for p in parts)==full['summary'][field]
        assert sum(p['hour'][field] for p in parts)==full['hour'][field]
    assert converted.count('dsv2')==1 and converted.count('dsv1')==(30 if rng=='recent30' else 35)


def test_invalid_partition_rejected_before_history(monkeypatch):
    monkeypatch.setattr(s,'_history_for_current_model',lambda:pytest.fail('must reject first'))
    with pytest.raises(s.HTTPException) as error:s.api_overview(partition_chamber='other')
    assert error.value.status_code==400


def test_selected_step_scores_only_evaluate_the_requested_chamber(prepared_setup,monkeypatch):
    import json,numpy as np
    root=prepared_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    points=[]
    for chamber,name in [('dsv1','a'),('dsv2','b')]:
        path=scoped(root,now)/(name+'.npz');meta=write(path,now);meta['chamber']=chamber
        np.savez_compressed(path,meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
        points.append(dict(wafer_id=name,chamber=chamber,recipe='R',ts=now.isoformat(),date=now.date().isoformat()))
    calls=[];scored=[]
    def scatter(**kwargs):
        calls.append(kwargs)
        return {'points':[p for p in points if p['chamber']==kwargs['chambers']]}
    def score(req):
        scored.extend(w.wid for w in req.wafers)
        return {'wafers':[dict(wid=w.wid,ratio=.5) for w in req.wafers]}
    monkeypatch.setattr(s,'api_scatter',scatter);monkeypatch.setattr(s,'api_scatter_step_scores',score)
    req=s.OverviewSelectionReq(model_id='fixture',steps=[1],sensors=['S'],equipment='A',rng='custom',
                               start=now.date().isoformat(),end=now.date().isoformat()+'T23:59:59',
                               chambers='dsv1,dsv2',partition_chamber='DSV1')
    result=s.api_overview_selection(req)
    assert calls[0]['chambers']=='dsv1' and scored==['a']
    assert len(result['lanes'])==1 and result['lanes'][0]['chamber']=='dsv1'
    assert sum(c['total'] for c in result['lanes'][0]['cells'])==1


def test_box_units_reuse_scored_cohort_and_scope_equipment(prepared_setup,monkeypatch):
    root=prepared_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    for owner in ['A','B']:
        for i in range(5):write(scoped(root,now,owner)/(owner+str(i)+'.npz'),now,owner)
    calls=[]
    def convert(rows,mode):
        calls.append((mode,[r['wafer_id'] for r in rows]))
        assert all(s.row_equipment(row)=='A' for row in rows)
        return [dict(r,band='ok',ratio_thr=.5,score=.5,threshold=1.,verdict='OK') for r in rows]
    monkeypatch.setattr(s,'_overview_model_rows',convert)
    query=dict(equipment='A',rng='custom',score_model='integrated',chambers='dsv1',partition_chamber='dsv1',
               start=now.date().isoformat(),end=now.date().isoformat()+'T23:59:59')
    results=[s.api_overview(**query,scale=scale) for scale in ['day','week','month']]
    assert len(calls)==1
    assert all(result['summary']['total']==5 for result in results)
    s.api_overview(**{**query,'score_model':'tcn'},scale='month')
    assert len(calls)==2
    assert s.api_overview(**{**query,'equipment':'a'},scale='day')['summary']['total']==5
