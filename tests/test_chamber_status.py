import datetime as dt
import pytest
from src.app import server as s
from test_history_search import history_setup


@pytest.mark.parametrize('mode',['raw','per_tp'])
def test_status_matches_overview_and_limits_score_work(monkeypatch,mode):
    now=dt.datetime.now().replace(microsecond=0)
    class FixedDateTime(dt.datetime):
        @classmethod
        def now(cls,tz=None):return now
    monkeypatch.setattr(s.dt,"datetime",FixedDateTime)
    def row(wid,minutes,ch='dsv1',score=.5,equipment='A'):
        return dict(wafer_id=wid,ts=(now-dt.timedelta(minutes=minutes)).isoformat(),chamber=ch,
                    equipment=equipment,recipe='R',ratio_thr=score,verdict='NG' if score>=1 else 'OK',
                    band='warn' if score>=1 else 'ok')
    rows=[row('old',10000),row('ok',10),row('bad',5,score=2),row('bad',4,score=3),
          row('edge',60),row('future',-10),row('other',3,equipment='B'),row('missing',2,ch='dsv2')]
    rows[-1]['band']='na'
    monkeypatch.setattr(s,'_agg_cached',lambda *a:None)
    monkeypatch.setattr(s,'_agg_store',lambda name,params,n,data:data)
    monkeypatch.setattr(s,'_chamber_status_rows',lambda now,equipment:[r for r in rows if r['equipment']==equipment and (stamp:=s._parse_ts(r.get('ts'))) is not None and now-dt.timedelta(hours=1)<=stamp<=now])
    monkeypatch.setattr(s,'_history_for_current_model',lambda equipment_ids=None:rows)
    monkeypatch.setattr(s,'_raw_history_for_current_model',lambda equipment_ids=None:rows)
    monkeypatch.setattr(s,'_display_rule',lambda:dict(mode=mode,bands={}))
    restored=[];converted=[]
    monkeypatch.setattr(s,'_relive_rows',lambda rs:(restored.extend(rs) or rs))
    monkeypatch.setattr(s,'_overview_model_rows',lambda rs,model:(converted.extend(rs) or rs))
    result=s.api_chamber_status(equipment='A')
    restored_ids={r['wafer_id'] for r in restored}
    assert 'old' not in restored_ids
    assert {r['wafer_id'] for r in converted}=={'ok','bad','edge','missing'}
    assert all(r['equipment']=='A' for r in converted)
    overview=s.api_overview(rng='1h',scale='day',score_model='integrated',equipment='A')
    for key in ['hour','hour_chambers','hour_summaries']:
        assert result[key]==overview[key]
    assert result['hour']['bad']==1 and result['hour']['na']==1
    assert not {'lanes','bounds','recipes','summary'} & result.keys()


def test_empty_status_still_contains_six_chambers(monkeypatch):
    monkeypatch.setattr(s,'_agg_cached',lambda *a:None)
    monkeypatch.setattr(s,'_agg_store',lambda name,params,n,data:data)
    monkeypatch.setattr(s,'_chamber_status_rows',lambda now,equipment:[])
    monkeypatch.setattr(s,'_overview_model_rows',lambda rows,model:rows)
    monkeypatch.setattr(s,'_display_rule',lambda:{})
    result=s.api_chamber_status(equipment='A')
    assert result['hour']['total']==0
    assert len(result['hour_chambers'])==6
    assert all(c['total']==0 for c in result['hour_chambers'])


def test_status_endpoint_scopes_equipment_without_loading_models(history_setup,monkeypatch):
    engine,router,rows,client=history_setup
    now=dt.datetime.now().isoformat()
    rows[:]=[dict(rows[0],model=None,ts=now),dict(rows[0],model=None,ts=now,equipment='B',wafer_id='B*other')]
    scopes=[]
    monkeypatch.setattr(s,'_agg_cached',lambda *a:None)
    monkeypatch.setattr(s,'_agg_store',lambda name,params,n,data:data)
    def raw(now,equipment):
        scopes.append(router.equipment)
        return rows
    monkeypatch.setattr(s,'_chamber_status_rows',raw)
    monkeypatch.setattr(s,'_overview_model_rows',lambda selected,model:[dict(r,band='ok',verdict='OK',ratio_thr=.5) for r in selected])
    response=client.get('/api/chamber-status?equipment=A')
    assert response.status_code==200,response.text
    assert scopes==['A'] and response.json()['equipment']=='A'
    assert response.json()['hour']['total']==1
    assert not engine.ready
