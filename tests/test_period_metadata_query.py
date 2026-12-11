"""Metadata requests cover only the inclusive union of analysis/ref periods."""
import json
from tests.test_all_sensor_disk_cache import page


def test_metadata_request_excludes_gaps_and_reload_expands_period_scope(page):
    page.evaluate('''async()=>{
      window.metadataURLs=[];const base=window.fetch;
      window.fetch=async(url,opts)=>{if(url.startsWith('/api/scatter?'))metadataURLs.push(url);return base(url,opts);};
      await FullAnalysis.init({entry:true});
      const s=FullAnalysis.state,own=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1');
      window.firstPeriod=[Date.parse(own[0].ts),Date.parse(own[1].ts)];
      window.secondPeriod=[Date.parse(own[8].ts),Date.parse(own[9].ts)];
      window.referencePeriod=[Date.parse(own[4].ts),Date.parse(own[5].ts)];
      s.calendarRanges=[firstPeriod.slice(),secondPeriod.slice()];s.calendarDirty=true;
      FullAnalysis.saveRef({from:new Date(referencePeriod[0]).toISOString(),to:new Date(referencePeriod[1]).toISOString(),groups:[{equipment:'EQ_A',chambers:['dsv1']}],recipes:[]},s.model);
      document.querySelector('.fa-query').click();
    }''')
    page.wait_for_function('FullAnalysis.state.loaded&&!FullAnalysis.state.pendingQuery')
    periods=page.evaluate("JSON.parse(new URL(metadataURLs.at(-1),'http://fixture.test').searchParams.get('periods'))")
    assert periods==page.evaluate('[firstPeriod,referencePeriod,secondPeriod]')
    assert page.evaluate('FullAnalysis.state.history.length')==12
    assert page.evaluate('FullAnalysis.state.display.current.length')==8
    before=page.evaluate('metadataURLs.length')
    page.evaluate('''()=>{const s=FullAnalysis.state;s.calendarRanges=[[firstPeriod[0],secondPeriod[1]]];s.calendarDirty=true;document.querySelector('.fa-query').click();}''')
    page.wait_for_function('FullAnalysis.state.loaded&&!FullAnalysis.state.pendingQuery')
    assert page.evaluate('metadataURLs.length')==before+1
    assert page.evaluate('FullAnalysis.state.history.length')==20
    assert page.evaluate('FullAnalysis.state.display.current.length')==20
    assert page.evaluate("new URL(metadataURLs.at(-1),'http://fixture.test').searchParams.has('timezone')")


def test_period_api_filters_before_serialization_and_rejects_invalid_input(monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server as s
    rows=[dict(wafer_id=f'EQ_A_{i}',equipment='EQ_A',chamber='dsv1',recipe='R',ts=f'2026-12-01T09:00:0{i}',score=.5,threshold=1) for i in range(6)]
    seen=[]
    def selected(periods, equipment_ids=None):
        if equipment_ids is not None:
            assert equipment_ids == frozenset(["EQ_A"])
        result=[r for r in rows if periods.matches(r,s._parse_ts)];seen.extend(result);return result
    def forbidden():raise AssertionError('must not restore all-period history')
    monkeypatch.setattr(s,'_history_for_current_model',forbidden)
    monkeypatch.setattr(s,'_history_for_periods',selected)
    monkeypatch.setattr(s,'_view_model_id',lambda:'fixture')
    monkeypatch.setattr(s,'_SCATTER_CACHE',{'map':{}})
    monkeypatch.setattr(s,'_auxiliary_config',lambda:{})
    monkeypatch.setattr(s,'_equipment_aux_versions',lambda rows:{})
    monkeypatch.setattr(s.ISCORE,'status_versions',lambda *args:{})
    monkeypatch.setattr(s,'_recipe_mult_sig',lambda:())
    monkeypatch.setattr(s,'_score_mode',lambda:'raw')
    monkeypatch.setattr(s,'_recipe_display',lambda value:value)
    monkeypatch.setattr(s,'_display_rule',lambda:{'bands':{'warn':2,'crit':3}})
    monkeypatch.setattr(s,'_first_wafer_ids',lambda rows:set())
    epoch=1796083200000
    with TestClient(s.app) as client:
        response=client.get('/api/scatter',params={'periods':json.dumps([[epoch,epoch+1000],[epoch+4000,epoch+5000]]),'timezone':'Asia/Seoul'})
        assert response.status_code==200,response.text
        assert [p['wafer_id'] for p in response.json()['points']]==['EQ_A_0','EQ_A_1','EQ_A_4','EQ_A_5']
        assert len(seen)==4
        assert client.get('/api/scatter',params={'periods':'invalid'}).status_code==400
        assert len(seen)==4
        selected_response=client.get('/api/scatter',params={'periods':json.dumps([[epoch,epoch+1000]]),'timezone':'Asia/Seoul','equipments':'["EQ_A"]'})
        assert selected_response.status_code==200,selected_response.text
        assert len(selected_response.json()['points'])==2
        assert len(seen)==6
        assert client.get('/api/scatter',params={'equipments':'{}'}).status_code==400
        assert client.get('/api/scatter',params={'equipments':'[1]'}).status_code==400
        assert len(seen)==6
