"""Keep completion traffic small; full explanations stay in archives/state."""
import copy
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from src.app import server as s
from src.app.equipment_dashboard import EquipmentRegistry
from src.app.inspection_control import InspectionControl


@pytest.mark.parametrize('summary_only',[True,False])
@pytest.mark.parametrize('aborted',[True,False])
def test_http_completion_omits_waveforms_but_preserves_stored_details(tmp_path,monkeypatch,summary_only,aborted):
    rows=[dict(wafer_id='W',equipment='A',chamber='dsv1',verdict='OK',ratio=.8,
        score_components=dict(tcn=dict(available=True,ratio=.8),
          cylinder=dict(available=True,ratio=.7,raw_ratio=.7,step_sensor_details=[dict(raw=[.1]*10000,golden=[.2]*10000)],channel_contributions=[dict(sensor='C',raw_ratio=.7)]),
          step_time=dict(available=True,ratio=.6,step_details=[dict(actual=10,median=8)],pv=dict(events=[dict(values=[1]*10000)]))))]
    previous=copy.deepcopy(rows)
    registry=EquipmentRegistry(tmp_path/'registry.json');registry.register(0,'A','',chamber_paths={})
    monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(s,'INSPECTION_CONTROL',InspectionControl())
    monkeypatch.setattr(s,'STATE',dict(results=rows))
    monkeypatch.setattr(s,'_weighted_view_results',lambda rows:rows)
    def inspect(*a,**kw):
        if aborted:raise s.InspectAborted()
        return dict(n=1,results=rows,summary={'total':1},diag={'failed':0})
    monkeypatch.setattr(s,'run_inspection',inspect)
    response=TestClient(s.app).post('/api/inspect',json=dict(equipment='A',folder=str(tmp_path),summary_only=summary_only))
    assert response.status_code==200,response.text
    body=response.json();assert body['n']==1
    assert bool(body.get('aborted'))==aborted
    assert len(response.content)<5000
    if summary_only:assert 'results' not in body
    else:
        assert body['results'][0]['score_components']['cylinder']['ratio']==.7
        assert body['results'][0]['score_components']['tcn']['ratio']==.8
        assert 'step_sensor_details' not in body['results'][0]['score_components']['cylinder']
        assert 'step_details' not in body['results'][0]['score_components']['step_time']
    assert rows==previous,'serializing completion must not delete archived/state detail'


def test_overview_requests_summary_but_manual_inspection_keeps_list():
    from pathlib import Path
    source=Path('src/app/static/index.html').read_text()
    overview=source[source.index('async function manualInspect()'):source.index('// ===== 개별 검사')]
    manual=source[source.index('async function mtInspect()'):source.index('function mtRender(')]
    assert 'summary_only:true' in overview
    assert 'summary_only:true' not in manual


def test_browser_auto_off_status_is_consistent_and_unknown_equipment_is_not_on():
    from pathlib import Path
    from playwright.sync_api import sync_playwright
    source=Path('src/app/static/index.html').read_text()
    script=source[source.index('function autoEnabledFor('):source.index('function refreshOverviewAuto(')]
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();page.set_content('<div id="lastScanLine"></div><button id="watchToggle"></button>')
        page.add_script_tag(content="var SETTINGS_AUTO_SAVING=new Set();function overviewAutoEquipment(){return 'A';}"+script)
        for status in [None,{'enabled':False,'equipment_enabled':{'A':True}}, {'enabled':True,'equipment_enabled':{'A':False}}, {'enabled':True,'equipment_enabled':{}}]:
            assert page.evaluate("ap=>autoEnabledFor(ap,'A')",status) is False
        page.evaluate("syncOverviewAuto({enabled:false,equipment_enabled:{A:true}},'A')")
        assert page.locator('#lastScanLine').inner_text()=='자동검사 꺼짐'
        assert 'on' not in (page.locator('#watchToggle').get_attribute('class') or '').split()
        page.evaluate("syncOverviewAuto({enabled:true,equipment_enabled:{A:true}},'A')")
        assert 'on' in (page.locator('#watchToggle').get_attribute('class') or '').split()
        browser.close()
