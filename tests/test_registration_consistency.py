"""Explicit registration is authoritative even when historical data is unavailable."""
from pathlib import Path
from unittest.mock import Mock
from fastapi.testclient import TestClient
from src.app import server
from src.app.equipment_dashboard import EquipmentRegistry
from tests.test_settings_equipment_picker import page, STATIC
from tests.test_registration_auxiliary_ui import fill_new, submit


def test_lightweight_list_never_discovers_history_or_probes_data(tmp_path,monkeypatch):
    registry=EquipmentRegistry(tmp_path/'registry.json');registry.register(3,'EXPLICIT','사용자 등록',data_path='/offline/mount')
    before=registry.path.read_bytes();monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    def forbidden(*a,**kw):raise AssertionError('registration must not scan history or mounts')
    monkeypatch.setattr(server,'_indexed_history',forbidden);monkeypatch.setattr(server,'_exists_bounded',forbidden);monkeypatch.setattr(Path,'iterdir',forbidden)
    result=TestClient(server.app).get('/api/equipment-dashboard')
    assert result.status_code==200 and result.headers['cache-control']=='no-store'
    assert result.json()['slots'][3]['id']=='EXPLICIT'
    assert result.json()['equipment_choices']==[]
    assert registry.path.read_bytes()==before


def test_empty_registry_never_registers_past_equipment(tmp_path,monkeypatch):
    registry=EquipmentRegistry(tmp_path/'registry.json');monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    history=Mock(side_effect=AssertionError('history not needed'));monkeypatch.setattr(server,'_indexed_history',history)
    for _ in range(2):assert TestClient(server.app).get('/api/equipment-dashboard').json()['slots']==[None]*9
    assert not registry.path.exists() and not history.called


def test_duplicate_response_identifies_existing_slot_without_changing_registration(tmp_path,monkeypatch):
    registry=EquipmentRegistry(tmp_path/'registry.json');registry.register(5,'A','기존 설비')
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry);cancel=Mock();monkeypatch.setattr(server,'_cancel_for_path_change',cancel)
    before=registry.path.read_bytes();response=TestClient(server.app).put('/api/equipment-dashboard/slots/0',json={'id':'a','name':'새 이름'})
    assert response.status_code==409
    detail=response.json()['detail'];assert detail['code']=='equipment_exists' and detail['slot']==5
    assert detail['registry']['slots'][5]['id']=='A' and '슬롯 6' in detail['message']
    assert registry.path.read_bytes()==before and not cancel.called


def test_conflicting_registration_refreshes_hidden_existing_card(page):
    # Another browser registered C after this browser loaded its empty slot 3.
    fill_new(page)
    assert page.locator('.ed-dialog [name=equipment]').get_attribute('list') is None
    page.evaluate('''()=>{var native=window.fetch;window.fetch=async function(url,opts){if(url==='/api/equipment-dashboard/slots/2'){slots[7]={id:'C',name:'기존 설비 C'};return {ok:false,json:async()=>({detail:{code:'equipment_exists',message:'이미 등록된 설비 ID입니다: C (슬롯 8).',slot:7,registry:{slots:slots,default_equipment:'A'}}})};}return native(url,opts);};}''')
    submit(page);page.wait_for_function("document.querySelector('.ed-dialog [role=alert]').textContent.includes('슬롯 8')")
    assert page.locator('.ed-card[data-slot="7"]').get_attribute('data-equipment')=='C'
    assert page.locator('.ed-dialog [name=name]').input_value()=='설비 C'
    assert page.evaluate('slots[2]===null')
    page.locator('.ed-dialog .ed-actions button').first.click()
    assert page.locator('.ed-card[data-slot="7"] .ed-edit').is_enabled()


def test_model_failure_keeps_saved_card_visible_and_retries_same_id(page):
    fill_new(page);page.locator('.ed-dialog [name=aux_step_time]').fill('/bad/C')
    page.evaluate('failAux=true');submit(page)
    page.wait_for_function("document.querySelector('.ed-dialog [role=alert]').textContent.includes('aux save failed')")
    assert page.locator('.ed-card[data-slot="2"]').get_attribute('data-equipment')=='C'
    assert page.locator('.ed-dialog [name=equipment]').get_attribute('readonly') is not None
    page.evaluate('failAux=false');submit(page);page.wait_for_selector('.ed-dialog',state='detached')
    assert page.evaluate("slots.filter(e=>e&&e.id==='C').length")==1


def test_initial_list_failure_does_not_expose_registerable_empty_slots(page):
    browser=page.context.browser;other=browser.new_page();other.set_default_timeout(5000)
    try:
        other.set_content('<div id="view-equipment-dashboard" class="active"></div><div id="view-overview"></div>')
        other.add_script_tag(content="window.fetch=async()=>{throw Error('registry unavailable');};")
        other.add_script_tag(content=(STATIC/'equipment_dashboard.js').read_text())
        other.wait_for_function("document.querySelector('.ed-error').textContent.includes('registry unavailable')")
        assert other.locator('.ed-add').count()==9
        assert other.locator('.ed-add:enabled').count()==0
        assert other.locator('.ed-dialog').count()==0
        other.evaluate("window.fetch=async()=>({ok:true,json:async()=>({slots:[{id:'A',name:'기존 설비'}].concat(Array(8).fill(null)),default_equipment:'A'})})")
        other.evaluate('EquipmentDashboard.refresh()')
        assert other.locator('.ed-card[data-equipment=A]').count()==1
        assert other.locator('.ed-add:enabled').count()==8
    finally:other.close()
