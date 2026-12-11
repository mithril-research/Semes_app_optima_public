"""Settings select one registered equipment independently of the other tabs."""
import re
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright
STATIC=Path(__file__).resolve().parents[1]/'src/app/static'


@pytest.fixture
def page():
    source=(STATIC/'index.html').read_text()
    panels=''.join(re.search(r'<section\b[^>]*id="'+name+r'"[^>]*>[\s\S]*?</section>',source).group(0)
                   for name in ['settingsEquipmentPanel','equipmentModelPanel','equipmentAuxiliaryPanel','equipmentDataPanel'])
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();page.set_default_timeout(7000)
        page.set_content('<div id="view-equipment-dashboard"></div><div id="view-settings" class="active">'+panels+'</div><select id="mtEquipment"><option>B</option></select><select id="calEquipment"><option>A</option></select>')
        page.add_script_tag(content=r'''
var autoEnabled={A:true,B:false},autoGlobal=true,deferAutoA=false,releaseAutoA=null,failAutoSave=false,failAutoRead=false,deferAutoRead=false,releaseAutoRead=null;
var auxiliaryPaths={A:{step_time:'/aux/A/time',cylinder:'/aux/A/cylinder'},B:{step_time:'/aux/B/time',cylinder:'/aux/B/cylinder'}},deferAuxA=false,releaseAuxA=null,failAux=false;
var slots=Array(9).fill(null),models={},calls=[],failFolder=false,deferModelsA=false,releaseModelsA=null,deferApplyA=false,releaseApplyA=null;
['A','B'].forEach((id,i)=>{slots[i]={id:id,name:'설비 '+id,chamber_paths:{}};for(var n=1;n<=6;n++)slots[i].chamber_paths['dsv'+n]='/data/'+id+'/'+n;models[id]={path:'/models/'+id,ready:true,uses_common:false};});
var invalidations=0;function invalidateOverviewQuery(){invalidations++;}function checkModel(){}async function pickFolder(){return '/picked';}
function registry(){return JSON.parse(JSON.stringify({slots:slots,default_equipment:'A'}));}
function modelResponse(){return {equipments:slots.filter(Boolean).map(e=>Object.assign({equipment:e.id,name:e.name},models[e.id])),models:[{name:'model A',dir:'/models/A'},{name:'model B',dir:'/models/B'}]};}
function response(data,ok=true){return {ok:ok,json:async()=>JSON.parse(JSON.stringify(data))};}
window.fetch=async function(url,opts){opts=opts||{};var method=opts.method||'GET',body=JSON.parse(opts.body||'{}');calls.push({url:url,method:method,body:body});
 if(url==='/api/equipment-dashboard')return response(registry());
 if(url==='/api/equipment-models'){if(deferModelsA&&document.getElementById('settingsEquipment').value==='A')return new Promise(resolve=>releaseModelsA=()=>resolve(response(modelResponse())));return response(modelResponse());}
 if(url.startsWith('/api/equipment-dashboard/slots/')){if(failFolder)return response({detail:'folder save failed'},false);slots[Number(url.split('/').pop())]=body;return response(registry());}
 if(url.startsWith('/api/equipment-auxiliary-models/')){var auxId=url.split('/').pop();function applyAux(){if(method==='PUT'){if(failAux)return response({detail:'aux save failed'},false);auxiliaryPaths[auxId]=body;}return response({equipment:auxId,paths:auxiliaryPaths[auxId],defaults:{step_time:'/common/time',cylinder:'/common/cylinder'}});}if(auxId==='A'&&deferAuxA)return new Promise(resolve=>releaseAuxA=()=>resolve(applyAux()));return applyAux();}
 if(url.startsWith('/api/equipment-models/')){var id=url.split('/').pop();function apply(){models[id]=method==='DELETE'?{path:'',ready:false,uses_common:true}:{path:body.path,ready:true,uses_common:false};return response({equipment:id});}if(deferApplyA&&id==='A')return new Promise(resolve=>releaseApplyA=()=>resolve(apply()));return apply();}
 if(url==='/api/autopilot/toggle'){if(failAutoSave)return response({detail:'fixture save failed'},false);function apply(){autoEnabled[body.equipment]=body.enabled;return response({enabled:autoGlobal,equipment_enabled:autoEnabled});}if(deferAutoA&&body.equipment==='A')return new Promise(resolve=>releaseAutoA=()=>resolve(apply()));return apply();}
 if(url==='/api/autopilot'){if(failAutoRead)throw Error('fixture read failed');var snapshot=JSON.parse(JSON.stringify({enabled:autoGlobal,equipment_enabled:autoEnabled}));if(deferAutoRead)return new Promise(resolve=>releaseAutoRead=()=>resolve(response(snapshot)));return response(snapshot);}
 if(url.startsWith('/api/status'))return response({model_ready:false,autopilot:{enabled:autoGlobal,equipment_enabled:autoEnabled}});
 return response({hour_chambers:[],hour:{}});
};
''')
        page.add_script_tag(content=(STATIC/'equipment_dashboard.js').read_text())
        page.wait_for_selector('#equipmentModels [data-equipment=A]')
        try:yield page
        finally:browser.close()


def select(page,equipment):
    page.locator('#settingsEquipment').select_option(equipment)
    page.wait_for_selector('#equipmentModels [data-equipment='+equipment+']')


def test_selected_equipment_only_and_drafts_save_independently(page):
    assert page.locator('#settingsEquipment option').all_text_contents()==['A · 설비 A','B · 설비 B']
    assert page.locator('#equipmentModels [data-equipment]').count()==1
    assert page.locator('#equipmentDataFolders .ed-chamber-folder').count()==6
    page.locator('#equipmentDataFolders [name=dsv1]').fill('/draft/A')
    page.locator('#equipmentModels input').fill('/draft/model-A')
    select(page,'B')
    assert page.locator('#equipmentDataFolders [data-equipment=B]').count()==1
    assert page.locator('#equipmentDataFolders [name=dsv1]').input_value()=='/data/B/1'
    assert page.locator('#equipmentModels input').input_value()=='/models/B'
    page.locator('#equipmentDataFolders [name=dsv2]').fill('/new/B/2')
    page.locator('#equipmentDataFolders').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("slots[1].chamber_paths.dsv2==='/new/B/2'&&!document.querySelector('#equipmentDataFolders .primary').disabled")
    assert page.evaluate('slots[0].chamber_paths.dsv1')=='/data/A/1'
    select(page,'A')
    assert page.locator('#equipmentDataFolders [name=dsv1]').input_value()=='/draft/A'
    assert page.locator('#equipmentModels input').input_value()=='/draft/model-A'
    page.locator('#equipmentModels').get_by_role('button',name='등록·적용').click()
    page.wait_for_function("models.A.path==='/draft/model-A'")
    assert page.evaluate('models.B.path')=='/models/B'
    assert page.evaluate('EquipmentDashboard.equipment()')=='A'
    assert page.locator('#mtEquipment').input_value()=='B' and page.locator('#calEquipment').input_value()=='A'


def test_late_response_and_model_application_cannot_switch_the_settings_scope(page):
    page.evaluate("deferModelsA=true;EquipmentDashboard.selectSettingsEquipment('A')")
    page.wait_for_function('releaseModelsA!==null')
    select(page,'B');page.evaluate('releaseModelsA()')
    assert page.locator('#equipmentModels [data-equipment=A]').count()==0
    assert page.locator('#settingsEquipment').input_value()=='B'
    page.evaluate('deferModelsA=false');select(page,'A')
    page.locator('#equipmentModels input').fill('/new/model-A');page.evaluate('deferApplyA=true')
    page.locator('#equipmentModels').get_by_role('button',name='등록·적용').click();page.wait_for_function('releaseApplyA!==null')
    select(page,'B')
    assert page.locator('#equipmentModels').get_by_role('button',name='등록·적용').is_enabled()
    page.evaluate('releaseApplyA()')
    page.wait_for_function("models.A.path==='/new/model-A'")
    assert page.locator('#settingsEquipment').input_value()=='B'
    assert page.locator('#equipmentModels [data-equipment=A]').count()==0
    assert page.evaluate('models.B.path')=='/models/B'


def test_failed_save_preserves_draft_and_removed_equipment_falls_back(page):
    select(page,'B');page.evaluate('failFolder=true')
    page.locator('#equipmentDataFolders [name=dsv1]').fill('/failed/B')
    page.locator('#equipmentDataFolders').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("document.querySelector('.ed-folder-save-status').textContent==='folder save failed'")
    select(page,'A');select(page,'B')
    assert page.locator('#equipmentDataFolders [name=dsv1]').input_value()=='/failed/B'
    page.evaluate('slots[1]=null;EquipmentDashboard.refresh()')
    page.wait_for_function("document.querySelector('#settingsEquipment').value==='A'")
    page.evaluate('slots[0]=null;EquipmentDashboard.refresh()')
    page.wait_for_function("document.querySelector('#settingsEquipment').disabled")
    assert page.locator('#equipmentDataFolders .ed-chamber-folder').count()==0
    assert page.locator('#equipmentModels [data-equipment]').count()==0


def test_model_status_request_uses_settings_equipment(page):
    source=(STATIC/'index.html').read_text();script=source[source.index('var MODEL_READY_OBSERVED='):source.index('// LOT 칸 위치 저장')]
    page.add_script_tag(content="var OVERVIEW_QUERY_READY=false;function overviewIsActive(){return false;}"+script)
    select(page,'B')
    page.wait_for_function("calls.some(c=>c.url==='/api/status?equipment=B')")
    assert page.evaluate('EquipmentDashboard.equipment()')=='A'


def test_settings_auto_toggle_uses_selected_equipment_and_ignores_late_save(page):
    source=(STATIC/'index.html').read_text()
    functions=source[source.index('var SETTINGS_STATUS_SEQ='):source.index('async function loadModels()')]
    functions+=source[source.index('async function saveApTgl()'):source.index('async function cpuLoad()')]
    page.evaluate("document.querySelector('#view-settings').insertAdjacentHTML('beforeend','<input id=apTgl type=checkbox onchange=saveApTgl()><span id=apTglMsg></span>')")
    page.add_script_tag(content="const $=s=>document.querySelector(s);"+functions)
    select(page,'B');page.wait_for_function("!document.getElementById('apTgl').disabled&&!document.getElementById('apTgl').checked")
    page.locator('#apTgl').click();page.wait_for_function('autoEnabled.B===true')
    assert page.evaluate("calls.some(c=>c.url==='/api/autopilot/toggle'&&c.body.equipment==='B'&&c.body.enabled===true)")
    assert page.evaluate('autoEnabled.A&&autoGlobal')
    select(page,'A');page.wait_for_function("document.getElementById('apTgl').checked&&!document.getElementById('apTgl').disabled")
    page.evaluate('deferAutoA=true');page.locator('#apTgl').click();page.wait_for_function('releaseAutoA!==null')
    select(page,'B');page.wait_for_function("document.getElementById('apTgl').checked&&!document.getElementById('apTgl').disabled")
    page.evaluate('releaseAutoA()');page.wait_for_function('autoEnabled.A===false')
    assert page.locator('#settingsEquipment').input_value()=='B' and page.locator('#apTgl').is_checked()
    assert page.evaluate('autoGlobal&&autoEnabled.B')
    select(page,'A');page.wait_for_function("!document.getElementById('apTgl').checked&&!document.getElementById('apTgl').disabled")
    page.evaluate('slots[0]=null;slots[1]=null;EquipmentDashboard.refresh().then(refreshSettings)')
    page.wait_for_function("document.getElementById('settingsEquipment').disabled&&document.getElementById('apTgl').disabled")


def install_auto(page):
    source=(STATIC/'index.html').read_text()
    functions=source[source.index('var SETTINGS_STATUS_SEQ='):source.index('async function loadModels()')]
    functions+=source[source.index('async function saveApTgl()'):source.index('async function cpuLoad()')]
    page.evaluate("document.querySelector('#view-settings').insertAdjacentHTML('beforeend','<input id=apTgl type=checkbox onchange=saveApTgl()><span id=apTglMsg></span>')")
    page.add_script_tag(content="const $=s=>document.querySelector(s);"+functions)
    select(page,'B')
    page.wait_for_function("!document.getElementById('apTgl').disabled&&!document.getElementById('apTgl').checked")


def test_settings_panels_are_visible_without_disclosure_controls(page):
    for panel in ['equipmentModelPanel','equipmentDataPanel']:
        assert page.locator('#'+panel+' details,#'+panel+' summary').count()==0
    assert page.locator('#equipmentModels input').is_visible()
    assert page.locator('#equipmentDataFolders [name=dsv1]').is_visible()


def test_saved_auto_state_is_immediate_without_heavy_status_or_followup_get(page):
    install_auto(page)
    page.evaluate('calls=[];failAutoRead=true')
    page.locator('#apTgl').click()
    page.wait_for_function("autoEnabled.B&&document.getElementById('apTglMsg').textContent==='B 자동 검사 켜짐'&&!document.getElementById('apTgl').disabled")
    assert page.locator('#apTgl').is_checked()
    assert page.evaluate("calls.map(c=>c.url)")==['/api/autopilot/toggle']
    page.evaluate('refreshSettings()')
    page.wait_for_function("document.getElementById('apTglMsg').textContent.includes('상태 조회 실패')")
    assert page.locator('#apTgl').is_checked() and page.locator('#apTgl').is_enabled()
    page.evaluate('failAutoSave=true')
    page.locator('#apTgl').click()
    page.wait_for_function("document.getElementById('apTglMsg').textContent.includes('fixture save failed')")
    assert page.locator('#apTgl').is_checked() and page.locator('#apTgl').is_enabled()
    assert page.evaluate('autoEnabled.B')


def test_late_auto_read_cannot_undo_new_saved_checkbox(page):
    install_auto(page)
    page.evaluate('deferAutoRead=true;refreshSettings();void 0')
    page.wait_for_function('releaseAutoRead!==null')
    page.locator('#apTgl').click()
    page.wait_for_function("autoEnabled.B&&!document.getElementById('apTgl').disabled")
    page.evaluate('releaseAutoRead();void 0')
    assert page.locator('#apTgl').is_checked()
    assert page.locator('#apTglMsg').inner_text()=='B 자동 검사 켜짐'


def test_other_equipment_model_apply_does_not_reset_open_overview(page):
    select(page,'B')
    page.locator('#equipmentModels input').fill('/changed/B')
    page.locator('#equipmentModels').get_by_role('button',name='등록·적용').click()
    page.wait_for_function("models.B.path==='/changed/B'&&!document.querySelector('#equipmentModels .primary').disabled")
    assert page.evaluate('invalidations')==0
    assert page.evaluate('EquipmentDashboard.equipment()')=='A'
    select(page,'A')
    page.locator('#equipmentModels input').fill('/changed/A')
    page.locator('#equipmentModels').get_by_role('button',name='등록·적용').click()
    page.wait_for_function("models.A.path==='/changed/A'&&!document.querySelector('#equipmentModels .primary').disabled")
    assert page.evaluate('invalidations')==1


def test_auxiliary_paths_follow_selected_equipment_and_preserve_drafts(page):
    page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=A]')
    assert page.locator('#equipmentAuxiliaryModels [name=step_time]').input_value()=='/aux/A/time'
    page.locator('#equipmentAuxiliaryModels [name=step_time]').fill('/draft/A/time')
    select(page,'B');page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=B]')
    assert page.locator('#equipmentAuxiliaryModels [name=cylinder]').input_value()=='/aux/B/cylinder'
    page.locator('#equipmentAuxiliaryModels [name=cylinder]').fill('/new/B/cylinder')
    page.locator('#equipmentAuxiliaryModels').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("auxiliaryPaths.B.cylinder==='/new/B/cylinder'&&!document.querySelector('#equipmentAuxiliaryModels .primary').disabled")
    assert page.evaluate('auxiliaryPaths.A.step_time')=='/aux/A/time'
    select(page,'A');page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=A]')
    assert page.locator('#equipmentAuxiliaryModels [name=step_time]').input_value()=='/draft/A/time'
    page.locator('#equipmentAuxiliaryModels').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("auxiliaryPaths.A.step_time==='/draft/A/time'")
    assert page.evaluate('EquipmentDashboard.equipment()')=='A'
    assert page.locator('#mtEquipment').input_value()=='B'


def test_auxiliary_late_responses_and_failed_save_keep_the_correct_equipment(page):
    page.evaluate("deferAuxA=true;EquipmentDashboard.selectSettingsEquipment('A')")
    page.wait_for_function('releaseAuxA!==null')
    select(page,'B');page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=B]')
    page.evaluate('releaseAuxA();void 0')
    assert page.locator('#equipmentAuxiliaryModels [data-equipment=A]').count()==0
    page.locator('#equipmentAuxiliaryModels [name=step_time]').fill('/bad/B/time')
    page.evaluate('failAux=true')
    page.locator('#equipmentAuxiliaryModels').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("document.getElementById('equipmentAuxiliaryModels').textContent.includes('aux save failed')")
    assert page.locator('#equipmentAuxiliaryModels [name=step_time]').input_value()=='/bad/B/time'
    assert page.evaluate('auxiliaryPaths.B.step_time')=='/aux/B/time'
    page.evaluate('deferAuxA=false');select(page,'A');page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=A]')
    page.locator('#equipmentAuxiliaryModels [name=cylinder]').fill('/new/A/cylinder')
    page.evaluate('deferAuxA=true;failAux=false')
    page.locator('#equipmentAuxiliaryModels').get_by_role('button',name='저장',exact=True).click()
    page.wait_for_function("calls.some(c=>c.url==='/api/equipment-auxiliary-models/A'&&c.method==='PUT')")
    select(page,'B');page.wait_for_selector('#equipmentAuxiliaryModels [data-equipment=B]')
    page.evaluate('releaseAuxA();void 0')
    page.wait_for_function("auxiliaryPaths.A.cylinder==='/new/A/cylinder'")
    assert page.locator('#equipmentAuxiliaryModels [data-equipment=A]').count()==0


def install_overview_auto(page):
    install_auto(page)
    source=(STATIC/'index.html').read_text()
    polling=source[source.index('var _apLastScan='):source.index('setInterval(pollAutoScan,2500)')]
    page.evaluate("document.body.insertAdjacentHTML('beforeend','<div id=lastScanLine></div><button id=watchToggle onclick=toggleWatch()>auto</button>')")
    toggle=source[source.index('async function toggleWatch()'):source.index('function setReportBusy(')]
    page.add_script_tag(content="var activeOverview='B',OVPROG=null;function overviewEquipment(){return activeOverview;}async function statusJSON(url){var r=await fetch(url);if(!r.ok)throw Error('status failed');return r.json();}"+polling+toggle)


def test_overview_auto_line_uses_same_equipment_flag_as_settings(page):
    install_overview_auto(page)
    page.evaluate('()=>pollAutoScan()')
    assert page.locator('#lastScanLine').inner_text()=='자동검사 꺼짐'
    assert not page.locator('#apTgl').is_checked()
    assert not page.locator('#watchToggle').evaluate("el=>el.classList.contains('on')")
    page.locator('#apTgl').click()
    page.wait_for_function("autoEnabled.B&&!document.getElementById('apTgl').disabled")
    assert '자동검사 켜짐' in page.locator('#lastScanLine').inner_text()
    page.locator('#watchToggle').click()
    page.wait_for_function('!autoEnabled.B')
    assert not page.locator('#apTgl').is_checked()
    assert page.locator('#lastScanLine').inner_text()=='자동검사 꺼짐'
    page.evaluate("activeOverview='A';refreshOverviewAuto()")
    page.wait_for_function("document.getElementById('lastScanLine').textContent.includes('켜짐')")
    assert not page.locator('#apTgl').is_checked()  # Settings still selects B.
    assert page.locator('#watchToggle').evaluate("el=>el.classList.contains('on')")


def test_old_overview_poll_cannot_revert_successfully_saved_auto_state(page):
    install_overview_auto(page)
    page.evaluate('()=>pollAutoScan()')
    page.evaluate('deferAutoRead=true;window.oldAutoPoll=pollAutoScan();void 0')
    page.wait_for_function('releaseAutoRead!==null')
    page.locator('#apTgl').click()
    page.wait_for_function("autoEnabled.B&&!document.getElementById('apTgl').disabled")
    page.evaluate('releaseAutoRead();void 0');page.evaluate('()=>window.oldAutoPoll')
    assert page.locator('#apTgl').is_checked()
    assert '자동검사 켜짐' in page.locator('#lastScanLine').inner_text()


def test_new_poll_does_not_reuse_a_pre_save_inflight_status_request(page):
    install_overview_auto(page)
    source=(STATIC/'index.html').read_text()
    page.add_script_tag(content=source[source.index('var STATUS_REQUESTS='):source.index('async function mtProgTick()')])
    page.evaluate('()=>pollAutoScan()')
    page.evaluate('deferAutoRead=true;window.pendingOld=pollAutoScan();void 0')
    page.wait_for_function('releaseAutoRead!==null')
    page.evaluate('window.firstAutoRelease=releaseAutoRead')
    page.locator('#apTgl').click()
    page.wait_for_function("autoEnabled.B&&!document.getElementById('apTgl').disabled")
    page.evaluate('deferAutoRead=false')
    page.evaluate('()=>pollAutoScan()')
    assert '자동검사 켜짐' in page.locator('#lastScanLine').inner_text()
    page.evaluate('firstAutoRelease();void 0');page.evaluate('()=>window.pendingOld')
    assert page.locator('#apTgl').is_checked()
    assert '자동검사 켜짐' in page.locator('#lastScanLine').inner_text()
