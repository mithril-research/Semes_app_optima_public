"""Registration dialog resumes durable partial setup and preserves edits."""
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
FIREFOX='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox'


@pytest.fixture
def page():
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path=FIREFOX,headless=True)
        page=browser.new_page();page.set_default_timeout(8000)
        page.set_content('<div class="active" id="view-equipment-dashboard"></div><div id="view-overview"></div>')
        page.add_script_tag(content=r'''
var registry={slots:Array(9).fill(null),default_equipment:''},journal=null,failAux=true,failState=false,lostResponse=false,requests=[],modelApplies=0;
function invalidateOverviewQuery(){}
window.fetch=async function(url,options){
 options=options||{};var method=options.method||'GET',body=JSON.parse(options.body||'{}');requests.push([url,method]);
 var value={},status=200;
 if(url==='/api/equipment-dashboard')value=registry;
 else if(url==='/api/equipment-models')value={models:[{name:'Test',dir:'/models/test'}],equipments:registry.slots.filter(Boolean).map(e=>({equipment:e.id,path:'/models/test',ready:true,uses_common:false}))};
 else if(url.startsWith('/api/equipment-auxiliary-models/'))value={paths:{step_time:'',cylinder:''}};
 else if(url.startsWith('/api/equipment-setup/')){
  if(method==='GET'){
   if(failState)throw Error('offline');
   value={supported:true,setup:journal&&journal.status!=='complete'?journal:null,registry:registry};
  }else{
   var prior=journal;registry.slots[0]={id:body.id.toUpperCase(),name:body.name,chamber_paths:body.chamber_paths};registry.default_equipment=registry.slots[0].id;
   if(!prior||!prior.completed.includes('model'))modelApplies++;
   journal={desired:body,completed:['registration','model'],step:'auxiliary',status:'partial',error:'보조모델 저장 실패'};
   if(failAux){status=500;value={detail:{code:'equipment_setup_incomplete',message:'이어서 저장하세요.',setup:journal,registry:registry}};}
   else{journal={...journal,completed:['registration','model','auxiliary','finalize'],step:'',status:'complete',error:''};value={...registry,setup:journal};}
   if(lostResponse){lostResponse=false;throw Error('connection interrupted');}
  }
 }else if(url.startsWith('/api/overview'))value={hour:{total:0},hour_chambers:[]};
 return {ok:status===200,status:status,json:async()=>JSON.parse(JSON.stringify(value))};
};
''')
        page.add_script_tag(content=(ROOT/'src/app/static/equipment_dashboard.js').read_text())
        page.evaluate('()=>EquipmentDashboard.ready')
        yield page
        browser.close()


def start(page):
    page.locator('.ed-add').first.click();form=page.locator('.ed-dialog')
    form.get_by_role('button',name='설비 등록',exact=True).wait_for(state='visible')
    page.wait_for_function('!document.querySelector(".ed-dialog [type=submit]").disabled')
    form.locator('[name=equipment]').fill('A');form.locator('[name=name]').fill('설비 A')
    form.locator('[name=dsv1]').fill('/data/A')
    form.get_by_label('설비 등록 모델 선택',exact=True).select_option('/models/test')
    form.locator('[name=aux_step_time]').fill('/aux/time');form.locator('[name=aux_cylinder]').fill('/aux/cylinder')
    return form


def test_partial_setup_reopens_with_inputs_and_resumes_without_model_reload(page):
    form=start(page);form.get_by_role('button',name='설비 등록',exact=True).click()
    page.wait_for_function('document.querySelector(".ed-setup-progress").textContent.includes("보조모델: 확인 필요")')
    assert '설비 정보: 완료' in form.locator('.ed-setup-progress').inner_text()
    assert form.locator('[name=equipment]').get_attribute('readonly') is not None
    form.get_by_role('button',name='취소',exact=True).click()
    page.get_by_role('button',name='등록 정보 수정',exact=True).click()
    page.wait_for_function('document.querySelector(".ed-dialog [type=submit]").textContent==="이어서 저장"')
    form=page.locator('.ed-dialog')
    assert form.locator('[name=dsv1]').input_value()=='/data/A'
    assert form.locator('[name=aux_cylinder]').input_value()=='/aux/cylinder'
    assert form.get_by_label('설비 등록 모델 선택',exact=True).input_value()=='/models/test'
    page.evaluate('failAux=false')
    form.get_by_role('button',name='이어서 저장',exact=True).click();form.wait_for(state='detached')
    assert page.evaluate('modelApplies')==1
    assert not page.evaluate('requests.some(r=>r[0].startsWith("/api/equipment-dashboard/slots/"))')


def test_lost_response_queries_server_checkpoint_and_keeps_inputs(page):
    form=start(page);page.evaluate('lostResponse=true')
    form.get_by_role('button',name='설비 등록',exact=True).click()
    page.wait_for_function('document.querySelector(".ed-dialog [type=submit]").textContent==="이어서 저장"')
    assert form.locator('[name=aux_step_time]').input_value()=='/aux/time'
    page.evaluate('failAux=false')
    form.get_by_role('button',name='이어서 저장',exact=True).click();form.wait_for(state='detached')
    assert page.evaluate('modelApplies')==1


def test_failed_state_check_blocks_saving_and_retry_preserves_draft(page):
    page.evaluate('failState=true')
    page.locator('.ed-add').first.click();form=page.locator('.ed-dialog')
    form.get_by_role('button',name='저장 상태 다시 확인',exact=True).wait_for(state='visible')
    form.locator('[name=equipment]').fill('KEEP')
    assert form.locator('[type=submit]').is_disabled()
    page.evaluate('failState=false')
    form.get_by_role('button',name='저장 상태 다시 확인',exact=True).click()
    page.wait_for_function('!document.querySelector(".ed-dialog [type=submit]").disabled')
    assert form.locator('[name=equipment]').input_value()=='KEEP'
