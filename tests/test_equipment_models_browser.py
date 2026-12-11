"""Real browser checks for per-tool model forms and standalone export routes."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from src.app.export_html import build_export_html

FIREFOX='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox'
STATIC=Path('src/app/static')


def test_independent_model_forms_and_drafts_in_browser():
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path=FIREFOX,headless=True)
        page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content('<div class="active" id="view-equipment-dashboard"></div><div id="view-settings" class="active"><select id="settingsEquipment"></select><div id="equipmentModels"></div></div>')
        page.add_script_tag(content=r'''
var slots=Array(9).fill(null);slots[0]={id:'A',name:'설비 A'};slots[1]={id:'B',name:'설비 B'};
var models={A:{path:'',ready:false,uses_common:true},B:{path:'',ready:false,uses_common:true}},calls=[],fail=false;
window.invalidateOverviewQuery=function(){};window.checkModel=function(){};
window.pickFolder=async function(){return '/models/picked';};
window.fetch=async function(url,opts){
 calls.push(url);var data={},method=(opts||{}).method||'GET',ok=true;
 if(url==='/api/equipment-dashboard')data={slots:slots,default_equipment:'A'};
 else if(url==='/api/equipment-models')data={equipments:['A','B'].map(e=>Object.assign({equipment:e,name:'설비 '+e},models[e]))};
 else if(url.startsWith('/api/equipment-models/')){var key=url.split('/').pop();
  if(fail){data={detail:'검사 중에는 변경할 수 없습니다.'};ok=false;}
  else if(method==='DELETE')models[key]={path:'',ready:false,uses_common:true};
  else models[key]={path:JSON.parse(opts.body).path,ready:true,uses_common:false};
 }else if(url.startsWith('/api/overview?'))data={hour:{total:0},hour_chambers:[]};
 return {ok:ok,json:async()=>data};
};
''')
        page.add_script_tag(content=(STATIC/'equipment_dashboard.js').read_text())
        a=page.locator('#equipmentModels [data-equipment=A]');b=page.locator('#equipmentModels [data-equipment=B]')
        a.locator('input').wait_for()
        a.locator('input').fill('/models/A');page.evaluate("EquipmentDashboard.selectSettingsEquipment('B')");b.locator('input').fill('/models/draft-B')
        page.evaluate('EquipmentDashboard.refresh()')
        assert b.locator('input').input_value()=='/models/draft-B'
        page.evaluate("EquipmentDashboard.selectSettingsEquipment('A')")
        a.get_by_role('button',name='등록·적용').click()
        page.wait_for_function("models.A.ready && document.querySelector('#equipmentModels [data-equipment=A] p').textContent.includes('적용됨')")
        assert a.get_by_role('button',name='등록·적용').is_enabled()
        page.evaluate("EquipmentDashboard.selectSettingsEquipment('B')")
        assert b.locator('input').input_value()=='/models/draft-B'
        assert page.evaluate('models.B.uses_common')
        page.evaluate('fail=true');b.get_by_role('button',name='등록·적용').click()
        b.get_by_text('검사 중에는 변경할 수 없습니다.').wait_for()
        assert page.evaluate('models.A.path')=='/models/A'
        page.evaluate('fail=false');page.evaluate("EquipmentDashboard.selectSettingsEquipment('A')");a.get_by_role('button',name='공통 모델 사용').click()
        page.wait_for_function('models.A.uses_common')
        assert not errors
        browser.close()


def test_export_revision_cache_favorites_and_read_only_panels(tmp_path):
    cfg=dict(model_id='demo-model',equipment='EXAMPLE_A',now='2026-11-26T12:00:00',favorite_overrides={'S1':True,'S2':False},sensors=['S1','S2'],recon_sensors=['S1'],recipes=['R'],status={'model_ready':True},rule={'mode':'raw','bands':{'warn':2,'crit':3}})
    wafers=[dict(wafer_id='EQ_EXAMPLE*1',date='2026-11-26',ts='2026-11-26T11:30:00',chamber='dsv1',recipe='R',ratio=1.5,verdict='NG',band='caution'),dict(wafer_id='EQ_EXAMPLE*2',date='2026-11-26',ts='2026-11-26T11:40:00',chamber='dsv2',recipe='R',ratio=.5,verdict='OK',band='ok')]
    html=build_export_html((STATIC/'index.html').read_text(),wafers,{},cfg,STATIC)
    assert 'id="equipmentModels"' not in html and 'id="equipmentDataFolders"' not in html
    artifact=tmp_path/'demo.html';artifact.write_text(html)
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path=FIREFOX,headless=True)
        page=browser.new_page();errors=[];external=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:external.append(r.url) if r.url.startswith(('http:','https:')) else None)
        page.goto(artifact.as_uri())
        result=page.evaluate('''async()=>{
          var revision=await fetch('/api/overview/revision').then(r=>r.json());
          var overview=await fetch('/api/overview?range=all&scale=day').then(r=>r.json());
          return {registry:await fetch('/api/equipment-dashboard').then(r=>r.json()),revision:revision,overview:overview,favorites:FullAnalysis.utils.loadFavorites('demo-model'),statistics:typeof FullAnalysis.utils.phaseValue};
        }''')
        assert result['registry']['default_equipment']=='EXAMPLE_A'
        assert result['registry']['slots']==[{'id':'EXAMPLE_A','name':'EXAMPLE_A'}]
        assert result['revision']['revision'].startswith('offline:')
        assert result['overview']['chamber_summaries']['dsv1']['bad']==1
        assert result['overview']['chamber_summaries']['dsv2']['total']==1
        assert result['overview']['hour_summaries']['dsv1']['bad']==1
        assert result['favorites']=={'S1':True,'S2':False}
        assert not errors and not external
        browser.close()


def test_registration_selects_discovered_model_and_handles_failed_apply():
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path=FIREFOX,headless=True)
        page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content('<div class="active" id="view-equipment-dashboard"></div><div id="view-settings" class="active"><select id="settingsEquipment"></select><div id="equipmentModels"></div></div>')
        page.add_script_tag(content=r'''
var slots=Array(9).fill(null),models={},calls=[],failApply=false;
var available=[{name:'모델 A',dir:'/app/models/A',key:'A'},{name:'모델 A',dir:'/app/models/A',key:'A'},{name:'모델 B',dir:'/app/models/B',key:'B'}];
window.invalidateOverviewQuery=function(){};window.checkModel=function(){};
window.pickFolder=async function(){return '/external/model';};
window.fetch=async function(url,opts){
 opts=opts||{};var method=opts.method||'GET',body=JSON.parse(opts.body||'{}'),data={},ok=true;calls.push({url:url,method:method,body:body});
 if(url==='/api/equipment-dashboard')data={slots:slots,default_equipment:(slots.find(Boolean)||{}).id||''};
 else if(url==='/api/equipment-models')data={models:available,equipments:slots.filter(Boolean).map(e=>Object.assign({equipment:e.id,name:e.name,path:'',uses_common:true,ready:false},models[e.id]||{}))};
 else if(url.startsWith('/api/equipment-dashboard/slots/')){var index=+url.split('/').pop();slots[index]={id:body.id.toUpperCase(),name:body.name,chamber_paths:body.chamber_paths};data={slots:slots,default_equipment:slots[0].id};}
 else if(url.startsWith('/api/equipment-models/')){var key=url.split('/').pop();
  if(failApply){ok=false;data={detail:'손상된 모델'};}
  else models[key]=method==='DELETE'?{path:'',uses_common:true,ready:false}:{path:body.path,uses_common:false,ready:true};
 }else if(url.startsWith('/api/overview?'))data={hour:{total:0},hour_chambers:[]};
 return {ok:ok,json:async()=>data};
};
''')
        page.add_script_tag(content=(STATIC/'equipment_dashboard.js').read_text())
        page.locator('.ed-add').first.click();dialog=page.locator('.ed-dialog')
        select=dialog.get_by_label('설비 등록 모델 선택',exact=True);select.wait_for()
        assert select.locator('option').all_text_contents()==['공통 모델 사용','모델 A','모델 B']
        assert page.evaluate("calls.filter(c=>c.url.startsWith('/api/equipment-models/')&&c.method==='PUT').length")==0
        dialog.locator('[name=equipment]').fill('tool_a');dialog.locator('[name=name]').fill('테스트 설비')
        select.select_option('/app/models/B')
        assert dialog.get_by_label('설비 등록 모델 선택 경로',exact=True).input_value()=='/app/models/B'
        dialog.get_by_role('button',name='설비 등록',exact=True).click()
        page.wait_for_function("models.TOOL_A && models.TOOL_A.ready && !document.querySelector('.ed-dialog')")
        assert page.evaluate('models.TOOL_A.path')=='/app/models/B'
        page.wait_for_function("document.querySelector('#equipmentModels [data-equipment=TOOL_A] select').value==='/app/models/B'")
        before=page.evaluate("calls.filter(c=>c.url.startsWith('/api/equipment-models/')&&c.method==='PUT').length")
        page.get_by_role('button',name='등록 정보 수정',exact=True).click()
        dialog.get_by_label('설비 등록 모델 선택',exact=True).wait_for()
        assert dialog.get_by_label('설비 등록 모델 선택',exact=True).input_value()=='/app/models/B'
        dialog.get_by_role('button',name='설비 등록',exact=True).click();dialog.wait_for(state='detached')
        assert page.evaluate("calls.filter(c=>c.url.startsWith('/api/equipment-models/')&&c.method==='PUT').length")==before
        page.locator('.ed-add').first.click();dialog.get_by_label('설비 등록 모델 선택',exact=True).wait_for()
        dialog.locator('[name=equipment]').fill('tool_b');dialog.locator('[name=name]').fill('두 번째 설비')
        dialog.locator('.ed-registration-model').get_by_role('button',name='폴더 선택',exact=True).click()
        page.wait_for_function("document.querySelector('.ed-dialog[open] select[aria-label=\"설비 등록 모델 선택\"]').value==='/external/model'")
        page.evaluate('failApply=true');dialog.get_by_role('button',name='설비 등록',exact=True).click()
        dialog.get_by_role('alert').get_by_text('설비 정보는 저장되었습니다.',exact=False).wait_for()
        assert page.locator('.ed-card[data-equipment=TOOL_B]').count()==1
        assert not page.evaluate('models.TOOL_B && models.TOOL_B.ready')
        assert dialog.get_by_label('설비 등록 모델 선택 경로',exact=True).input_value()=='/external/model'
        page.evaluate('failApply=false');dialog.get_by_role('button',name='설비 등록',exact=True).click();dialog.wait_for(state='detached')
        assert page.evaluate('models.TOOL_B.path')=='/external/model'
        page.evaluate("EquipmentDashboard.selectSettingsEquipment('TOOL_B')")
        settings=page.locator('#equipmentModels [data-equipment=TOOL_B]')
        settings.get_by_label('TOOL_B 모델 선택',exact=True).select_option('')
        settings.get_by_role('button',name='등록·적용',exact=True).click();page.wait_for_function('models.TOOL_B.uses_common')
        assert page.evaluate('models.TOOL_A.path')=='/app/models/B'
        assert not errors
        browser.close()
