"""Real frontend navigation with synthetic, cancellable API responses."""
from pathlib import Path
import re
import pytest
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]

def piece(s,a,b):return s[s.index(a):s.index(b,s.index(a))]

@pytest.fixture
def page():
    s=(ROOT/'src/app/static/index.html').read_text()
    js=re.search(r'^const esc = .+;$',s,re.M).group(0)+'\n'
    js+=piece(s,'async function openWaferInDetail(', 'function bucketWindow(')
    js+=piece(s,'function _detailRange(){','var DWAFERS_ALL=')
    js+=piece(s,'var DETAIL_SELECTION=null,','// 진행바 —')
    js+=piece(s,'async function loadDetailWafers(', '// 센서별 이상점수 바 뷰')
    markup='''<div id="detailScoreControls"></div><div id="detailSelectionSummary"></div><details id="detailScoreSelector"></details><input id="detailStart"><input id="detailEnd"><select id="detailChamber"></select><select id="detailRecipe"></select><select id="detailWafer"></select><button id="detailGo"></button><div id="detailEmpty"><p></p></div><div id="detailBody"><div id="dTitle"></div><div id="dVerdict"></div><div id="dScore"></div><div id="dAuxModels"></div><div id="dSensors"></div></div>'''
    setup='''var DWAFERS=[],DWAFERS_ALL=[],DETAIL_JUMP_SEQ=0,INTEGRATED_SCORE_MODE='original';
function overviewEquipment(){return 'EQ_EXAMPLE_A';}function overviewEquipmentQuery(){return '&equipment='+overviewEquipment();}
function switchView(){}function detailProg(){}function gradeOf(){return 'ok';}function badBadge(){return '';}
function flr2(x){return Math.floor(x*100)/100;}function renderDetailAuxiliary(){}function renderSensorBars(){}
function scSensorProcessOrder(v){return v;}function mountStepRanges(el,steps){el.innerHTML=steps.map(s=>'<input type="checkbox" checked value="'+s+'">').join('');}
window.trace=[];
window.fetch=async function(url,opts){
 var body=opts&&opts.body?JSON.parse(opts.body):null,entry={url:String(url),method:opts&&opts.method||'GET',body:body,has_abort_signal:!!(opts&&opts.signal),aborted:false};trace.push(entry);
 if(window.failCatalog&&url.startsWith('/api/scatter/steps')&&!body)return {ok:false};
 var slowCatalog=window.delayCatalogOnce&&url.startsWith('/api/scatter/steps')&&!body;if(slowCatalog)window.delayCatalogOnce=false;
 await new Promise((resolve,reject)=>{var timer=setTimeout(resolve,(window.delayOld&&String(url).includes('/W0000/'))||(window.delayHistory&&url.startsWith('/api/history/range'))||slowCatalog?2000:2);if(opts&&opts.signal)opts.signal.addEventListener('abort',()=>{entry.aborted=true;clearTimeout(timer);reject(new DOMException('Aborted','AbortError'));},{once:true});});
 var payload;
 if(url.startsWith('/api/history/range'))payload={wafers:window.fixtureRows};
 else if(url.startsWith('/api/scatter/steps')&&body)payload={wafers:body.wafers.map(w=>({wid:w.wid,ratio:.5,score:1,threshold:2}))};
 else if(url.startsWith('/api/scatter/steps'))payload={model_id:'fixture',steps:[1],sensors:['S']};
 else if(url.includes('/sensors-app-score'))payload={available:false,note:'audit placeholder'};
 else if(url.endsWith('/score-components'))payload=null;
 else throw Error('unexpected '+url);
 return {ok:true,json:async()=>payload};
};'''
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();page.set_content(markup);page.add_script_tag(content=setup+js)
        page.evaluate("window.SC_SENSOR_VIEW_STATE={model:'fixture',original:true,steps:[1],calcSensors:['S']}")
        try:yield page
        finally:browser.close()


def seed(page,count,original):
    page.evaluate("args=>{fixtureRows=Array.from({length:args.count},(_,i)=>({wafer_id:'W'+String(i).padStart(4,'0'),date:'2026-12-03',ts:'2026-12-03T12:00:00',ratio:.5,verdict:'OK',chamber:'dsv1',recipe:'R'}));SC_SENSOR_VIEW_STATE.original=args.original;}",dict(count=count,original=original))

@pytest.mark.parametrize('count,original,index',[(2,True,1),(2,True,0),(4000,False,3999)])
def test_clicked_wafer_alone_is_loaded_once(page,count,original,index):
    seed(page,count,original);target='W'+str(index).zfill(4)
    page.evaluate("wid=>openWaferInDetail(encodeURIComponent(wid),'2026-12-03',true)",target)
    trace=page.evaluate('trace')
    assert len([r for r in trace if r['method']=='GET' and r['url'].startswith('/api/scatter/steps')])==1
    history=[r for r in trace if r['url'].startswith('/api/history/range')]
    assert len(history)==1 and ('wid='+target) in history[0]['url'] and 'equipment=EQ_EXAMPLE_A' in history[0]['url']
    archives=[r for r in trace if r['url'].startswith('/api/archive/')]
    assert len(archives)==2 and all(('/'+target+'/') in r['url'] and r['has_abort_signal'] for r in archives)
    batches=[r for r in trace if r['method']=='POST']
    assert len(batches)==(0 if original else 1)
    assert all(r['body']['equipment']=='EQ_EXAMPLE_A' and r['body']['wafers']==[{'wid':target,'date':'2026-12-03'}] for r in batches)
    assert len(trace)==(4 if original else 5)
    assert page.locator('#detailWafer option').count()==1
    assert page.locator('#detailWafer').input_value()==target
    assert page.locator('#dTitle').inner_text()==target
    assert page.locator('#detailSelectionSummary').inner_text().startswith('선택 웨이퍼')


def test_explicit_period_query_still_scores_the_whole_selected_equipment(page):
    seed(page,129,False)
    page.evaluate("async()=>{document.getElementById('detailStart').value='2026-12-03';document.getElementById('detailEnd').value='2026-12-03';await loadDetailWafers();}")
    trace=page.evaluate('trace');batches=[r for r in trace if r['method']=='POST']
    assert len(batches)==3 and sum(len(r['body']['wafers']) for r in batches)==129
    assert all(r['body']['equipment']=='EQ_EXAMPLE_A' for r in batches)
    assert page.locator('#detailWafer option').count()==129
    assert len([r for r in trace if r['url'].startswith('/api/archive/')])==2


def test_new_click_cancels_previous_detail_and_keeps_the_latest_wafer(page):
    seed(page,2,True)
    page.evaluate("window.delayOld=true;window.oldJump=openWaferInDetail('W0000','2026-12-03',true);void 0")
    page.wait_for_function("trace.filter(r=>r.url.includes('/W0000/')).length===2")
    page.evaluate("openWaferInDetail('W0001','2026-12-03',true)")
    page.evaluate('oldJump')
    assert page.locator('#dTitle').inner_text()=='W0001'
    assert page.locator('#detailWafer').input_value()=='W0001'
    trace=page.evaluate('trace')
    assert len([r for r in trace if '/W0001/' in r['url']])==2
    assert all(r['aborted'] for r in trace if '/W0000/' in r['url'])


def test_point_equipment_overrides_the_unrelated_overview_equipment(page):
    seed(page,2,False)
    page.evaluate("openWaferInDetail('W0001','2026-12-03',false,null,'EQ_EXAMPLE_B')")
    trace=page.evaluate('trace')
    assert all('equipment=EQ_EXAMPLE_B' in r['url'] for r in trace if r['url'].startswith(('/api/history/range','/api/scatter/steps?')))
    assert page.evaluate('DETAIL_SELECTION.equipment')=='EQ_EXAMPLE_B'
    assert page.evaluate('overviewEquipment()')=='EQ_EXAMPLE_A'
    assert page.locator('#dTitle').inner_text()=='W0001'


def test_cancelling_a_period_query_does_not_leave_query_disabled_on_catalog_failure(page):
    seed(page,2,True)
    page.evaluate("document.getElementById('detailStart').value='2026-12-03';document.getElementById('detailEnd').value='2026-12-03';window.delayHistory=true;window.period=loadDetailWafers();void 0")
    page.wait_for_function("trace.some(r=>r.url.startsWith('/api/history/range'))")
    assert page.locator('#detailGo').is_disabled()
    page.evaluate("window.failCatalog=true;openWaferInDetail('W0001','2026-12-03',true)")
    page.evaluate('period')
    assert not page.locator('#detailGo').is_disabled()
    assert '목록 조회 실패' in page.locator('#detailSelectionSummary').inner_text()


def test_explicit_query_supersedes_a_jump_waiting_for_catalog(page):
    seed(page,129,True)
    page.evaluate("window.delayCatalogOnce=true;window.oldJump=openWaferInDetail('W0001','2026-12-03',true);void 0")
    page.wait_for_function("trace.some(r=>r.url.startsWith('/api/scatter/steps'))")
    page.evaluate("async()=>{document.getElementById('detailStart').value='2026-12-03';document.getElementById('detailEnd').value='2026-12-03';await loadDetailWafers();}")
    page.evaluate('oldJump')
    assert page.locator('#detailWafer option').count()==129
    history=[r for r in page.evaluate('trace') if r['url'].startswith('/api/history/range')]
    assert len(history)==1 and '&wid=' not in history[0]['url']
