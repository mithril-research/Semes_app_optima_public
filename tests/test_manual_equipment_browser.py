"""The manual equipment picker scopes requests and cannot display late results for another tool."""
from pathlib import Path
from playwright.sync_api import sync_playwright


def test_manual_equipment_folders_recipes_progress_and_parallel_results():
    source=Path('src/app/static/index.html').read_text()
    js=source[source.index('var MT_EQUIPMENT_LOADED='):source.index('function mtRender(list)')]
    markup=source[source.index('<div class="view" id="view-manual">'):source.index('</div><!-- /view-manual -->')]+ '</div>'
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(markup)
        page.add_script_tag(content=r'''
var calls=[],pending={},holdScan=false,releaseScan=null,lastRendered=[],alerts=[];
window.alert=message=>alerts.push(message);window.overviewEquipment=()=>'OVERVIEW_OTHER';window.esc=s=>String(s);window.progETA=()=>'';
window.mtRender=list=>{lastRendered=list;};window.inspectEmptyMessage=()=> '검사할 파일이 없습니다.';
window.fetch=async function(url,opts){
 opts=opts||{};var body=JSON.parse(opts.body||'{}');calls.push({url:url,body:body});
 var data={};
 if(url==='/api/equipment-dashboard')data={slots:[{id:'A',name:'설비 A'},{id:'B',name:'설비 B'}],default_equipment:'A'};
 else if(url.startsWith('/api/scan-recipes')){
  var eq=new URL(url,'http://localhost').searchParams.get('equipment');
  if(holdScan){holdScan=false;await new Promise(resolve=>releaseScan=resolve);}
  data={recipes:[{recipe:'R_'+eq,count:1}],total:1};
 }else if(url.startsWith('/api/progress'))data={active:true,done:1,total:2,phase:new URL(url,'http://localhost').searchParams.get('equipment')};
 else if(url==='/api/inspect')return new Promise(resolve=>pending[body.equipment]=resolve);
 return {ok:true,json:async()=>data};
};
window.inspectionRequest=opts=>fetch('/api/inspect',opts);
window.finishInspection=function(eq){pending[eq]({ok:true,json:async()=>({n:1,results:[{wafer_id:eq+'*result',equipment:eq}]})});};
''')
        page.add_script_tag(content=js)
        page.evaluate('mtLoadEquipments()')
        select=page.get_by_label('개별 검사 설비 선택')
        assert select.locator('option').all_text_contents()==['A · 설비 A','B · 설비 B']
        assert select.input_value()=='A'
        page.evaluate('mtScanRecipes()')
        assert page.locator('#mtRecipeChecks input').input_value()=='R_A'
        assert page.evaluate('calls[calls.length-1].url').endswith('equipment=A')
        select.select_option('B')
        assert page.locator('#mtRecipeChecks input').count()==0
        page.locator('#mtFolder').fill('/custom/B');page.locator('#mtFolder').dispatch_event('change')
        page.evaluate('void mtInspect()')
        assert page.evaluate('!!pending.B'),page.evaluate('({calls:calls,alerts:alerts,info:document.getElementById("mtInfo").textContent,equipment:mtEquipment(),running:Array.from(MT_RUNNING)})')
        assert page.evaluate("calls.filter(c=>c.url==='/api/inspect').at(-1).body")=={'equipment':'B','folder':'/custom/B'}
        assert page.locator('#mtInspectBtn').is_disabled()
        page.evaluate('void mtInspect()')
        assert page.evaluate("calls.filter(c=>c.url==='/api/inspect').length")==1
        select.select_option('A')
        assert page.locator('#mtFolder').input_value()==''
        assert page.locator('#mtInspectBtn').is_enabled()
        page.evaluate('void mtInspect()');page.wait_for_function('!!pending.A')
        assert page.evaluate("calls.filter(c=>c.url==='/api/inspect').at(-1).body")=={'equipment':'A'}
        select.select_option('B');page.evaluate("finishInspection('A')")
        page.wait_for_function("!MT_RUNNING.has('A')")
        assert page.evaluate('lastRendered')==[]
        assert page.locator('#mtInspectBtn').is_disabled()
        assert '검사 중' in page.locator('#mtInfo').inner_text()
        page.evaluate("finishInspection('B')");page.wait_for_function("!MT_RUNNING.has('B')")
        assert page.evaluate('lastRendered[0].equipment')=='B'
        select.select_option('A')
        assert page.evaluate('lastRendered[0].equipment')=='A'
        assert page.locator('#mtInspectBtn').is_enabled()
        # A late scan must not replace B's recipe choices.
        page.evaluate('holdScan=true;void mtScanRecipes()');page.wait_for_function('!!releaseScan')
        select.select_option('B');page.evaluate('mtScanRecipes()');page.evaluate('releaseScan()')
        page.wait_for_timeout(100)
        assert page.locator('#mtRecipeChecks input').input_value()=='R_B'
        assert page.locator('#mtFolder').input_value()=='/custom/B'
        assert page.evaluate("calls.filter(c=>c.url.startsWith('/api/progress')).every(c=>!c.url.includes('OVERVIEW_OTHER'))")
        assert not errors and not page.evaluate('alerts.length')
        browser.close()
