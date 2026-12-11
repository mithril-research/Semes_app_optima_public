"""Persist real Overview card/plot state; restore in a fresh browser with no result reads."""
import json
from pathlib import Path
from urllib.parse import urlparse, unquote
from tests.test_overview_tab_retention import page, select_all, STATIC
from src.app.overview_sessions import OverviewViewStore

BOOT = r"""
window.SEMES_OFFLINE_EXPORT=false;
var restartBaseFetch=window.fetch;
window.restartCalls=[];warmOverviewChambers=function(){};
window.fetch=async function(url,opts){
 var path=String(url);restartCalls.push(path);opts=opts||{};
 if(path.startsWith('/api/overview/sessions')){
   var reply=await window.sessionRequest(path,opts.method||'GET',opts.body||'');
   return {ok:reply.status<400,status:reply.status,json:async()=>reply.body};
 }
 if(path==='/api/equipment-dashboard')return {ok:true,json:async()=>({slots:[{id:'EXAMPLE_A',name:'설비 A',favorite:true},{id:'EXAMPLE_B',name:'설비 B',favorite:true},null,null,null,null,null,null,null],default_equipment:'EXAMPLE_A'})};
 if(path==='/api/equipment-models')return {ok:true,json:async()=>({models:[],equipments:[]})};
 var parsed=new URL(path,'http://fixture'),eq=parsed.searchParams.get('equipment');
 if(parsed.pathname==='/api/overview/options')return {ok:true,json:async()=>({model_id:'fixture',chambers:eq==='EXAMPLE_B'?['dsv3']:['dsv1','dsv2'],recipes:eq==='EXAMPLE_B'?['R_B']:['R']})};
 if((eq==='EXAMPLE_A'||eq==='EXAMPLE_B')&&(parsed.pathname==='/api/overview'||parsed.pathname==='/api/scatter')){
   parsed.searchParams.set('recipes',eq==='EXAMPLE_B'?'R_B':'R');
   if(!parsed.searchParams.get('chambers'))parsed.searchParams.set('chambers',eq==='EXAMPLE_B'?'dsv3':'dsv1,dsv2');
   url=parsed.pathname+'?'+parsed.searchParams.toString();
 }
 if(window.restartNoModel&&parsed.pathname==='/api/status')return {ok:true,json:async()=>({model_ready:false})};
 return restartBaseFetch(url,opts);
};
document.body.insertAdjacentHTML('beforeend','<div class=view id=view-equipment-dashboard></div>');
document.querySelector('.gnb').insertAdjacentHTML('afterbegin','<div id=equipmentFavorites></div>');
switchView('equipment-dashboard');
"""


def test_fresh_browser_restores_nondefault_equipment_cards_plots_and_options_without_requery(page, tmp_path):
    artifact=Path(unquote(urlparse(page.url).path))
    store_dir=tmp_path/'persistent_views'
    calls=[]
    def dispatch(url, method, body):
        calls.append((url, method))
        # A new store instance for every request proves that memory is not required.
        store=OverviewViewStore(store_dir)
        path=url.removeprefix('/api/overview/sessions').strip('/')
        parts=path.split('/') if path else []
        data=json.loads(body) if body else {}
        if 'schema_version' in data:data['schema']=data.pop('schema_version')
        if not parts:
            if method=='DELETE':store.clear();reply={'saved':True}
            else:reply=store.metadata({'EXAMPLE_A','EXAMPLE_B'})
        elif method=='PUT':reply=store.save(parts[0],data)
        elif parts[-1]=='layout':reply=store.save(parts[0],data,full=False)
        elif parts[-1]=='active':store.active(parts[0]);reply={'saved':True}
        elif method=='DELETE':store.delete(parts[0]);reply={'saved':True}
        else:
            reply=store.load(parts[0])
            if reply is None:return {'status':404,'body':{}}
        return {'status':200,'body':reply}
    code=BOOT+'\n'+(STATIC/'overview_persistence.js').read_text()+'\n'+(STATIC/'equipment_dashboard.js').read_text()
    html=artifact.read_text();html=html.replace('</body>','<script>'+code+'</script></body>');artifact.write_text(html)
    page.expose_function('sessionRequest',dispatch)
    page.reload();page.evaluate('EquipmentDashboard.ready')
    page.evaluate("async()=>{await EquipmentDashboard.open('EXAMPLE_B');document.getElementById('startDate').value='2026-10-01';document.getElementById('endDate').value='2026-11-15';await queryOverviewPeriod();}")
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('#drawScatterBtn').click();page.wait_for_selector('#drill.open .sc-scroll')
    page.locator('#drill .sc-scale').first.select_option('60m')
    page.locator('#drill .sc-ymax').first.fill('4');page.locator('#drill .sc-ymax').first.dispatch_event('change')
    page.evaluate("document.querySelector('#drill .sc-scroll').scrollLeft=120")
    page.evaluate('OverviewPersistence.flush()')
    expected=page.evaluate("({options:JSON.stringify([CHK_CH,CHK_RC]),query:OVERVIEW_APPLIED_QUERY,lanes:document.getElementById('lanes').textContent,points:document.getElementById('drillTrendChart')._data.points.length,scroll:document.querySelector('#drill .sc-scroll').scrollLeft})")
    assert expected['scroll']>0
    page.evaluate('OVERVIEW_VIEW_BUDGET=1')
    page.evaluate("EquipmentDashboard.open('EXAMPLE_A')")
    page.wait_for_function("!OVERVIEW_EQUIPMENT_VIEWS.has('EXAMPLE_B')")
    before_restore=page.evaluate("restartCalls.filter(u=>u.startsWith('/api/overview?')||u.startsWith('/api/scatter?')).length")
    page.evaluate("EquipmentDashboard.open('EXAMPLE_B')")
    page.wait_for_selector('#drill.open .sc-scroll')
    assert page.evaluate('OVERVIEW_APPLIED_QUERY')==expected['query']
    assert page.evaluate("document.getElementById('drillTrendChart')._data.points.length")==expected['points']
    assert page.evaluate("restartCalls.filter(u=>u.startsWith('/api/overview?')||u.startsWith('/api/scatter?')).length")==before_restore
    assert OverviewViewStore(store_dir).load('EXAMPLE_B')['data']['scatter']['points']
    browser=page.context.browser
    fresh=browser.new_context(viewport={'width':1400,'height':1000})
    page.close()  # New browser profile: no localStorage, no retained JS/DOM.
    new=fresh.new_page();new.add_init_script('window.restartNoModel=true');new.set_default_timeout(10000);new.expose_function('sessionRequest',dispatch)
    try:
        new.goto(artifact.as_uri());new.evaluate('EquipmentDashboard.ready')
        assert new.locator('#view-equipment-dashboard').evaluate("el=>el.classList.contains('active')")
        assert new.locator('#drill.open .sc-scroll').count()==0
        assert not new.evaluate("restartCalls.includes('/api/overview/sessions/EXAMPLE_B')")
        new.evaluate('EquipmentDashboard.openCurrent()')
        new.wait_for_selector('#drill.open .sc-scroll')
        assert new.evaluate('overviewEquipment()')=='EXAMPLE_B'
        assert new.evaluate('JSON.stringify([CHK_CH,CHK_RC])')==expected['options']
        assert new.evaluate('OVERVIEW_APPLIED_QUERY')==expected['query']
        assert new.locator('#lanes').text_content()==expected['lanes']
        assert new.evaluate("document.getElementById('drillTrendChart')._data.points.length")==expected['points']
        assert new.locator('#drill .sc-ymax').first.input_value()=='4'
        assert new.locator('#drill .sc-scale').first.input_value()=='60m'
        new.evaluate('checkModel()');assert new.locator('#drill.open .sc-scroll').count()>0
        new.wait_for_function('(x)=>document.querySelector("#drill .sc-scroll").scrollLeft===x',arg=expected['scroll'])
        assert new.evaluate("restartCalls.filter(u=>u.startsWith('/api/overview?')).length") == 2
        assert not new.evaluate("restartCalls.filter(u=>u.startsWith('/api/scatter?')||u.startsWith('/api/scatter/steps')||u.startsWith('/api/scatter/step-times'))")
        # A user-requested refresh still reads new data.
        new.evaluate('queryOverviewPeriod()');select_all(new)
        new.wait_for_function("restartCalls.some(u=>u.startsWith('/api/overview?'))")
        new.evaluate('OverviewPersistence.flush()')
        new.evaluate('OverviewPersistence.clear()')
        assert OverviewViewStore(store_dir).load('EXAMPLE_B') is None
    finally:fresh.close()


def test_clear_waits_for_pending_save_and_cannot_resurrect_old_result(page):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.evaluate("()=>{window.SEMES_OFFLINE_EXPORT=false;window.persistMethods=[];window.releasePersist=null;window.fetch=async function(url,opts){persistMethods.push(opts.method);if(opts.method==='PUT')await new Promise(r=>releasePersist=r);return {ok:true,json:async()=>({saved:true})};};}")
    page.add_script_tag(content=(STATIC/'overview_persistence.js').read_text())
    page.evaluate("OverviewPersistence.saveData('EXAMPLE_A');void 0")
    page.wait_for_function('releasePersist!==null')
    page.evaluate('OverviewPersistence.clear();void 0')
    assert page.evaluate('persistMethods')==['PUT']
    page.evaluate('releasePersist();void 0')
    page.wait_for_function("persistMethods.includes('DELETE')")
    assert page.evaluate('persistMethods')==['PUT','DELETE']



def test_stale_saved_response_is_not_installed_after_new_query(page):
    # Exercise the real persistence module's acceptance guard, not a fake loader.
    page.evaluate("""()=>{
      window.SEMES_OFFLINE_EXPORT=false;
      window.guardFetch=window.fetch;window.releaseSnapshot=null;window.acceptSaved=true;
      window.fetch=async function(url,opts){
        if(String(url)==='/api/overview/sessions/GUARD_EQ'){
          await new Promise(resolve=>releaseSnapshot=resolve);
          return {ok:true,json:async()=>({schema:1,data_id:'old',layout:{state:{ready:true}},data:{overview:{hour:{total:1}}}})};
        }
        return guardFetch(url,opts);
      };
    }""")
    page.add_script_tag(content=(STATIC/'overview_persistence.js').read_text())
    page.evaluate("()=>{window.pendingSnapshot=OverviewPersistence.load('GUARD_EQ',()=>acceptSaved);}")
    page.wait_for_function('!!releaseSnapshot');page.evaluate('acceptSaved=false;releaseSnapshot();pendingSnapshot')
    assert not page.evaluate("OVERVIEW_EQUIPMENT_VIEWS.has('GUARD_EQ')")
    page.evaluate("()=>{window.pendingSnapshot=OverviewPersistence.load('GUARD_EQ',()=>true);}")
    page.wait_for_function('!!releaseSnapshot');page.evaluate('releaseSnapshot();pendingSnapshot')
    assert page.evaluate("OVERVIEW_EQUIPMENT_VIEWS.has('GUARD_EQ')")
