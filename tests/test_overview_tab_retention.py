"""Run real exported page code through tab navigation and delayed queries."""
import datetime as dt
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright
from src.app.export_html import build_export_html

STATIC=Path(__file__).resolve().parents[1]/'src/app/static'


@pytest.fixture
def page(tmp_path):
    wafers=[]
    for i in range(36):
        stamp=dt.datetime(2026,10,1)+dt.timedelta(days=i)
        ratio=.4+i*.04
        components={name:dict(available=True,scaling_applied=True,normalized_ratio=ratio,ratio=ratio) for name in ['tcn','step_time','cylinder']}
        wafers.append(dict(wafer_id='EXAMPLE_A*'+str(i),equipment='EXAMPLE_A',date=stamp.date().isoformat(),ts=stamp.isoformat(),chamber='dsv1' if i%2 else 'dsv2',recipe='R',ratio=ratio,score_components=components,verdict='NG' if ratio>=1 else 'OK'))
    wafers.extend([dict(row,wafer_id=row['wafer_id'].replace('EXAMPLE_A','EXAMPLE_B'),equipment='EXAMPLE_B',recipe='R_B',chamber='dsv3') for row in list(wafers)])
    cfg=dict(model_id='fixture',equipment='EXAMPLE_A',now='2026-11-20T12:00:00',sensors=['S1'],recon_sensors=['S1'],recipes=['R'],status={'model_ready':True},rule={'mode':'raw','bands':{'warn':2,'crit':3}})
    artifact=tmp_path/'overview.html'
    artifact.write_text(build_export_html((STATIC/'index.html').read_text(),wafers,{},cfg,STATIC))
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page(viewport={'width':1400,'height':1000});page.set_default_timeout(8000)
            page.goto(artifact.as_uri())
            page.evaluate('''async()=>{
              switchView('overview');
              document.getElementById('startDate').value='2026-10-01';document.getElementById('endDate').value='2026-11-15';
              await queryOverviewPeriod();
              window.retentionCalls=[];window.retentionFetch=window.fetch;
              window.fetch=function(url,opts){retentionCalls.push(String(url));return retentionFetch(url,opts);};
            }''')
            yield page
        finally:browser.close()


def select_all(page):
    page.evaluate("Object.keys(CHK_CH).forEach(k=>CHK_CH[k]=true);Object.keys(CHK_RC).forEach(k=>CHK_RC[k]=true);renderChecks();onCheckChange();")


def test_finished_overview_and_graph_dom_survive_every_menu(page):
    select_all(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('#drawScatterBtn').click();page.wait_for_selector('#drill.open .sc-scroll')
    page.evaluate('''()=>{
      window.retainedOV=OV;window.retainedQuery=OVERVIEW_APPLIED_QUERY;
      window.retainedFilters=JSON.stringify([CHK_CH,CHK_RC]);window.retainedPlot=document.querySelector('#drill .sc-scroll');
      retainedPlot.scrollLeft=120;window.retainedScroll=retainedPlot.scrollLeft;window.retainedCalls=retentionCalls.filter(u=>u.startsWith('/api/scatter?')).length;
    }''')
    for menu in ['settings','manual','search','detail','full-analysis','equipment-dashboard']:
        # Some exports omit the dashboard; the other five menus exercise real initializers.
        if not page.locator('#view-'+menu).count():continue
        page.evaluate('(menu)=>switchView(menu)',menu)
        page.locator('.gnb [data-view=overview]').click()
        page.wait_for_function("document.getElementById('view-overview').classList.contains('active')")
        assert page.evaluate('OV===retainedOV&&OVERVIEW_APPLIED_QUERY===retainedQuery&&JSON.stringify([CHK_CH,CHK_RC])===retainedFilters')
        assert page.evaluate("document.querySelector('#drill .sc-scroll')===retainedPlot&&document.getElementById('drill').classList.contains('open')")
        page.wait_for_function('retainedPlot.scrollLeft===retainedScroll')
    assert page.evaluate("retentionCalls.filter(u=>u.startsWith('/api/scatter?')).length===retainedCalls")


def test_query_finishes_in_other_tab_without_requery_or_losing_options(page):
    page.evaluate('''()=>{
      window.releaseOverview=null;window.overviewReleases=[];window.fetch=async function(url,opts){
        retentionCalls.push(String(url));var response=await retentionFetch(url,opts);
        if(String(url).startsWith('/api/overview?'))await new Promise(resolve=>{overviewReleases.push(resolve);releaseOverview=()=>overviewReleases.splice(0).forEach(fn=>fn());});
        return response;
      };
    }''')
    select_all(page);page.wait_for_function('releaseOverview!==null')
    page.locator('.gnb [data-view=settings]').click()
    page.evaluate('releaseOverview();void 0')
    page.wait_for_function('OVERVIEW_DEFERRED_RENDER!==null')
    assert page.evaluate('OV===null&&OVERVIEW_OPTIONS_READY&&Object.values(CHK_CH).every(Boolean)')
    page.locator('.gnb [data-view=overview]').click()
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    assert page.evaluate("retentionCalls.filter(u=>u.startsWith('/api/overview?')).length===Object.values(CHK_CH).filter(Boolean).length")
    assert page.locator('#lanes .wtbucket').count()>0
    assert page.evaluate('OVERVIEW_DEFERRED_RENDER===null')


def test_explicit_reset_discards_deferred_old_results(page):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('.gnb [data-view=settings]').click()
    page.evaluate("deferOverviewRender(OV,OVERVIEW_APPLIED_QUERY,window._overviewSelectionSeq,true,'');invalidateOverviewQuery(true)")
    assert page.evaluate('OVERVIEW_DEFERRED_RENDER===null&&OV===null&&!OVERVIEW_QUERY_READY')
    page.locator('.gnb [data-view=overview]').click()
    assert page.locator('#drill.open').count()==0
    assert page.evaluate('OV===null')


def test_late_cache_verification_after_tab_roundtrip_keeps_last_result(page):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.evaluate('''async()=>{
      window.releaseRevision=null;window.overviewCacheRevision=()=>new Promise(resolve=>releaseRevision=resolve);
      OVERVIEW_CARD_STORES.base.revision='old';OVERVIEW_CARD_STORES.base.checking=false;
      await fetchOverviewChamberParts(overviewQueryKey());window.retainedOV=OV;window.retainedQuery=OVERVIEW_APPLIED_QUERY;
    }''')
    page.locator('.gnb [data-view=settings]').click()
    page.locator('.gnb [data-view=overview]').click()
    page.evaluate("releaseRevision('changed');void 0")
    page.wait_for_function('OVERVIEW_CARD_STORES.base===null')
    assert page.evaluate('OV===retainedOV&&OVERVIEW_QUERY_READY&&OVERVIEW_APPLIED_QUERY===retainedQuery&&!OVERVIEW_AUTO_PENDING')


def test_inspection_completion_does_not_requery_when_live_update_is_off(page):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.evaluate('''async()=>{
      window.retainedOV=OV;window.retainedQuery=OVERVIEW_APPLIED_QUERY;
      window.baseStatus=statusJSON;window.statusJSON=function(url){if(url.startsWith('/api/progress'))return Promise.resolve({active:false,bg:{active:false}});return baseStatus(url);};
      LIVE_UPDATE=false;OVPROG={equipment:overviewEquipment(),active:true};
      window.retainedCalls=retentionCalls.filter(u=>u.startsWith('/api/overview?')).length;
      await pollProgress();
    }''')
    assert page.evaluate("OV===retainedOV&&OVERVIEW_APPLIED_QUERY===retainedQuery&&retentionCalls.filter(u=>u.startsWith('/api/overview?')).length===retainedCalls")


@pytest.mark.parametrize('cancel',[False,True])
def test_scatter_finishing_in_hidden_tab_is_retained_without_second_query(page,cancel):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.evaluate("window.releaseScatter=null;warmOverviewChambers=function(){};window.fetch=async function(url,opts){retentionCalls.push(String(url));var response=await retentionFetch(url,opts);if(String(url).startsWith('/api/scatter?'))await new Promise(resolve=>releaseScatter=resolve);return response;};")
    page.locator('#drawScatterBtn').click();page.wait_for_function('releaseScatter!==null')
    page.locator('.gnb [data-view=settings]').click()
    page.evaluate('releaseScatter();void 0')
    page.wait_for_function('OVERVIEW_DEFERRED_DRILL!==null')
    if cancel:page.evaluate('closeDrill()')
    page.locator('.gnb [data-view=overview]').click()
    if cancel:
        assert page.locator('#drill.open').count()==0
    else:
        page.wait_for_selector('#drill.open .sc-scroll')
        assert page.locator('#drill .sc-scroll').first.evaluate('el=>el.clientWidth>0')
    assert page.evaluate("retentionCalls.filter(u=>u.startsWith('/api/scatter?')).length")==1
    assert page.evaluate('OVERVIEW_DEFERRED_DRILL===null')


@pytest.fixture
def favorites_page(page):
    page.evaluate("document.body.insertAdjacentHTML('beforeend','<div class=view id=view-equipment-dashboard></div>');document.querySelector('.gnb').insertAdjacentHTML('afterbegin','<div id=equipmentFavorites></div>');")
    page.add_style_tag(content=(STATIC/'equipment_dashboard.css').read_text())
    page.add_script_tag(content="""
      var favoritesFetch=window.fetch;warmOverviewChambers=function(){};
      var favoritesRegistry={slots:[{id:'EXAMPLE_A',name:'설비 A',favorite:true},{id:'EXAMPLE_B',name:'설비 B',favorite:true},null,null,null,null,null,null,null],default_equipment:'EXAMPLE_A'};
      window.fetch=function(url,opts){
        if(url==='/api/equipment-dashboard')return Promise.resolve({ok:true,json:async()=>JSON.parse(JSON.stringify(favoritesRegistry))});
        if(url==='/api/equipment-models')return Promise.resolve({ok:true,json:async()=>({models:[],equipments:[]})});
        var parsed=new URL(String(url),'http://fixture'),eq=parsed.searchParams.get('equipment');
        if(parsed.pathname==='/api/overview/options')return Promise.resolve({ok:true,json:async()=>({model_id:'fixture',chambers:eq==='EXAMPLE_B'?['dsv3']:['dsv1','dsv2'],recipes:eq==='EXAMPLE_B'?['R_B']:['R']})});
        if((eq==='EXAMPLE_A'||eq==='EXAMPLE_B')&&(parsed.pathname==='/api/overview'||parsed.pathname==='/api/scatter')){
          parsed.searchParams.set('recipes',eq==='EXAMPLE_B'?'R_B':'R');
          if(!parsed.searchParams.get('chambers'))parsed.searchParams.set('chambers',eq==='EXAMPLE_B'?'dsv3':'dsv1,dsv2');
          url=parsed.pathname+'?'+parsed.searchParams.toString();
        }
        return favoritesFetch(url,opts);
      };
    """)
    page.add_script_tag(content=(STATIC/'equipment_dashboard.js').read_text())
    page.evaluate('EquipmentDashboard.ready')
    page.evaluate("async()=>{await EquipmentDashboard.open('EXAMPLE_A');await queryOverviewPeriod();}")
    return page


def test_same_equipment_favorite_resumes_exact_dom_without_new_data_calls(favorites_page):
    page=favorites_page;select_all(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('#drawScatterBtn').click();page.wait_for_selector('#drill.open .sc-scroll')
    page.evaluate("window.favoriteOV=OV;window.favoriteDrill=document.getElementById('drill');window.favoriteOptions=JSON.stringify([CHK_CH,CHK_RC]);window.favoriteQuery=OVERVIEW_APPLIED_QUERY;window.favoriteCalls=retentionCalls.filter(u=>(u.startsWith('/api/overview?')&&!u.includes('range=1h'))||u.startsWith('/api/scatter?')).length")
    page.locator('.gnb [data-view=settings]').click()
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_A]').click()
    page.wait_for_function("document.getElementById('view-overview').classList.contains('active')")
    assert page.evaluate("OV===favoriteOV&&document.getElementById('drill')===favoriteDrill&&JSON.stringify([CHK_CH,CHK_RC])===favoriteOptions&&OVERVIEW_APPLIED_QUERY===favoriteQuery")
    assert page.evaluate("retentionCalls.filter(u=>(u.startsWith('/api/overview?')&&!u.includes('range=1h'))||u.startsWith('/api/scatter?')).length===favoriteCalls")


def test_favorites_a_b_a_restore_each_equipment_view_and_graph(favorites_page):
    page=favorites_page;select_all(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('#drawScatterBtn').click();page.wait_for_selector('#drill.open .sc-scroll')
    page.locator('#drill .sc-ymax').first.fill('5');page.locator('#drill .sc-ymax').first.press('Enter')
    page.evaluate("window.favoriteA={drill:document.getElementById('drill'),query:OVERVIEW_APPLIED_QUERY,filters:JSON.stringify([CHK_CH,CHK_RC]),dates:[document.getElementById('startDate').value,document.getElementById('endDate').value]};document.querySelector('#drill .sc-scroll').scrollLeft=80;favoriteA.scroll=document.querySelector('#drill .sc-scroll').scrollLeft;")
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_B]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_B'")
    assert page.locator('#drill.open').count()==0
    page.locator('#startDate').fill('2026-10-05');page.locator('#endDate').fill('2026-11-01')
    page.locator('#overviewPeriodQuery').click();page.wait_for_function('OVERVIEW_OPTIONS_READY')
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    assert page.evaluate("Object.keys(CHK_CH).join()==='dsv3'&&Object.keys(CHK_RC).join()==='R_B'")
    page.locator('#drawScatterBtn').click();page.wait_for_selector('#drill.open .sc-scroll')
    page.evaluate("window.favoriteB={drill:document.getElementById('drill'),query:OVERVIEW_APPLIED_QUERY,filters:JSON.stringify([CHK_CH,CHK_RC])};window.favoriteCalls=retentionCalls.filter(u=>(u.startsWith('/api/overview?')&&!u.includes('range=1h'))||u.startsWith('/api/scatter?')).length")
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_A]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_A'&&OVERVIEW_APPLIED_QUERY===favoriteA.query&&document.getElementById('drill')===favoriteA.drill")
    assert page.evaluate("JSON.stringify([CHK_CH,CHK_RC])===favoriteA.filters&&document.getElementById('drill').classList.contains('open')")
    assert page.evaluate("[document.getElementById('startDate').value,document.getElementById('endDate').value].join()===favoriteA.dates.join()")
    page.wait_for_function("document.querySelector('#drill .sc-scroll').scrollLeft===favoriteA.scroll")
    assert page.locator('#drill .sc-ymax').first.input_value()=='5'
    assert page.evaluate("document.getElementById('drillTrendChart')._data.points.every(p=>p.equipment==='EXAMPLE_A')")
    page.locator('#drill .sc-ymax').first.fill('6');page.locator('#drill .sc-ymax').first.press('Enter')
    assert page.locator('#drill .sc-ymax').first.input_value()=='6'
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_B]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_B'&&OVERVIEW_APPLIED_QUERY===favoriteB.query&&document.getElementById('drill')===favoriteB.drill")
    assert page.evaluate("JSON.stringify([CHK_CH,CHK_RC])===favoriteB.filters&&document.getElementById('drill').classList.contains('open')")
    assert page.locator('#drill .sc-ymax').first.input_value()=='3'
    assert page.locator('#startDate').input_value()=='2026-10-05' and page.locator('#endDate').input_value()=='2026-11-01'
    assert page.evaluate("document.getElementById('drillTrendChart')._data.points.every(p=>p.equipment==='EXAMPLE_B')")
    assert page.evaluate("retentionCalls.filter(u=>(u.startsWith('/api/overview?')&&!u.includes('range=1h'))||u.startsWith('/api/scatter?')).length===favoriteCalls")


def test_saved_equipment_model_change_and_registry_removal_drop_its_view(favorites_page):
    page=favorites_page;select_all(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_B]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_B'")
    assert page.evaluate("OVERVIEW_EQUIPMENT_VIEWS.has('EXAMPLE_A')")
    page.evaluate("forgetOverviewEquipment('EXAMPLE_A')")
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_A]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_A'")
    assert page.evaluate('OV===null&&!OVERVIEW_QUERY_READY')
    page.locator('.ed-favorite-link[data-equipment=EXAMPLE_B]').click()
    page.wait_for_function("overviewEquipment()==='EXAMPLE_B'")
    assert page.evaluate("OVERVIEW_EQUIPMENT_VIEWS.has('EXAMPLE_A')")
    page.evaluate("favoritesRegistry.slots[0]=null;favoritesRegistry.default_equipment='EXAMPLE_B';EquipmentDashboard.refresh();void 0")
    page.wait_for_function("!OVERVIEW_EQUIPMENT_VIEWS.has('EXAMPLE_A')")
