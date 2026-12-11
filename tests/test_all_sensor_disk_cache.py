"""Measured statistics use bounded RAM; persistent DB tests were retired."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def page():
    harness=ROOT/'tests/check_full_analysis_ui.py';code=harness.read_text()
    prefix=code.split("setup = r'''")[0].replace('args = parser.parse_args()',"args = SimpleNamespace(firefox='')")
    scope={'__file__':str(harness),'SimpleNamespace':SimpleNamespace};exec(compile(prefix,str(harness),'exec'),scope)
    setup=next(n for n in ast.parse(code).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='setup' for t in n.targets))
    setup=ast.literal_eval(setup.value)
    html='''<!doctype html><style>.view{display:none}.view.active{display:block}body{font-family:sans-serif}</style>
<nav class="gnb"><button data-view="full-analysis"></button><button data-view="settings"></button></nav>
<div id="view-settings" class="view"></div><div id="view-overview" class="view"><div id="drillTrendChart"></div></div>
<div id="view-full-analysis" class="view active"><div id="fullAnalysisApp"></div></div>'''
    scripts=scope['helpers']+setup+'\n'+(ROOT/'src/app/static/full_analysis.js').read_text()
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page(viewport={'width':1500,'height':1100});page.set_default_timeout(12000)
        page.route('http://cache.test/**',lambda route:route.fulfill(content_type='text/html',body=html))
        page.goto('http://cache.test/');page.add_script_tag(content=scripts)
        page.evaluate('''()=>{
          window.diskErrors=[];window.addEventListener('unhandledrejection',e=>diskErrors.push(String(e.reason)));
          window.requestIdleCallback=fn=>setTimeout(fn,0);window.cancelIdleCallback=id=>clearTimeout(id);
          var baseFetch=window.fetch;window.fetch=async function(url,options){
            var result=await baseFetch(url,options);
            if(url!=='/api/scatter/step-times')return result;
            var selected=JSON.parse(options.body).summary_sensors;if(!selected)return result;
            var data=await result.json();data=JSON.parse(JSON.stringify(data));
            data.wafers.forEach(function(row){if(JSON.parse(options.body).summary_only){delete row.step_timing;delete row.cylinder_difference;}row.summary_sensors=selected.slice();['mean','min','std','count'].forEach(stat=>{Object.keys(row.sensor_metrics[stat]).forEach(name=>{if(!selected.includes(name))delete row.sensor_metrics[stat][name];});});Object.keys(row.peaks).forEach(name=>{if(!selected.includes(name))delete row.peaks[name];});});
            return {ok:true,json:async()=>data};
          };
        }''')
        try:yield page
        finally:browser.close()


def prepare_all(page):
    page.evaluate('''async()=>{
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;s.backgroundBudgetBytes=64*1024*1024;
      FullAnalysis.setSelection({analysis:{points:waferHistory}},'fixture');await FullAnalysis.init();
    }''')
    page.wait_for_function("FullAnalysis.state.backgroundQuery&&!FullAnalysis.state.backgroundQuery.active")
    assert page.evaluate("FullAnalysis.state.backgroundQuery.phase")=='complete'
    assert page.evaluate("FullAnalysis.state.backgroundQuery.prepared")==48


def test_adding_prepared_sensor_preserves_existing_graph_nodes(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    page.evaluate("window.originalGraph=document.querySelector('.fa-row[data-sensor=T_950] svg')")
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')===originalGraph&&originalGraph.isConnected")


def change_period_with_delayed_read(page):
    page.evaluate('''()=>{
      var sourceFetch=window.fetch;window.delayedSteps=null;window.delayNextSteps=true;
      window.fetch=async function(url,opts){
        if(url==='/api/scatter/step-times'&&delayNextSteps){delayNextSteps=false;return await new Promise(resolve=>delayedSteps=async fail=>resolve(fail?{ok:false,json:async()=>({detail:'fixture read failed'})}:await sourceFetch(url,opts)));}
        return sourceFetch(url,opts);
      };
      window.oldGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');window.oldOwners=Array.from(FullAnalysis.state.renderedRows.values());
      document.querySelector('.fa-from').value=local(Date.parse(waferHistory[0].ts)+120000);
      document.querySelector('.fa-query').click();
    }''')
    page.wait_for_function('delayedSteps!==null')


def test_period_query_releases_old_svg_and_data_before_loading_replacement(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    change_period_with_delayed_read(page)
    assert page.evaluate("!oldGraph.isConnected&&!document.querySelector('.fa-rows').dataset.previousResult")
    assert page.evaluate("oldOwners.every(row=>row.display===null&&row.pointMap.size===0&&row.segments.length===0)")
    page.evaluate('delayedSteps(false);void 0')
    page.wait_for_function("!FullAnalysis.state.host.hasAttribute('aria-busy')&&!FullAnalysis.state.pendingQuery")
    page.wait_for_selector('.fa-row .fa-point')
    assert page.evaluate("!oldGraph.isConnected&&!document.querySelector('.fa-rows').dataset.previousResult&&document.querySelector('.fa-rows').style.pointerEvents===''")


def test_failed_new_period_query_leaves_old_graph_released_and_retry_succeeds(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    change_period_with_delayed_read(page)
    page.evaluate('delayedSteps(true);void 0')
    page.wait_for_function("document.querySelector('.fa-status').textContent.includes('fixture read failed')")
    assert page.evaluate("!oldGraph.isConnected&&!document.querySelector('.fa-status').textContent.includes('이전 조회 결과')")
    assert page.locator('.fa-rows button:enabled').count()==0
    page.locator('.fa-query').click()
    page.wait_for_function("!FullAnalysis.state.host.hasAttribute('aria-busy')&&!FullAnalysis.state.pendingQuery")
    page.wait_for_selector('.fa-row .fa-point')
    assert page.evaluate('!oldGraph.isConnected')


def test_4000_uncached_sensor_uses_two_narrow_requests_and_preserves_graph(page):
    page.evaluate('''async()=>{
      var template=waferHistory[0],sample=rows[template.wafer_id];waferHistory=[];
      for(var i=0;i<4000;i++){var p=Object.assign({},template,{wafer_id:'cold-'+i});waferHistory.push(p);rows[p.wafer_id]=Object.assign({},sample,{wid:p.wafer_id});}
      window.requestIdleCallback=fn=>setTimeout(fn,60000);
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      FullAnalysis.setSelection({analysis:{points:waferHistory}},'fixture');await FullAnalysis.init();FullAnalysis.utils.cancelBackgroundQuery();
      window.oldColdGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');
      window.coldProbe={active:0,maximum:0,batches:[],start:performance.now()};var fetchOriginal=window.fetch;
      window.fetch=async function(url,options){
        if(url!=='/api/scatter/step-times')return fetchOriginal(url,options);
        var body=JSON.parse(options.body);coldProbe.batches.push(body);coldProbe.active++;coldProbe.maximum=Math.max(coldProbe.maximum,coldProbe.active);
        try{await new Promise(resolve=>setTimeout(resolve,20));return await fetchOriginal(url,options);}
        finally{coldProbe.active--;}
      };
    }''')
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    page.evaluate("oldColdGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');coldProbe.start=performance.now();")
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point', timeout=30000)
    result = page.evaluate('''()=>({requests:coldProbe.batches.length,maximum:coldProbe.maximum,
      sensor_only:coldProbe.batches.every(b=>b.summary_only===true&&b.summary_sensors.join()==='S_950'&&b.wafers.length<=256),
      elapsed_ms:performance.now()-coldProbe.start,
      kept_graph:document.querySelector('.fa-row[data-sensor=T_950] svg')===oldColdGraph&&oldColdGraph.isConnected,
      correct:waferHistory.every(p=>{var r=FullAnalysis.state.source._stepTimingRows[JSON.stringify([p.ts.slice(0,10),p.wafer_id])];return r.sensor_metrics.mean.S_950&&r.sensor_metrics.mean.T_950&&r.step_timing;})})''')
    assert result['requests'] <= 18 and result['maximum'] == 2, result
    assert result['sensor_only'] and result['kept_graph'] and result['correct'], result
    assert not page.evaluate('diskErrors')
    print('4000-wafer UNCACHED sensor, 20ms simulated API wait per batch:', result)


def test_foreground_sensor_pauses_and_then_resumes_background_preparation(page):
    prepare_all(page)
    page.evaluate('''()=>{
      var s=FullAnalysis.state,u=FullAnalysis.utils;u.cancelBackgroundQuery();s.source._warmScope='uncached-priority';Object.keys(s.source._stepTimingRows).forEach(function(k){u.storeSummary(s.source._stepTimingRows,k,u.projectCachedSummary(s.source._stepTimingRows[k],['T_950']),false);});
      window.priorityCalls=[];window.releasePriority=null;var original=window.fetch;
      window.fetch=async function(url,options){
        if(url!=='/api/scatter/step-times')return original(url,options);
        var body=JSON.parse(options.body);priorityCalls.push(body);
        if(body.summary_only)await new Promise(resolve=>releasePriority=resolve);
        return original(url,options);
      };
    }''')
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_function('releasePriority!==null')
    page.evaluate('''()=>{var s=FullAnalysis.state;FullAnalysis.utils.prefetchSummaries(waferHistory,s.source,s.model,new AbortController(),['T_950']);}''')
    page.wait_for_timeout(100)
    assert page.evaluate('priorityCalls.length===1&&priorityCalls[0].summary_only===true')
    page.evaluate('releasePriority();void 0')
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    page.wait_for_function('!FullAnalysis.state.backgroundQuery.active')
    assert page.evaluate('priorityCalls.some(b=>!b.summary_only)')
    assert not page.evaluate('diskErrors')


def test_sensor_only_fast_path_falls_back_when_base_timing_is_missing(page):
    prepare_all(page)
    page.evaluate('''()=>{
      var s=FullAnalysis.state,u=FullAnalysis.utils;u.cancelBackgroundQuery();s.source._warmScope='missing-base-metadata';Object.keys(s.source._stepTimingRows).forEach(function(k){u.storeSummary(s.source._stepTimingRows,k,u.projectCachedSummary(s.source._stepTimingRows[k],['T_950']),false);});
      window.incompleteWafer=waferHistory[0];var k=JSON.stringify([incompleteWafer.ts.slice(0,10),incompleteWafer.wafer_id]);delete s.source._stepTimingRows[k].step_timing;
      window.fallbackCalls=[];var original=window.fetch;window.fetch=async function(url,options){if(url==='/api/scatter/step-times')fallbackCalls.push(JSON.parse(options.body));return original(url,options);};
    }''')
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate('''()=>{
      var k=JSON.stringify([incompleteWafer.ts.slice(0,10),incompleteWafer.wafer_id]),row=FullAnalysis.state.source._stepTimingRows[k];
      return fallbackCalls.some(b=>!b.summary_only&&b.wafers.some(w=>w.wid===incompleteWafer.wafer_id))&&fallbackCalls.some(b=>b.summary_only)&&!!row.step_timing&&!!row.sensor_metrics.mean.S_950;
    }''')
    assert not page.evaluate('diskErrors')


def test_completed_prefetch_keeps_all_sensors_hot_without_disk_or_server_read_on_click(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    page.evaluate('''()=>{
      var s=FullAnalysis.state,u=FullAnalysis.utils;s.backgroundBudgetBytes=64*1024*1024;
      window.hotProbe={selectedReads:0,allReads:0},originalGet=IDBObjectStore.prototype.get;
      window.restoreHotProbe=()=>{IDBObjectStore.prototype.get=originalGet;};
      IDBObjectStore.prototype.get=function(){if(this.name==='rows'){var job=s.backgroundQuery;if(job&&job.phase==='selected')hotProbe.selectedReads++;else hotProbe.allReads++;}return originalGet.apply(this,arguments);};
      u.prefetchSummaries(waferHistory,s.source,s.model,new AbortController(),['T_950']);
    }''')
    page.wait_for_function('!FullAnalysis.state.backgroundQuery.active')
    assert page.evaluate('''()=>{var s=FullAnalysis.state;return hotProbe.selectedReads===0&&hotProbe.allReads===0&&Object.values(s.source._stepTimingRows).every(r=>!r.summary_sensors&&r.sensor_metrics.mean.S_950)&&FullAnalysis.utils.analysisMemory().summaryBytes<=s.backgroundBudgetBytes;}''')
    before = page.evaluate('({requests:requests.length,reads:hotProbe.allReads,metadata:metadataCalls})')
    page.evaluate("window.hotOriginalGraph=document.querySelector('.fa-row[data-sensor=T_950] svg')")
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate('({requests:requests.length,reads:hotProbe.allReads,metadata:metadataCalls})') == before
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')===hotOriginalGraph&&hotOriginalGraph.isConnected")
    page.evaluate('restoreHotProbe()')
    assert not page.evaluate('diskErrors')


def test_cold_sensor_addition_preserves_prepared_unselected_sensor(page):
    prepare_all(page)
    page.evaluate('''()=>{
      var s=FullAnalysis.state,u=FullAnalysis.utils;u.cancelBackgroundQuery();s.source._warmScope='cold-sensor-no-disk';
      waferHistory.forEach(function(p){var k=JSON.stringify([p.ts.slice(0,10),p.wafer_id]),r=s.source._stepTimingRows[k];
        u.storeSummary(s.source._stepTimingRows,k,u.projectCachedSummary(rows[p.wafer_id],['T_950','P_950']),false);
      });
      window.retainedGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');
    }''')
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate("waferHistory.every(p=>FullAnalysis.state.source._stepTimingRows[JSON.stringify([p.ts.slice(0,10),p.wafer_id])].summary_sensors.includes('P_950'))")
    before = page.evaluate('requests.length')
    page.locator('.fa-sensors input[value=P_950]').check()
    page.locator('.fa-row[data-sensor=P_950]').scroll_into_view_if_needed()
    page.wait_for_selector('.fa-row[data-sensor=P_950] .fa-point')
    assert page.evaluate('requests.length') == before
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')===retainedGraph")
