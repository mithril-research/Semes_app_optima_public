"""Cold sensor options load only missing statistics without disturbing existing charts."""
from tests.test_all_sensor_disk_cache import page


def prepare_cold(page):
    page.evaluate('''async()=>{
      window.requestIdleCallback=function(callback){idleTasks.set(++idleId,callback);return idleId;};window.cancelIdleCallback=id=>idleTasks.delete(id);
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      FullAnalysis.setSelection({analysis:{points:waferHistory}},'fixture');await FullAnalysis.init();
    }''')
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    page.evaluate('''()=>{window.savedGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');window.savedRow=Array.from(FullAnalysis.state.renderedRows.values())[0];window.savedSource=FullAnalysis.state.source;window.savedBackground=FullAnalysis.state.backgroundQuery;window.savedController=FullAnalysis.state.controller;window.savedCounts={requests:requests.length,revision:revisionCalls,metadata:metadataCalls};}''')


def hold_first_option(page):
    page.evaluate('''()=>{var original=window.fetch;window.releaseOption=null;window.holdOption=true;window.optionBodies=[];
      window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'){optionBodies.push(JSON.parse(opts.body));if(holdOption){holdOption=false;return await new Promise(resolve=>releaseOption=async fail=>resolve(fail?{ok:false,json:async()=>({detail:'option failure'})}:await original(url,opts)));}}return original(url,opts);};}''')


def assert_prior_graph(page):
    assert page.evaluate("savedGraph.isConnected&&document.querySelector('.fa-row[data-sensor=T_950] svg')===savedGraph")
    assert page.evaluate("savedRow.display!==null&&savedRow.pointMap.size>0&&FullAnalysis.state.source===savedSource")
    assert page.evaluate("FullAnalysis.state.backgroundQuery===savedBackground&&savedBackground.active&&!savedController.signal.aborted")
    assert page.evaluate("revisionCalls===savedCounts.revision&&metadataCalls===savedCounts.metadata")


def test_cold_sensor_requests_only_added_sensor_and_keeps_existing_svg_live(page):
    prepare_cold(page);hold_first_option(page)
    page.locator('.fa-sensors input[value=S_950]').check();page.wait_for_function('releaseOption!==null')
    assert_prior_graph(page)
    assert not page.evaluate("FullAnalysis.state.host.hasAttribute('aria-busy')")
    assert page.locator('.fa-row[data-sensor=T_950] .fa-y-apply').is_enabled()
    assert page.evaluate('optionBodies[0].summary_sensors')==['S_950']
    page.evaluate('releaseOption(false);void 0');page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert_prior_graph(page)
    assert page.evaluate('requests.length')==page.evaluate('savedCounts.requests')+1
    assert page.evaluate("Array.from(FullAnalysis.state.renderedRows.values()).find(row=>row.sensor==='T_950')===savedRow")


def test_rapid_additions_ignore_late_prior_option_response(page):
    prepare_cold(page);hold_first_option(page)
    page.locator('.fa-sensors input[value=S_950]').check();page.wait_for_function('releaseOption!==null')
    page.locator('.fa-sensors input[value=P_950]').check();page.locator('.fa-row[data-sensor=P_950]').scroll_into_view_if_needed();page.wait_for_selector('.fa-row[data-sensor=P_950] .fa-point')
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point');assert_prior_graph(page)
    assert page.evaluate('optionBodies.map(b=>b.summary_sensors)')==[['S_950'],['S_950','P_950']]
    page.evaluate("window.currentMean=FullAnalysis.state.source._stepTimingRows[Object.keys(FullAnalysis.state.source._stepTimingRows)[0]].sensor_metrics.mean.S_950")
    page.evaluate('releaseOption(false);void 0');page.wait_for_timeout(100)
    assert_prior_graph(page)
    assert page.evaluate("FullAnalysis.state.source._stepTimingRows[Object.keys(FullAnalysis.state.source._stepTimingRows)[0]].sensor_metrics.mean.S_950===currentMean")


def test_option_failure_and_removal_do_not_reset_previous_chart(page):
    prepare_cold(page);hold_first_option(page)
    page.locator('.fa-sensors input[value=S_950]').check();page.wait_for_function('releaseOption!==null')
    page.evaluate('releaseOption(true);void 0');page.wait_for_function("document.querySelector('.fa-status').textContent.includes('option failure')")
    assert_prior_graph(page)
    page.locator('.fa-sensors input[value=S_950]').uncheck();assert_prior_graph(page)
    page.locator('.fa-sensors input[value=S_950]').check();page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point');assert_prior_graph(page)


def test_sensor_removal_cancels_inflight_addition_without_resurrecting_it(page):
    prepare_cold(page);hold_first_option(page)
    page.locator('.fa-sensors input[value=S_950]').check();page.wait_for_function('releaseOption!==null')
    page.locator('.fa-sensors input[value=S_950]').uncheck();page.evaluate('releaseOption(false);void 0');page.wait_for_timeout(100)
    assert page.locator('.fa-row[data-sensor=S_950]').count()==0
    assert page.evaluate('FullAnalysis.state.optionQuery===null')
    assert_prior_graph(page)


def test_ranked_existing_graph_keeps_scope_when_a_regular_sensor_is_added(page):
    prepare_cold(page)
    page.evaluate('''()=>{FullAnalysis.state.detailTargets=[{equipment:'EQ_A',chamber:'dsv1',sensor:'T_950',phase:['supply','가압','#2563eb'],outliers:new Set()}];document.querySelector('.fa-stat[data-stat=mean]').click();}''')
    page.wait_for_selector('.fa-row[data-sensor=T_950][data-equipment=EQ_A] .fa-point')
    page.evaluate("window.rankedSvg=document.querySelector('.fa-row[data-sensor=T_950][data-equipment=EQ_A] svg')")
    page.locator('.fa-sensors input[value=S_950]').check()
    page.locator('.fa-row[data-sensor=S_950]').scroll_into_view_if_needed();page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.evaluate("rankedSvg.isConnected&&document.querySelector('.fa-row[data-sensor=T_950][data-equipment=EQ_A] svg')===rankedSvg")
    assert page.evaluate('FullAnalysis.state.detailTargets.length')==1
    assert page.locator('.fa-row[data-sensor=T_950]').count()==1


def test_new_difference_option_only_requests_the_difference_and_keeps_sensor_svg(page):
    prepare_cold(page)
    page.locator('.fa-difference-left').select_option('T_950');page.locator('.fa-difference-right').select_option('P_950')
    page.evaluate("document.querySelector('.fa-difference-form').requestSubmit()")
    page.locator('.fa-row[data-sensor^=__difference__]').scroll_into_view_if_needed();page.wait_for_selector('.fa-row[data-sensor^=__difference__] .fa-point')
    assert_prior_graph(page)
    assert page.evaluate('requests.length')==page.evaluate('savedCounts.requests')
    assert page.evaluate('differenceRequests.length')==1
    assert page.evaluate('differenceRequests[0].pairs')==[['T_950','P_950']]
