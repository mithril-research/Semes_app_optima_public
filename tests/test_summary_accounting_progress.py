"""Shared schemas count once; option progress follows completed requests."""
from tests.test_all_sensor_disk_cache import page


def test_shared_schema_accounting_replacement_limit_and_release(page):
    result=page.evaluate('''()=>{
      var s=FullAnalysis.state,u=FullAnalysis.utils,old=s.source,oldFG=s.summaryBudgetBytes,oldBG=s.backgroundBudgetBytes,cache={};s.source={_stepTimingRows:cache};
      try{
        var raw=rows[waferHistory[0].wafer_id];
        u.storeSummary(cache,'a',raw,false);var one=u.analysisMemory().summaryBytes,info=u.summaryFootprint(cache.a);
        u.storeSummary(cache,'b',raw,false);var two=u.analysisMemory().summaryBytes;
        var incremental=two-one===u.summaryFootprint(cache.b).bytes;
        u.storeSummary(cache,'a',cache.a,false);var stable=u.analysisMemory().summaryBytes===two;
        s.backgroundBudgetBytes=two;
        var rejected=!u.storeSummary(cache,'c',raw,true)&&!cache.c&&u.analysisMemory().summaryBytes===two;
        var identity=cache.b,larger=JSON.parse(JSON.stringify(raw));
        ['mean','min','std','count'].forEach(f=>{Object.keys(larger.sensor_metrics[f]).forEach(name=>larger.sensor_metrics[f][name]['6']=10);});Object.keys(larger.peaks).forEach(name=>larger.peaks[name]['6']=20);
        var failedReplacement=!u.storeSummary(cache,'b',larger,true)&&cache.b===identity&&u.analysisMemory().summaryBytes===two;
        s.summaryBudgetBytes=1;u.setSummaryScope(cache,[]);
        var released=Object.keys(cache).length===0&&u.analysisMemory().summaryBytes===0;
        return {incremental,stable,rejected,failedReplacement,released,sharedBytes:one-info.bytes};
      }finally{s.source=old;s.summaryBudgetBytes=oldFG;s.backgroundBudgetBytes=oldBG;}
    }''')
    assert result['sharedBytes']>0
    assert all(result[name] for name in ('incremental','stable','rejected','failedReplacement','released')),result


def prepare_pending_sensor(page, overlap=False):
    page.evaluate('''async()=>{
      var template=waferHistory[0],raw=rows[template.wafer_id];waferHistory=[];
      for(var i=0;i<160;i++){var p=Object.assign({},template,{wafer_id:'progress-'+i});waferHistory.push(p);rows[p.wafer_id]=Object.assign({},raw,{wid:p.wafer_id});}
      window.requestIdleCallback=fn=>setTimeout(fn,60000);window.cancelIdleCallback=id=>clearTimeout(id);
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      FullAnalysis.setSelection({analysis:{points:waferHistory}},'fixture');await FullAnalysis.init();FullAnalysis.utils.cancelBackgroundQuery();
      window.optionGates=[];var original=window.fetch;
      window.fetch=async function(url,opts){
        if(url!=='/api/scatter/step-times')return original(url,opts);
        return await new Promise(function(resolve,reject){
          function abort(){reject(new DOMException('aborted','AbortError'));}
          opts.signal.addEventListener('abort',abort,{once:true});
          optionGates.push({body:JSON.parse(opts.body),release:async function(fail){opts.signal.removeEventListener('abort',abort);if(opts.signal.aborted)return;resolve(fail?{ok:false,json:async()=>({detail:'progress fixture failed'})}:await original(url,opts));}});
        });
      };
    }''')
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    page.evaluate("window.progressOriginalGraph=document.querySelector('.fa-row[data-sensor=T_950] svg')")
    if overlap:
        page.evaluate('FullAnalysis.state.display.reference=FullAnalysis.state.display.current.slice();FullAnalysis.state.display.useRef=true')
    page.locator('.fa-sensors input[value=S_950]').check()
    page.wait_for_function('optionGates.length===2')


def test_added_sensor_progress_uses_completed_batches_and_preserves_graph(page):
    prepare_pending_sensor(page)
    assert page.locator('.fa-progress').is_visible()
    assert page.locator('.fa-query-progress').evaluate('(bar)=>bar.value')==0
    assert page.locator('.fa-progress-label').inner_text()=='조회 중'
    page.evaluate('optionGates[0].release(false);void 0')
    page.wait_for_function("document.querySelector('.fa-query-progress').value===40&&optionGates.length===3")
    assert page.locator('.fa-progress-label').inner_text()=='조회 중'
    # Complete a later, smaller request before the earlier parallel one.
    page.evaluate('optionGates[2].release(false);void 0')
    page.wait_for_function("document.querySelector('.fa-query-progress').value===60")
    page.evaluate('optionGates[1].release(false);void 0')
    page.wait_for_selector('.fa-row[data-sensor=S_950] .fa-point')
    assert page.locator('.fa-query-progress').evaluate('(bar)=>bar.value')==100
    assert page.locator('.fa-progress-label').inner_text()=='조회 완료'
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')===progressOriginalGraph")


def test_added_sensor_failure_hides_incomplete_progress(page):
    prepare_pending_sensor(page)
    page.evaluate('optionGates[0].release(true);void 0')
    page.wait_for_function("document.querySelector('.fa-status').textContent.includes('progress fixture failed')")
    assert page.locator('.fa-progress').is_hidden()
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')===progressOriginalGraph")


def test_canceling_added_sensor_cannot_finish_an_old_progress_bar(page):
    prepare_pending_sensor(page)
    page.locator('.fa-sensors input[value=S_950]').uncheck()
    page.wait_for_function('FullAnalysis.state.optionQuery===null')
    assert page.locator('.fa-progress').is_hidden()
    page.evaluate('optionGates.forEach(g=>g.release(false));void 0')
    assert page.locator('.fa-progress').is_hidden()
    assert page.locator('.fa-row[data-sensor=S_950]').count()==0


def test_merging_new_sensor_reuses_existing_numeric_column_without_changing_values(page):
    result=page.evaluate('''()=>{
      var u=FullAnalysis.utils,raw=rows[waferHistory[0].wafer_id],first=u.compactSummaryRow(u.projectCachedSummary(raw,['T_950']));
      var mixed=Object.assign({},first,{sensor_metrics:{},peaks:Object.assign({},first.peaks,{P_950:raw.peaks.P_950})});
      ['mean','min','std','count'].forEach(f=>mixed.sensor_metrics[f]=Object.assign({},first.sensor_metrics[f],{P_950:raw.sensor_metrics[f].P_950}));
      var expected=JSON.stringify(mixed),packed=u.compactSummaryRow(mixed),before=packed.sensor_metrics.mean.P_950['1'];
      raw.sensor_metrics.mean.P_950['1']+=100;
      return {same:expected===JSON.stringify(packed),reused:packed.sensor_metrics.mean.T_950===first.sensor_metrics.mean.T_950,isolated:packed.sensor_metrics.mean.P_950['1']===before};
    }''')
    assert all(result.values()),result


def test_overlapping_reference_uses_unique_wafer_count_for_progress(page):
    prepare_pending_sensor(page, overlap=True)
    assert page.locator('.fa-progress-label').inner_text()=='조회 중'
    page.locator('.fa-sensors input[value=S_950]').uncheck()
    assert page.locator('.fa-progress').is_hidden()
