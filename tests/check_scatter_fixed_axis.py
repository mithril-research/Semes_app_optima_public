"""Browser regression for pinned scatter axes, redraws and range coordinates."""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
import time

parser = argparse.ArgumentParser()
parser.add_argument('--firefox', required=True)
args = parser.parse_args()
source = (Path(__file__).resolve().parents[1] / 'src/app/static/index.html').read_text()
js = source[source.index("var INTEGRATED_SCORE_MODE="):source.index('var SC_SENSOR_VIEW_STATE=')]
js += source[source.index('function scatterFixedYAxis('):source.index('function recipeStepEnds(')]
js += source[source.index('function curationPointIncluded('):source.index('function closeDrill(')]
js += source[source.index('var CHAMBER_COLORS='):source.index('function color(d)')]
js += source[source.index('function sensorChamberDash('):source.index('function peakMovingAverageStroke(')]
js += source[source.index('var OVERVIEW_CHAMBER_CACHE='):source.index('function overviewIsActive(')]
setup = r'''
var CHK_CH={dsv1:true,dsv2:true,dsv3:true,dsv4:true,dsv5:true,dsv6:true},legendChanges=0;function renderChecks(){}function onCheckChange(){legendChanges++;}
var browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));
var checks=0,opened=[],INTEGRATED_SCORE_MODE='original',SC_RULE=null,SC_TRC='__all__',SC_RECIPES=[];
var SC_SCALE_KEYS=['10m','30m','60m','6h','12h','day'],SC_SENSOR_VIEW_STATE={};
function ok(v,m){checks++;if(!v)throw Error(m);}function flr2(x){return Math.floor(x*100)/100;}
function esc(v){return String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');}
function scMountSteps(){return false;}function clearTrendAnalysis(){}function trendAnalysisLoaded(){return {};}
function syncTrendAnalysis(){}function setBands(){}function refreshAfterRuleChange(){}
var fullSelections=[],fullSelectionClears=0;var fullRefs=[],fullRefClears=0,views=[];window.FullAnalysis={setSelection:(selection,model)=>{fullSelections.push({selection:selection,model:model});return true;},clearSelection:()=>fullSelectionClears++,saveRef:(period,model)=>fullRefs.push({period:period,model:model}),clearRef:()=>fullRefClears++};function switchView(view){views.push(view);}
window.FullAnalysis.renderOverviewPreview=function(host,selection,source){fullSelections.push({selection:selection,model:source.model_id});host.textContent='군집 이탈 상위 3개';var detail=document.createElement('button');detail.className='phase-preview-detail';detail.textContent='상세분석';detail.onclick=function(){window.FullAnalysis.setSelection(selection,source.model_id);switchView('full-analysis');};host.appendChild(detail);return Promise.resolve();};window.FullAnalysis.cancelOverviewPreview=function(host){host._cancelled=true;};
function scScaleLoad(){return '10m';}function scScaleSave(){}function scRecipeShapeIndex(){return 0;}
var includeFirstFixture=true;function dispFirstOn(){return includeFirstFixture;}function integratedTooltip(){return '';}
function scatterScoreText(p){return Number(p.ratio).toFixed(2);}
function mountTrendToggle(){}function mountCurationSupply(){}
function scSensorProcessOrder(names){return names.sort();}
function scSensorGroup(name){return name[0]==='T'?'temperature':'pressure';}
function scSensorColors(){return {T_test:'#ea580c',P_test:'#2563eb'};}
function openWaferInDetail(wid){opened.push(wid);}
function scoreRegionTime(value){return value;}function sensorTrendEquipment(){return 'fixture';}
var nativeFetch=window.fetch,removedScoreRequests=0,removedCatalogRequests=0;
window.fetch=async function(url,opts){
 if(url==='/api/sensors'){removedCatalogRequests++;return {ok:true,json:async()=>({recon_sensors:['T_test','P_test']})};}
 if(url==='/api/scatter/sensors-max'){removedScoreRequests++;return {ok:true,json:async()=>({wafers:[]})};}
 return nativeFetch(url,opts);
};
function calibrated(c){c.scaling_applied=true;c.raw_ratio=c.ratio;c.normalized_ratio=c.ratio;return c;}
function pause(){return new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}
async function waitFor(fn){for(var i=0;i<120;i++){if(fn())return;await new Promise(r=>setTimeout(r,25));}throw Error('timeout '+fn+' errors='+JSON.stringify(browserErrors)+' step='+JSON.stringify({open:document.querySelector('[data-score-mode=step_time]').open,html:document.querySelector('[data-score-mode=step_time]').innerHTML.slice(0,400)}));}
function state(box){return Array.from(box.querySelectorAll('.sc-scroll')).map(scroll=>{
 var axis=scroll.parentElement.querySelector('.sc-fixed-y-axis'),rect=axis.getBoundingClientRect();
 return {scroll:scroll,axis:axis,left:rect.left,top:rect.top,ticks:Array.from(axis.querySelectorAll('text')).map(t=>t.textContent).join('|')};
});}
(async function(){
 var box=document.getElementById('drillTrendChart'),data={model_id:'fixture',rule:{mode:'raw',bands:{warn:2,crit:3}},_sensorSelection:{temperature:['T_900'],pressure:['P_900']},points:[]};
 for(var i=0;i<60;i++)data.points.push({wafer_id:'wafer'+i,ts:new Date(Date.UTC(2026,0,1,i)).toISOString(),ratio:.5+(i%4)*.4,score:1,band:'ok',chamber:'dsv1',recipe:'A'});
 data.points.forEach(p=>p.score_components={tcn:calibrated({available:true,ratio:p.ratio})});
 drawScatter(box,data,{scaleMin:'10m'});
 await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===1);
 ok(box.querySelector('.sc-scroll svg').viewBox.baseVal.height===240,'default Overview scatter height restored to 240');
 var before=state(box),main=before[0].scroll,svg=main.querySelector('svg');
 ok(before.length===1&&!box.querySelector('.sensor-scatter-parts,.sensor-options,.sensor-ymax,.sensor-score-point'),'only model scatter remains without temperature or pressure score sections');
 ok(removedScoreRequests===0&&removedCatalogRequests===0,'Overview no longer requests sensor catalogs or individual sensor anomaly scores');
 ok(before.every(s=>s.scroll.scrollWidth>s.scroll.clientWidth+500),'fixture overflows horizontally');
 var dot=svg.querySelector('.sc-wafer-marker[data-point-index="1"] path'),dotBefore=dot.getBoundingClientRect().left;
 ok(main.parentElement.classList.contains('sc-plot-shell')&&!svg.querySelector('.sc-fixed-y-axis'),'fixed axis is outside the scrolling plot SVG');
 main.scrollLeft=500;
 ok(state(box).every((entry,i)=>Math.abs(entry.left-before[i].left)<1),'axis remains fixed immediately after scrolling before any scroll event or animation frame');
 await pause();
 var after=state(box);
 after.forEach((s,i)=>{ok(Math.abs(s.left-before[i].left)<1,'Y axis stays visible while scrolling');ok(Math.abs(s.top-before[i].top)<1,'tick vertical positions unchanged');ok(s.ticks===before[i].ticks,'tick values unchanged');ok(Math.abs(s.scroll.scrollLeft-500)<1,'scatter scrolling remains synchronized');});
 function axisBackgroundCoversLeft(s){var background=s.axis.querySelector('.sc-fixed-y-background'),rect=background.getBoundingClientRect(),edge=s.scroll.getBoundingClientRect().left+s.scroll.clientLeft;return rect.left<=edge&&rect.right>=edge+45;}
 ok(after.every(axisBackgroundCoversLeft),'all fixed-axis backgrounds cover left padding through the scroll viewport edge');
 [0,37.5,1100,2400,500].forEach(function(offset){main.scrollLeft=offset;ok(Math.abs(state(box)[0].left-before[0].left)<1,'rapid scroll does not move the fixed Y-axis layer');});await pause();

 var backgroundRight=after[0].axis.querySelector('.sc-fixed-y-background').getBoundingClientRect().right,axisLabelRight=after[0].axis.querySelector('text').getBoundingClientRect().right;
 ok(axisLabelRight<=backgroundRight,'extending left background keeps original labels covered');
 var originalPadding=main.style.paddingLeft;main.style.paddingLeft='13.5px';main.scrollLeft=501;await pause();
 ok(axisBackgroundCoversLeft(state(box)[0]),'background also covers fractional left padding after scroll');main.style.paddingLeft=originalPadding;main.scrollLeft=500;await pause();
 dot=svg.querySelector('.sc-wafer-marker[data-point-index="1"] path');ok(!!dot&&Math.abs(dot.getBoundingClientRect().left-dotBefore+500)<1,'wafer points continue moving horizontally after viewport marker refresh');
 dot.parentNode.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened[0]==='wafer1','point still opens wafer detail');
 var hit=svg.querySelector('rect[fill-opacity=".06"]');
 function clickRange(x){var p=svg.createSVGPoint();p.x=x;p.y=svg.viewBox.baseVal.height-15;p=p.matrixTransform(svg.getScreenCTM());hit.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:p.x,clientY:p.y}));}
 clickRange(650);clickRange(850);
 var saved=box._modelPanels.integrated.chart._curationRangeSelection.ranges[0],W=svg.viewBox.baseVal.width;
 ok(Math.abs(saved[0]-(650-50)/(W-70))<.00001&&Math.abs(saved[1]-(850-50)/(W-70))<.00001,'range selection retains original SVG coordinates after scrolling');
 var selection=box._modelPanels.integrated.chart._curationRangeSelection;
 var closeBox=svg.querySelector('.scatter-range-remove'),closeRect=closeBox.getBoundingClientRect();ok(document.elementFromPoint(closeRect.x+closeRect.width/2,closeRect.y+closeRect.height/2).closest('.scatter-range-remove')===closeBox,'box close is clickable above the selection shading');
 function choosePick(mode){box.querySelector('.scatter-pick-mode[data-pick-mode="'+mode+'"]').click();}
 ok(!box.querySelector('select.scatter-pick-mode')&&box.querySelectorAll('button.scatter-pick-mode').length===2,'selection target uses two buttons instead of a dropdown');
 ok(box.querySelector('[data-pick-mode="analysis"]').getAttribute('aria-pressed')==='true','analysis selection button starts pressed');
 ok(!box.querySelector('.scatter-range-analyze,.scatter-drag-result')&&!box.textContent.includes('이상 웨이퍼 분석'),'wafer analysis button and result container are removed');
 choosePick('reference');
 ok(box.querySelector('[data-pick-mode="reference"]').getAttribute('aria-pressed')==='true'&&box.querySelector('[data-pick-mode="analysis"]').getAttribute('aria-pressed')==='false','reference button switches active state exclusively');
 ok(getComputedStyle(box.querySelector('[data-pick-mode="reference"]')).backgroundColor==='rgb(124, 58, 237)'&&getComputedStyle(box.querySelector('[data-pick-mode="analysis"]')).backgroundColor!=='rgb(124, 58, 237)','reference selection visibly turns purple while analysis is inactive');
 var markers=Array.from(svg.querySelectorAll('g[onclick] path'));
 function markerX(index){return 50+(W-70)*(.02+index/(data.points.length-1))/1.04;}
 choosePick('analysis');ok(getComputedStyle(box.querySelector('[data-pick-mode="analysis"]')).backgroundColor==='rgb(43, 127, 196)','analysis selection visibly turns blue');box.querySelector('.scatter-range-list button').click();clickRange(markerX(8));clickRange(markerX(10));choosePick('reference');
 clickRange(markerX(2));clickRange(markerX(4));
 ok(selection.referencePeriod.points.length===3,'two X-axis clicks select inclusive reference wafer interval');
 ok(selection.ranges.length===1,'reference picking preserves analysis ranges');
 ok(!!svg.querySelector('.scatter-reference-shade'),'reference interval highlighted on integrated scatter');
 ok(fullRefs.length===1&&fullRefs[0].period.points.length===3&&fullRefs[0].model==='fixture','Overview selection publishes actual period as full-analysis REF');
 box.querySelector('.scatter-range-list button').click();
 ok(!!selection.referencePeriod&&!selection.ranges.length&&box.querySelector('.scatter-full-analysis').disabled,'reference-only selection disables phase analysis');
 ok(!box.querySelector('.scatter-drag-result'),'reference-only selection cannot create retired wafer analysis results');
 choosePick('analysis');clickRange(markerX(8));clickRange(markerX(10));choosePick('reference');
 ok(!box.querySelector('.scatter-full-analysis').disabled,'adding an analysis range enables phase analysis');

 var keptAnalysisRanges=JSON.stringify(selection.ranges);
 ok(svg.querySelector('.scatter-reference-remove').getAttribute('aria-label')==='기준 구간 삭제','reference box has its own accessible close button');
 ok(svg.querySelector('.scatter-reference-remove rect').getAttribute('y')===svg.querySelector('.scatter-range-remove rect').getAttribute('y'),'reference close aligns with the top analysis close button');
 svg.querySelector('.scatter-reference-remove').dispatchEvent(new MouseEvent('click',{bubbles:true}));
 ok(!selection.referenceRange&&!selection.referencePeriod&&!svg.querySelector('.scatter-reference-shade,.scatter-reference-remove'),'reference close removes saved reference and its box');
 ok(JSON.stringify(selection.ranges)===keptAnalysisRanges&&fullRefClears===1,'reference close preserves analysis ranges and clears shared reference');
 clickRange(markerX(8));clickRange(markerX(10));
 var referenceClose=svg.querySelector('.scatter-reference-remove rect'),analysisClose=svg.querySelector('.scatter-range-remove rect');
 ok(referenceClose.getAttribute('y')===analysisClose.getAttribute('y')&&Math.abs(Number(referenceClose.getAttribute('x'))-Number(analysisClose.getAttribute('x')))>=14,'overlapping reference and analysis boxes keep separate close buttons on the top edge');
 svg.querySelector('.scatter-reference-remove').dispatchEvent(new KeyboardEvent('keydown',{key:' ',bubbles:true}));
 ok(!selection.referencePeriod&&JSON.stringify(selection.ranges)===keptAnalysisRanges&&fullRefClears===2,'reference close supports keyboard without deleting analysis');
 clickRange(markerX(2));clickRange(markerX(4));

 box.querySelector('.scatter-full-analysis').click();ok(views.length===0&&!box.querySelector('.scatter-phase-preview').hidden,'process phase analysis shows preview below integrated scatter without navigating');
 ok(box.querySelector('.scatter-full-analysis').getAttribute('aria-pressed')==='true'&&getComputedStyle(box.querySelector('.scatter-full-analysis')).backgroundColor==='rgb(15, 118, 110)','phase analysis button immediately changes to its active color');
 var toggleRanges=JSON.stringify(selection.ranges),toggleReference=selection.referencePeriod;
 box.querySelector('.scatter-full-analysis').click();ok(box.querySelector('.scatter-phase-preview').hidden&&!selection.previewRequested&&box.querySelector('.scatter-full-analysis').getAttribute('aria-pressed')==='false','second phase analysis click hides preview and resets button');
 ok(JSON.stringify(selection.ranges)===toggleRanges&&selection.referencePeriod===toggleReference,'hiding phase analysis preserves both range selections');
 box.querySelector('.scatter-full-analysis').click();ok(!box.querySelector('.scatter-phase-preview').hidden&&selection.previewRequested,'third phase analysis click shows preview again');

 ok(box.querySelector('.sc-plot-shell').nextElementSibling===box.querySelector('.scatter-phase-preview'),'preview sits directly below integrated scatter');
 box.querySelector('.phase-preview-detail').click();ok(views[0]==='full-analysis','only detail analysis button opens the phase analysis tab');
 var exportedSelection=fullSelections[fullSelections.length-1];ok(exportedSelection.model==='fixture'&&exportedSelection.selection.analysis.points.length>0,'full-analysis transition transfers selected analysis wafers');ok(exportedSelection.selection.reference.points.map(p=>p.wafer_id).join()===selection.referencePeriod.points.map(p=>p.wafer_id).join(),'full-analysis transition transfers exact comparison wafers together');

 ok(exportedSelection.selection.analysis.timeSegments.length===1,'direct transfer includes the selected range boundaries');
 choosePick('analysis');clickRange(markerX(20));clickRange(markerX(22));box.querySelector('.scatter-full-analysis').click();
 var multiTransfer=fullSelections[fullSelections.length-1].selection.analysis;ok(multiTransfer.timeSegments.length===2&&multiTransfer.points.length>exportedSelection.selection.analysis.points.length,'multiple range boundaries transfer with exact selected wafers');
 var firstRange=JSON.stringify(selection.ranges[0]),referenceBeforeDelete=selection.referencePeriod;
 ok(svg.querySelectorAll('.scatter-range-remove').length===2,'each selected analysis box has its own close button');
 svg.querySelectorAll('.scatter-range-remove')[1].dispatchEvent(new MouseEvent('click',{bubbles:true}));
 ok(selection.ranges.length===1&&JSON.stringify(selection.ranges[0])===firstRange,'box close deletes only its own analysis range');
 ok(selection.referencePeriod===referenceBeforeDelete&&!!svg.querySelector('.scatter-reference-shade'),'box close preserves reference selection');
 ok(box.querySelector('.scatter-phase-preview').hidden&&!box.querySelector('.scatter-drag-result'),'box close clears stale phase preview without retired analysis results');
 ok(box.querySelector('.scatter-full-analysis').getAttribute('aria-pressed')==='false'&&getComputedStyle(box.querySelector('.scatter-full-analysis')).backgroundColor!=='rgb(15, 118, 110)','changing ranges resets phase analysis active color');
 choosePick('analysis');clickRange(markerX(20));clickRange(markerX(22));
 svg.querySelectorAll('.scatter-range-remove')[1].dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
 ok(selection.ranges.length===1&&svg.querySelectorAll('.scatter-range-remove').length===1,'keyboard close removes range and repaints boxes');choosePick('reference');
 var referenceStart=selection.referencePeriod.from;
 var retainedReference=selection.referencePeriod;selection.referencePeriod=null;box.querySelector('.scatter-full-analysis').click();ok(!fullSelections[fullSelections.length-1].selection.reference,'full analysis accepts an analysis range without REF');selection.referencePeriod=retainedReference;

 ok(!box.querySelector('.sc-ymax').disabled&&box.querySelector('.sc-ymax').value==='3','score Y maximum defaults to three and is editable');
 var yControl=box.querySelector('.sc-ymax');yControl.value='7.5';yControl.dispatchEvent(new Event('change'));await pause();
 ok(state(box)[0].ticks.split('|').includes('7.5'),'decimal Y maximum updates tick domain');
 yControl=box.querySelector('.sc-ymax');yControl.value='0';yControl.dispatchEvent(new Event('change'));
 ok(box.querySelector('.sc-yerror').textContent.includes('0보다')&&state(box)[0].ticks.split('|').includes('7.5'),'invalid maximum preserves current axis');
 drawScatter(box,data,box._opts);await pause();ok(box.querySelector('.sc-ymax').value==='7.5','manual score maximum survives parent redraw');
 ok(box.querySelector('.scatter-full-analysis').getAttribute('aria-pressed')==='true','phase preview active color survives axis redraw');
 ok(box.querySelector('[data-pick-mode="reference"]').getAttribute('aria-pressed')==='true','active selection target survives redraw');
 choosePick('analysis');box._modelPanels.integrated.chart._rangeControl.dispatchEvent(new CustomEvent('scatter-reference-pick'));
 ok(box.querySelector('[data-pick-mode="reference"]').getAttribute('aria-pressed')==='true'&&document.activeElement===box.querySelector('[data-pick-mode="reference"]'),'reference selection shortcut activates and focuses the reference button');
 box.querySelector('.sc-yauto').click();await pause();ok(box.querySelector('.sc-ymax').value==='3','default reset restores three');
 box._ymax=7;drawScatter(box,data,box._opts);
 await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===1);await pause();
 ok(state(box)[0].ticks.split('|').includes('3'),'default maximum ignores obsolete state');
 ok(box.querySelector('.sc-scroll').scrollLeft>400,'redraw restores horizontal position');
 var normal=state(box);normal[0].scroll.scrollLeft=900;await pause();state(box).forEach((s,i)=>ok(Math.abs(s.left-normal[i].left)<1,'redrawn axes stay pinned'));
 box.querySelector('.sc-size').click();await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===1);await pause();
 ok(state(box).every(s=>s.scroll.scrollWidth<=s.scroll.clientWidth+2),'compact scatter keeps responsive width');
 ok(state(box)[0].ticks.split('|').includes('3'),'compact mode retains default Y maximum');
 ok(box.querySelector('.sc-scroll svg').viewBox.baseVal.height===130,'compact Overview scatter height restored to 130');


 var integrated=box._modelPanels.integrated.chart;integrated._scatterExpanded=true;
 data.points.forEach(function(p){p.score_components={tcn:calibrated({available:true,ratio:p.ratio}),step_time:calibrated({available:true,ratio:1.4}),cylinder:calibrated({available:true,ratio:5.6})};});
 drawScatter(box,data,box._opts);await pause();
 function panel(mode){return box.querySelector('.scatter-model-panel[data-score-mode="'+mode+'"]');}
 function chart(mode){return box._modelPanels[mode].chart;}
 function shownScore(mode){var el=chart(mode).querySelector('.sc-scroll g[onclick] title');if(!el)throw Error('missing points '+mode+' '+chart(mode).textContent.slice(0,400)+' '+JSON.stringify(data.points[0]));return el.textContent;}
 function shownTCNMatches(){var marker=chart('tcn').querySelector('.sc-wafer-marker');return !!marker&&shownScore('tcn').includes('이상점수 '+Number(data.points[Number(marker.dataset.pointIndex)].ratio).toFixed(2));}
 ok(box.querySelectorAll('.scatter-model-panel').length===4,'four scatter choices');
 ok(shownScore('integrated').includes('이상점수 5.60'),'integrated displays maximum model score');
 panel('step_time').querySelector('summary').click();await waitFor(()=>chart('step_time').querySelector('.sc-scroll'));await pause();
 ok(panel('integrated').open&&panel('step_time').open,'multiple panels remain expanded together');
 ok(shownScore('step_time').includes('이상점수 1.40'),'step-time displays its own score');
 ok(chart('step_time').querySelector('.sc-thr').disabled,'component threshold is fixed');
 var scroll=chart('step_time').querySelector('.sc-scroll'),axis=scroll.parentElement.querySelector('.sc-fixed-y-axis'),left=axis.getBoundingClientRect().left;
 scroll.scrollLeft=600;await pause();ok(Math.abs(axis.getBoundingClientRect().left-left)<1,'component axis pinned');
 panel('cylinder').querySelector('summary').click();panel('tcn').querySelector('summary').click();await pause();
 ok(Array.from(box.querySelectorAll('.scatter-model-panel')).every(p=>p.open),'all four panels expand at once');
 var cylinderY=chart('cylinder').querySelector('.sc-ymax');cylinderY.value='7';cylinderY.dispatchEvent(new Event('change'));await pause();
 ok(chart('cylinder').querySelector('.sc-ymax').value==='7'&&chart('tcn').querySelector('.sc-ymax').value==='3','model maximum changes independently');
 var raisedMarker=chart('cylinder').querySelector('.sc-scroll g[onclick] path').getBBox();ok(raisedMarker.y+raisedMarker.height/2>26,'raising cap reveals actual model score height');
 var comparisonScrollBefore=box._sharedScatter.scrollRatio;
 box.querySelector('.scatter-compare-open').click();await pause();
 var dialog=document.querySelector('.scatter-comparison-dialog');
 ok(dialog&&dialog.getAttribute('role')==='dialog','comparison opens full-screen dialog');
 ok(dialog.querySelectorAll('.scatter-comparison-card').length===4,'all selected scatters displayed together');
 ok(Array.from(dialog.querySelectorAll('.scatter-comparison-card')).every(card=>{var r=card.getBoundingClientRect();return r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth;}),'all four cards fit viewport without vertical scrolling');
 ok(!dialog.querySelector('.scatter-range-analyze')&&!dialog.querySelector('.sensor-scatter-parts')&&!dialog.querySelector('.sc-size'),'comparison shows plots without analysis and sensor control clutter');
 ok(dialog.querySelectorAll('.sc-fixed-y-axis').length===4,'comparison retains each fixed score axis');
 ok(Array.from(dialog.querySelector('.scatter-comparison-card[data-score-mode="cylinder"] .sc-fixed-y-axis').querySelectorAll('text')).some(t=>t.textContent==='7'),'comparison inherits model manual Y maximum');
 ok(Array.from(dialog.querySelectorAll('.sc-scroll')).every(el=>el.scrollWidth<=el.clientWidth+2),'comparison fits complete time range horizontally');
 ok(Array.from(dialog.querySelectorAll('.scatter-comparison-card')).every(card=>{var chart=card.lastElementChild;return chart.scrollHeight<=chart.clientHeight+2;}),'each plot fits available card height');
 var comparePicks=dialog.querySelectorAll('.scatter-comparison-picks input');
 comparePicks[2].click();comparePicks[3].click();await pause();
 ok(dialog.querySelectorAll('.scatter-comparison-card').length===2,'comparison selection can be narrowed without changing main selection');
 dialog.style.right='auto';dialog.style.bottom='auto';dialog.style.width='720px';dialog.style.height='480px';await new Promise(r=>setTimeout(r,100));await pause();
 ok(Array.from(dialog.querySelectorAll('.sc-scroll')).every(el=>el.scrollWidth<=el.clientWidth+2),'resized comparison continues fitting plots to screen');
 dialog.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));
 ok(!document.querySelector('.scatter-comparison-dialog'),'escape closes comparison');
 ok(Array.from(box.querySelectorAll('.scatter-model-panel')).every(p=>p.open)&&box._sharedScatter.scrollRatio===comparisonScrollBefore,'closing comparison retains main panel and scroll state');

 chart('cylinder').querySelector('.sc-yauto').click();await pause();
 ok(chart('integrated').querySelectorAll('.scatter-full-analysis').length===1&&!chart('integrated').querySelector('.scatter-range-analyze'),'integrated scatter keeps phase analysis only');
 ok(['tcn','step_time','cylinder'].every(mode=>!chart(mode).querySelector('.scatter-range-analyze')),'model-only scatters omit range analysis');
 var scale=chart('tcn').querySelector('.sc-scale');scale.value='60m';scale.dispatchEvent(new Event('change'));await pause();
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>chart(mode).querySelector('.sc-scale').value==='60m'),'axis unit change updates all four plots');
 ok(chart('integrated')._curationRangeSelection.ranges.length===1,'shared scale retains integrated selection');
 ok(chart('integrated')._curationRangeSelection.referencePeriod.from===referenceStart,'reference click selection survives scale changes');
 var sourceScroll=chart('step_time').querySelector('.sc-scroll');sourceScroll.scrollLeft=(sourceScroll.scrollWidth-sourceScroll.clientWidth)/3;await pause();
 function ratio(mode){var el=chart(mode).querySelector('.sc-scroll');return el.scrollLeft/(el.scrollWidth-el.clientWidth);}
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>Math.abs(ratio(mode)-1/3)<.002),'scrolling one model synchronizes all four');
 await new Promise(r=>setTimeout(r,100));ok(Math.abs(ratio('step_time')-1/3)<.002,'synchronized scroll has no feedback loop');
 var tcnScroll=chart('tcn').querySelector('.sc-scroll');tcnScroll.scrollLeft=(tcnScroll.scrollWidth-tcnScroll.clientWidth)*.6;await pause();
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>Math.abs(ratio(mode)-.6)<.002),'TCN model scroll synchronizes the remaining model views');
 data.points[0].score_components.step_time={available:false,reason:'missing endpoint'};data.points[data.points.length-1].score_components.step_time={available:false,reason:'missing endpoint'};
 drawScatter(box,data,box._opts);await pause();
 ok(chart('step_time').querySelector('.sc-scroll svg').viewBox.baseVal.width===chart('integrated').querySelector('.sc-scroll svg').viewBox.baseVal.width,'missing model endpoints preserve shared time domain');
 var partialReasons=chart('step_time').querySelector('.score-missing-toggle');
 ok(partialReasons&&partialReasons.tagName==='DETAILS'&&!partialReasons.open&&partialReasons.querySelector('summary').textContent.includes('2매'),'partial missing score reasons start collapsed in a toggle');
 ok(getComputedStyle(partialReasons.querySelector('.score-missing-reasons')).display==='none'||!partialReasons.querySelector('.score-missing-reasons').getClientRects().length,'reason body is hidden while collapsed');
 var partialDots=chart('step_time').querySelectorAll('.sc-scroll g[onclick]').length;partialReasons.querySelector('summary').click();await pause();
 ok(partialReasons.open&&partialReasons.querySelector('.score-missing-reasons').textContent.includes('missing endpoint'),'partial reasons expand on demand');
 ok(chart('step_time').querySelectorAll('.sc-scroll g[onclick]').length===partialDots,'opening reasons does not change plotted scores');


 ok(shownScore('cylinder').includes('이상점수 5.60'),'cylinder tooltip retains actual score above cap');
 var hoverMarker=chart('cylinder').querySelector('.sc-wafer-marker'),nativeTooltip=hoverMarker.querySelector('title').textContent;
 hoverMarker.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:window.innerWidth-2,clientY:window.innerHeight-2}));
 var hoverTip=document.getElementById('scatter-wafer-tooltip');
 ok(!hoverTip.hidden&&hoverTip.querySelector('.sc-tooltip-date').textContent.length===10&&hoverTip.querySelector('.sc-tooltip-time').textContent.length===8,'Overview wafer tooltip separates date and time');
 ok(hoverTip.querySelector('.sc-tooltip-value strong').textContent==='5.60'&&parseFloat(getComputedStyle(hoverTip.querySelector('.sc-tooltip-value strong')).fontSize)>parseFloat(getComputedStyle(hoverTip.querySelector('.sc-tooltip-meta')).fontSize),'score above Y cap is emphasized and metadata is smaller');
 ok(getComputedStyle(hoverTip).width==='320px'&&getComputedStyle(hoverTip.querySelector('.sc-tooltip-value strong')).fontSize==='21px'&&getComputedStyle(hoverTip.querySelector('.sc-tooltip-value span')).fontSize==='11px'&&getComputedStyle(hoverTip.querySelector('.sc-tooltip-value')).gap==='10px','Overview tooltip matches phase analysis width, value typography and spacing');
 ok(hoverMarker.querySelector('title').textContent==='','native tooltip suppressed while formatted tooltip is visible');
 var hoverBounds=hoverTip.getBoundingClientRect();ok(hoverBounds.left>=0&&hoverBounds.right<=window.innerWidth&&hoverBounds.top>=0&&hoverBounds.bottom<=window.innerHeight,'formatted tooltip stays inside the window at bottom right');
 chart('cylinder').querySelector('.sc-scroll').dispatchEvent(new Event('scroll'));ok(hoverTip.hidden&&hoverMarker.querySelector('title').textContent===nativeTooltip,'scroll hides the tooltip and restores native fallback');
 hoverMarker.dispatchEvent(new FocusEvent('focusin',{bubbles:true}));ok(!hoverTip.hidden,'keyboard focus opens formatted tooltip');
 document.dispatchEvent(new Event('pointerdown',{bubbles:true}));ok(hoverTip.hidden,'clicking outside the graph closes its tooltip');hoverMarker.dispatchEvent(new FocusEvent('focusin',{bubbles:true}));
 drawScatter(chart('cylinder'),data,chart('cylinder')._opts);await pause();ok(hoverTip.hidden,'redrawing removes tooltip handlers and closes an obsolete tooltip');

 ok(shownTCNMatches(),'TCN retains original score');
 ok(chart('tcn').querySelector('.sc-thr').disabled,'normalized TCN threshold fixed at one');chart('tcn').querySelector('.sc-tcn-raw').click();await pause();ok(!chart('tcn').querySelector('.sc-thr').disabled,'original TCN view keeps existing controls');chart('tcn').querySelector('.sc-tcn-raw').click();await pause();
 var capped=chart('cylinder').querySelector('.sc-scroll g[onclick] path'),bounds=capped.getBBox();
 ok(Math.abs(bounds.y+bounds.height/2-26)<.01,'score above three sits at top Y position');
 ok(Array.from(box.querySelectorAll('.sc-ymax')).every(e=>e.value==='3'),'every model axis remains capped at three');
 var titles=Array.from(box.querySelectorAll('.sc-fixed-y-axis text[transform]'));
 ok(titles.every(e=>Number(e.getAttribute('x'))===10),'all score axis titles shifted left');
 chart('cylinder').querySelector('.sc-scroll g[onclick]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
 ok(INTEGRATED_SCORE_MODE==='original','component point uses component detail basis');
 chart('integrated').querySelector('.sc-scroll g[onclick]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
 ok(INTEGRATED_SCORE_MODE==='integrated','integrated point restores integrated detail basis');
 var siblingSvg=chart('step_time').querySelector('svg');
 chart('cylinder').querySelector('.sc-size').click();await pause();
 ok(chart('step_time').querySelector('svg')===siblingSvg,'one model resize does not rebuild siblings');
 chart('cylinder').querySelector('.sc-size').click();await pause();
 panel('cylinder').querySelector('summary').click();await pause();
 ok(!panel('cylinder').open&&panel('step_time').open&&panel('tcn').open,'closing one leaves others open');
 box.querySelector('.scatter-compare-open').click();await pause();
 var subsetDialog=document.querySelector('.scatter-comparison-dialog');
 ok(subsetDialog.querySelectorAll('.scatter-comparison-card').length===3&&!subsetDialog.querySelector('.scatter-comparison-card[data-score-mode="cylinder"]'),'comparison initially includes only expanded main scatters');
 subsetDialog.querySelectorAll('.scatter-comparison-picks input').forEach(input=>{if(input.checked)input.click();});await pause();
 ok(!subsetDialog.querySelector('.scatter-comparison-card')&&subsetDialog.textContent.includes('비교할 산점도를 선택하세요'),'comparison handles empty selection');
 subsetDialog.querySelector('.scatter-comparison-close').click();

 var modelScale=chart('integrated').querySelector('.sc-scale');modelScale.value='30m';modelScale.dispatchEvent(new Event('change'));await pause();
 ok(chart('cylinder')._opts.scaleMin==='30m','closed panel receives latest shared scale');

 drawScatter(box,data,box._opts);await pause();
 ok(!panel('cylinder').open&&panel('step_time').open&&panel('tcn').open,'open states survive parent refresh');
 panel('cylinder').querySelector('summary').click();await pause();ok(panel('cylinder').open,'collapsed model reopens independently');
 ok(chart('cylinder').querySelector('.sc-scale').value==='30m','reopened panel renders with shared scale');
 ok(Math.abs(ratio('cylinder')-ratio('step_time'))<.002,'reopened panel joins current scroll position');
 data.points.forEach(function(p){p.score_components.cylinder={available:false,reason:'DSV 모델 없음'};});
 drawScatter(box,data,box._opts);await pause();
 var emptyReasons=chart('cylinder').querySelector('.score-missing-toggle');ok(emptyReasons&&!emptyReasons.open&&emptyReasons.querySelector('.score-missing-reasons').textContent.includes('DSV 모델 없음'),'all-missing reason stays available inside a collapsed toggle');emptyReasons.querySelector('summary').click();await pause();ok(emptyReasons.open&&emptyReasons.querySelector('.score-missing-reasons').getClientRects().length>0,'all-missing reason expands visibly');
 ok(!chart('cylinder').querySelector('g[onclick]'),'missing scores never become zero dots');
 ok(shownTCNMatches()&&panel('tcn').open,'other models stay visible when one is missing');

 // Dense Overview lines avoid one DOM subtree per normal wafer.
 var denseHost=document.createElement('div');denseHost.style.width='900px';document.body.appendChild(denseHost);denseHost._modelChart=true;denseHost._scoreMode='integrated';
 var dense={model_id:'fixture',rule:data.rule,points:[]};for(var i=0;i<10000;i++){var value=i===5000?1.8:i===7000?1:.4+(i%10)*.01;dense.points.push({wafer_id:'dense'+i,ts:new Date(Date.UTC(2026,0,1)+i*100).toISOString(),chamber:'dsv1',recipe:'A',score_components:{tcn:calibrated({available:true,ratio:value})}});}
 var denseOriginal=JSON.stringify(dense.points);drawScatter(denseHost,dense,{scaleMin:'day'});await pause();
 ok(denseHost.querySelectorAll('.sc-wafer-line').length===1&&denseHost.querySelectorAll('.sc-wafer-marker').length===1,'ten thousand wafers use one line and only the >1 abnormal marker');
 ok(denseHost.querySelector('.sc-scroll').classList.contains('optima-animate')&&denseHost.querySelector('.optima-line-layer'),'new scatter data receives one layer intro');
 ok(!denseHost.querySelector('.optima-anomaly-halo,.optima-key-ring')&&!denseHost.querySelector('.sc-legend').textContent.includes('임계 초과'),'scatter removes threshold outline and its legend while retaining the abnormal marker');
 var alertMotionHost=document.createElement('div');alertMotionHost.style.width='900px';alertMotionHost._modelChart=true;alertMotionHost._scoreMode='integrated';document.body.appendChild(alertMotionHost);
 var alertMotionData={model_id:'fixture',rule:data.rule,points:dense.points.slice(0,20).map(function(point,i){return Object.assign({},point,{score_components:{tcn:calibrated({available:true,ratio:2+i*.1})}});})};
 drawScatter(alertMotionHost,alertMotionData,{scaleMin:'day'});
 ok(alertMotionHost.querySelectorAll('.sc-wafer-marker').length===20&&!alertMotionHost.querySelector('.optima-score-ripple,.optima-anomaly-halo'),'all scores retain chamber-colored markers without ripple rings');
 ok(!alertMotionHost.querySelector('.sc-scroll')._scatterRippleRefresh,'scatter installs no ripple visibility hook');
 var fineMotionData=Object.assign({},alertMotionData,{points:alertMotionData.points.map(function(point,i){return Object.assign({},point,{ts:new Date(Date.UTC(2026,0,1)+i*3600000).toISOString()});})});
 drawScatter(alertMotionHost,fineMotionData,{scaleMin:'10m'});await pause();
 var motionScroll=alertMotionHost.querySelector('.sc-scroll');
 motionScroll.scrollLeft=motionScroll.scrollWidth;motionScroll.dispatchEvent(new Event('scroll'));await pause();await pause();
 ok(alertMotionHost.querySelectorAll('.sc-wafer-marker').length>0&&!alertMotionHost.querySelector('.optima-score-ripple'),'viewport scroll materializes markers without any ripple ring');
 motionScroll.scrollLeft=0;motionScroll.dispatchEvent(new Event('scroll'));await pause();await pause();
 ok(!alertMotionHost.querySelector('.optima-score-ripple'),'scrolling back does not restore removed ripple effects');
 if(alertMotionHost._scatterMarkerCancel)alertMotionHost._scatterMarkerCancel();alertMotionHost.remove();
 ok(denseHost._optimaMotionSeen instanceof WeakSet&&!('_optimaAnimationData' in denseHost),'intro tracking does not retain a second strong reference to chart data');
 var motionPath=denseHost.querySelector('.sc-wafer-line').getAttribute('d');drawScatter(denseHost,dense,denseHost._opts);
 ok(!denseHost.querySelector('.sc-scroll').classList.contains('optima-animate')&&denseHost.querySelector('.sc-wafer-line').getAttribute('d')===motionPath,'same-data axis/layout redraw does not replay motion or change coordinates');
 var areaGroup=denseHost.querySelector('.sc-wafer-areas'),areaPath=areaGroup.querySelector('.sc-wafer-area'),redZone=denseHost.querySelector('.sc-threshold-background'),redRect=redZone.querySelector('rect');
 ok(areaGroup.getAttribute('fill')==='#6b7280'&&Number(areaGroup.getAttribute('opacity'))===.16&&areaGroup.getAttribute('pointer-events')==='none'&&/Z$/.test(areaPath.getAttribute('d')),'line underfill is a closed translucent gray area without blocking hover or clicks');
 ok(!!(redZone.compareDocumentPosition(areaGroup)&Node.DOCUMENT_POSITION_FOLLOWING)&&redRect.getAttribute('fill')==='#ef4444'&&Number(redRect.getAttribute('opacity'))===.20&&Number(redRect.getAttribute('height'))>0,'gray fill overlays the stronger red threshold background while keeping it distinguishable at default Y maximum');
 ok((scatterAreaPath(scatterEnvelopePath([[0,2],[1,3],null,[4,1],[5,2]],1),10).match(/Z/g)||[]).length===2,'gray fill closes separate valid runs without bridging missing-score gaps');
 ok(Number(denseHost.querySelector('.sc-wafer-marker').dataset.score)===1.8&&!denseHost.querySelector('.sc-wafer-marker[data-score="1"]'),'score exactly one stays on the line; only strictly higher scores get circles');
 ok(denseHost.querySelectorAll('.sc-scroll svg *').length<150,'default graph DOM remains small despite ten thousand normal wafers');
 ok(typeof window.SemesRenderGuard==='undefined'&&!denseHost.querySelector('.render-memory-notice'),'scatter renders without OOM guards or warning UI');
 var pathCommands=denseHost.querySelector('.sc-wafer-line').getAttribute('d').match(/[ML]/g).length;ok(pathCommands<5000,'pixel envelopes reduce line coordinates while keeping extrema');
 var envelope=scatterEnvelopePath([[.1,20],[.2,1],[.3,40],[.4,25],[.5,30]],1);ok(envelope.includes('0.20 1.00')&&envelope.includes('0.30 40.00')&&envelope.includes('0.10 20.00')&&envelope.includes('0.50 30.00'),'envelope keeps first, last, minimum and maximum instead of dropping peaks');
 ok((scatterEnvelopePath([[0,1],null,[2,3]],1).match(/M/g)||[]).length===2,'missing score breaks the line and isolated samples stay visible');
 denseHost.querySelector('.sc-zoom-in').click();await pause();
 var denseMarks=denseHost.querySelectorAll('.sc-wafer-marker');ok(denseMarks.length>1&&denseMarks.length<dense.points.length&&Array.from(denseMarks).some(p=>Number(p.dataset.score)<1),'zoom restores individual normal wafers only inside the viewport');
 for(var z=0;z<5;z++)denseHost.querySelector('.sc-zoom-in').click();await pause();
 ok(denseHost._opts.waferZoom===64&&denseHost.querySelectorAll('.sc-wafer-marker').length<500,'deep zoom renders only a small visible window');
 var denseScroll=denseHost.querySelector('.sc-scroll');denseScroll.scrollLeft=denseScroll.scrollWidth*.98-denseScroll.clientWidth/2;denseScroll.dispatchEvent(new Event('scroll'));await pause();await pause();
 ok(Array.from(denseHost.querySelectorAll('.sc-wafer-marker title')).some(t=>t.textContent.startsWith('dense9999')),'scrolling while zoomed materializes end-of-range wafers');
 var normalMark=denseHost.querySelector('.sc-wafer-marker');normalMark.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened[opened.length-1].startsWith('dense'),'zoomed normal wafer retains its detail link and tooltip');
 denseHost.querySelector('.sc-zoom-reset').click();await pause();ok(denseHost._opts.waferZoom===1&&denseHost.querySelectorAll('.sc-wafer-marker').length===1,'returning to full lines removes normal wafer markers again');
 ok(JSON.stringify(dense.points)===denseOriginal,'line simplification and zoom leave all analytical scores and wafers untouched');
 denseHost.querySelector('.sc-zoom-in').click();await pause();var zoomMarker=denseHost.querySelector('.sc-wafer-marker');
 zoomMarker.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:100,clientY:100}));
 ok(!hoverTip.hidden&&hoverTip.querySelector('.sc-tooltip-meta').textContent.includes('dense'),'delegated tooltip supports markers generated after zoom');
 denseHost._scatterMarkerCancel();ok(hoverTip.hidden,'discarding a chart also closes its formatted tooltip');

 var longDaily=Object.assign({},dense,{points:dense.points.map(function(p,i){return Object.assign({},p,{ts:new Date(Date.UTC(2026,0,1)+i*600000).toISOString()});})});
 drawScatter(denseHost,longDaily,{scaleMin:'day',waferZoom:1});await pause();
 ok(denseHost.querySelector('.sc-scroll svg').viewBox.baseVal.width>1160&&denseHost.querySelectorAll('.sc-wafer-marker').length===1,'long daily ranges keep normal wafers as lines despite a wide scrollable timeline');
 denseHost.querySelector('.sc-zoom-in').click();await pause();
 ok(Array.from(denseHost.querySelectorAll('.sc-wafer-marker')).some(p=>Number(p.dataset.score)<1),'explicit zoom still reveals normal wafers in a long daily range');
 denseHost.querySelector('.sc-zoom-reset').click();await pause();
 ok(denseHost.querySelectorAll('.sc-wafer-marker').length===1,'zoom reset restores normal lines even when the daily range remains wide');
 var axisData=Object.assign({},dense,{points:dense.points.map(function(p,i){return Object.assign({},p,{ts:new Date(Date.UTC(2026,0,1)+i*10000).toISOString()});})});
 drawScatter(denseHost,axisData,{scaleMin:'day',waferZoom:1});await pause();
 ok(denseHost.querySelectorAll('.sc-wafer-marker').length===1,'daily overview keeps the compact line representation');
 var dailyFrame=denseHost.querySelector('.sc-scroll').getBoundingClientRect(),dailySvgHeight=denseHost.querySelector('.sc-scroll svg').getBoundingClientRect().height;
 var axisScale=denseHost.querySelector('.sc-scale');axisScale.value='10m';axisScale.dispatchEvent(new Event('change'));await pause();
 var axisMarkers=denseHost.querySelectorAll('.sc-wafer-marker');
 var minuteFrame=denseHost.querySelector('.sc-scroll').getBoundingClientRect();
 ok(Math.abs(minuteFrame.width-dailyFrame.width)<1&&Math.abs(minuteFrame.height-dailyFrame.height)<1&&Math.abs(denseHost.querySelector('.sc-scroll svg').getBoundingClientRect().height-dailySvgHeight)<1&&dailySvgHeight===240,'daily and minute scales keep the same visible frame width and fixed 240px graph height');

 ok(denseHost._opts.waferZoom===1&&axisMarkers.length>1&&axisMarkers.length<axisData.points.length&&Array.from(axisMarkers).some(p=>Number(p.dataset.score)<1),'finer time-axis unit reveals individual normal wafers without pressing zoom');
 axisMarkers[0].dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:100,clientY:100}));ok(!hoverTip.hidden&&!!hoverTip.querySelector('.sc-tooltip-value'),'time-axis expansion retains formatted date, time and value tooltip');
 var axisScroll=denseHost.querySelector('.sc-scroll');axisScroll.scrollLeft=axisScroll.scrollWidth;axisScroll.dispatchEvent(new Event('scroll'));await pause();await pause();
 ok(Array.from(denseHost.querySelectorAll('.sc-wafer-marker title')).some(t=>t.textContent.startsWith('dense9999')),'time-axis-expanded viewport materializes wafers after horizontal scrolling');
 axisScale=denseHost.querySelector('.sc-scale');axisScale.value='day';axisScale.dispatchEvent(new Event('change'));await pause();
 ok(denseHost.querySelectorAll('.sc-wafer-marker').length===1,'returning to daily scale removes normal markers again');
 var restoredFrame=denseHost.querySelector('.sc-scroll').getBoundingClientRect();ok(Math.abs(restoredFrame.height-dailyFrame.height)<1&&Math.abs(restoredFrame.width-dailyFrame.width)<1,'returning from minute scale restores daily labels without resizing the graph');
 denseHost.querySelector('.sc-size').click();await pause();var compactFrame=denseHost.querySelector('.sc-scroll').getBoundingClientRect();
 var compactScale=denseHost.querySelector('.sc-scale');compactScale.value='60m';compactScale.dispatchEvent(new Event('change'));await pause();
 ok(Math.abs(denseHost.querySelector('.sc-scroll').getBoundingClientRect().height-compactFrame.height)<1&&denseHost.querySelector('.sc-scroll svg').getBoundingClientRect().height===130,'compact graph also retains its height when the time unit changes');
 denseHost.querySelector('.sc-size').click();await pause();

 var gapCoords=scatterGapCoordinates([[0,20],[10,30],[80,40],[90,25]],[0,600000,14400000,15000000],100,86400000);
 ok(JSON.stringify(gapCoords)==='[[0,20],[10,30],[10,100],[80,100],[80,40],[90,25]]','long idle period drops vertically to the baseline and stays there until the next wafer');
 ok(JSON.stringify(scatterGapCoordinates([[0,20],[10,30],[20,40]],[0,600000,1200000],100,86400000))==='[[0,20],[10,30],[20,40]]','regular wafer cadence retains its existing continuous line');
 ok(scatterGapCoordinates([[0,20],null,[80,40]],[0,600000,14400000],100,86400000)[1]===null,'missing scores remain unknown gaps rather than being relabeled as zero-score wafers');
 function gapAt(minutes,unit){return scatterGapCoordinates(minutes.map((_,i)=>[i*10,20+i]),minutes.map(m=>m*60000),100,unit);}
 ok(gapAt([0,1,5,6],600000).length===4,'short pauses stay connected even when longer than three typical wafer intervals');
 ok(gapAt([0,10,40,50],600000).length===4,'exactly thirty minutes without a wafer does not drop to zero');
 ok(gapAt([0,10,41,51],600000).length===6,'a pause beyond both thirty minutes and three usual intervals reaches the baseline');
 ok(gapAt([0,60,210,270],600000).length===4,'slow production keeps pauses shorter than three normal intervals connected');
 ok(gapAt([0,60,301,361],86400000).length===6,'long interruptions still drop to the baseline for slow production');
 ok(JSON.stringify(gapAt([0,10,40,50],600000))===JSON.stringify(gapAt([0,10,40,50],86400000)),'changing minute versus day axis cannot change gap classification');
 ok(gapAt([0,10],600000).length===2&&gapAt([0,240],86400000).length===4,'sparse two-wafer data uses the thirty-minute fallback without treating its only gap as normal cadence');
 var gapData=JSON.parse(JSON.stringify(dense));gapData.points=gapData.points.slice(0,4);[0,10,240,250].forEach(function(minutes,i){gapData.points[i].ts=new Date(Date.UTC(2026,0,1)+minutes*60000).toISOString();});
 var originalGapData=JSON.stringify(gapData);drawScatter(denseHost,gapData,{scaleMin:'day',waferZoom:1});await pause();
 var gapSvg=denseHost.querySelector('.sc-scroll svg'),gapWidth=gapSvg.viewBox.baseVal.width,gapBaseline=gapSvg.viewBox.baseVal.height-38;
 var beforeGap=50+(gapWidth-70)*(.02+10/250)/1.04,afterGap=50+(gapWidth-70)*(.02+240/250)/1.04;
 var gapBridge='L'+beforeGap.toFixed(2)+' '+gapBaseline.toFixed(2)+'L'+afterGap.toFixed(2)+' '+gapBaseline.toFixed(2);
 ok(denseHost.querySelector('.sc-wafer-line').getAttribute('d').includes(gapBridge)&&denseHost.querySelector('.sc-wafer-area').getAttribute('d').includes(gapBridge),'both chamber line and gray fill follow the zero baseline through an empty time interval');
 ok(JSON.stringify(gapData)===originalGapData&&!denseHost.querySelector('.sc-wafer-marker[data-score="0"]'),'baseline connectors do not add synthetic wafers or change recorded scores');
 var firstData=JSON.parse(JSON.stringify(dense));firstData.points[0].lot_first=true;firstData.points[5000].lot_first=true;firstData.points[6000].score_components.tcn=calibrated({available:true,ratio:1.6});
 drawScatter(denseHost,firstData,{scaleMin:'day',waferZoom:1});await pause();
 var includedLine=denseHost.querySelector('.sc-wafer-line').getAttribute('d'),includedArea=denseHost.querySelector('.sc-wafer-area').getAttribute('d');
 includeFirstFixture=false;drawScatter(denseHost,firstData,{scaleMin:'day',waferZoom:1});await pause();
 ok(denseHost.querySelectorAll('.sc-wafer-line').length===1&&denseHost.querySelectorAll('.sc-wafer-area').length===1,'excluding LOT first wafers keeps a single existing line and gray area');
 ok(denseHost.querySelector('.sc-wafer-line').getAttribute('d')===includedLine&&denseHost.querySelector('.sc-wafer-area').getAttribute('d')===includedArea,'LOT-first exclusion does not draw a separate first-wafer trend or change the existing graph geometry');
 var firstBad=denseHost.querySelector('.sc-wafer-marker[data-point-index="5000"] path'),otherBad=denseHost.querySelector('.sc-wafer-marker[data-point-index="6000"] path');
 ok(firstBad&&Number(firstBad.getAttribute('fill-opacity'))===.28&&otherBad&&Number(otherBad.getAttribute('fill-opacity'))===1,'only excluded first-wafer abnormal marker is translucent while other abnormal markers remain opaque');
 ok(firstBad.querySelector('title').textContent.includes('LOT 첫 장(산포 계산 제외)'),'translucent first wafer retains its score and exclusion tooltip');
 includeFirstFixture=true;
 var legendButton=denseHost.querySelector('.sc-chamber-toggle[data-chamber="dsv1"]');legendButton.click();
 ok(!CHK_CH.dsv1&&legendChanges===1&&Array.from(document.querySelectorAll('.sc-chamber-toggle[data-chamber="dsv1"]')).every(b=>b.style.opacity==='0.3'&&b.getAttribute('aria-pressed')==='false'),'chamber legend synchronizes dimmed state across all displayed models');
 drawScatter(denseHost,{model_id:'fixture',rule:data.rule,points:[]},{scaleMin:'day'});
 ok(denseHost.querySelector('.sc-chamber-toggle[data-chamber="dsv1"]')&&denseHost.querySelector('.sc-chamber-toggle[data-chamber="dsv1"]').style.opacity==='0.3','real empty plot retains excluded chamber legend');
 denseHost.querySelector('.sc-chamber-toggle[data-chamber="dsv1"]').click();ok(CHK_CH.dsv1&&legendChanges===2,'empty plot legend can restore chamber');
 var missingData={model_id:'fixture',rule:data.rule,points:dense.points.slice(0,3).map(p=>JSON.parse(JSON.stringify(p)))};missingData.points[1].score_components.tcn.available=false;drawScatter(denseHost,missingData,{scaleMin:'day'});ok((denseHost.querySelector('.sc-wafer-line').getAttribute('d').match(/M/g)||[]).length===2,'missing component scores create gaps rather than false connecting lines');
 cancelScatterPreview(denseHost);denseHost.remove();
 if(!chart('integrated')._curationRangeSelection.previewRequested)chart('integrated').querySelector('.scatter-full-analysis').click();
 ok(!chart('integrated').querySelector('.scatter-phase-preview').hidden&&!chart('integrated').querySelector('.scatter-drag-result'),'phase preview still opens without a wafer-analysis result');
 chart('integrated')._curationRangeSelection.analyzed=true;drawScatter(box,data,box._opts);await pause();
 ok(!chart('integrated')._curationRangeSelection.analyzed&&!chart('integrated').querySelector('.scatter-range-analyze,.scatter-drag-result')&&!chart('integrated').querySelector('.scatter-phase-preview').hidden,'redraw discards retired wafer-analysis state while preserving phase preview');
 chart('integrated').querySelector('.scatter-full-analysis').click();ok(chart('integrated').querySelector('.scatter-phase-preview').hidden,'phase preview can still be toggled off');
 chart('integrated').querySelector('.scatter-full-analysis').click();
 chart('integrated').querySelector('.scatter-drag-clear').click();
 var cleared=chart('integrated')._curationRangeSelection;
 ok(cleared.ranges.length===0&&!cleared.analyzed,'clear all removes analysis ranges and results');
 ok(chart('integrated').querySelector('.scatter-phase-preview').hidden&&!cleared.previewRequested,'clearing ranges also hides and cancels preview');
 ok(cleared.referenceRange===null&&cleared.referencePeriod===null,'clear all also removes mean comparison period');
 ok(fullRefClears===3,'clear all also clears full-analysis session REF');
 ok(!chart('integrated').querySelector('.scatter-reference-shade'),'clear all removes reference overlay');
 ok(chart('integrated').querySelector('[data-pick-mode="analysis"]').getAttribute('aria-pressed')==='true','clear all resets selection mode');
 drawScatter(box,data,box._opts);await pause();
 ok(!chart('integrated')._curationRangeSelection.referencePeriod&&!chart('integrated').querySelector('.scatter-reference-shade'),'cleared comparison period stays cleared after redraw');
 var chamberHost=document.createElement('div');chamberHost.style.width='740px';chamberHost._modelChart=true;chamberHost._scoreMode='integrated';document.body.appendChild(chamberHost);
 var chamberData=Object.assign({},data,{points:data.points.map((p,i)=>Object.assign({},p,{chamber:i%2?'dsv2':'dsv1'}))}),chamberRequest=null,previousPreview=FullAnalysis.renderOverviewPreview;
 FullAnalysis.renderOverviewPreview=function(host,selection,source,options){chamberRequest={selection:selection,options:options};host.textContent='comparison';};
 drawScatter(chamberHost,chamberData,{scaleMin:'day'});var compareButton=chamberHost.querySelector('.scatter-chamber-analysis');
 ok(!compareButton.disabled&&compareButton.previousElementSibling.classList.contains('scatter-full-analysis'),'chamber comparison is next to phase analysis and enabled for two chambers before range selection');
 compareButton.click();ok(chamberRequest.options.chamberCompare&&chamberRequest.selection.analysis.points.length===data.points.length&&compareButton.getAttribute('aria-pressed')==='true','chamber comparison defaults to all currently displayed wafers');
 drawScatter(chamberHost,chamberData,chamberHost._opts);ok(chamberHost.querySelector('.scatter-chamber-analysis').getAttribute('aria-pressed')==='true'&&!chamberHost.querySelector('.scatter-phase-preview').hidden,'chamber comparison selection survives scatter redraw');
 chamberHost.querySelector('.scatter-chamber-analysis').click();ok(chamberHost.querySelector('.scatter-phase-preview').hidden,'second chamber comparison click hides results');
 ok(!chamberHost.querySelector('.scatter-stage-trend')&&!chamberHost.textContent.includes('공정 단계별 추이'),'stage trend action is removed while both supported analyses remain');
 chamberHost._curationRangeSelection.previewRequested=true;chamberHost._curationRangeSelection.previewMode='trend';drawScatter(chamberHost,chamberData,chamberHost._opts);
 ok(chamberHost.querySelector('.scatter-phase-preview').hidden&&chamberHost.querySelector('.scatter-full-analysis')&&chamberHost.querySelector('.scatter-chamber-analysis'),'obsolete saved trend state is cleared without reopening another analysis');

 chamberData._chamberVisibility=true;CHK_CH.dsv1=true;CHK_CH.dsv2=true;
 drawScatter(chamberHost,chamberData,{scaleMin:'day'});await pause();
 var cachedSvg=chamberHost.querySelector('.sc-scroll svg'),cachedAxis=chamberHost.querySelector('.sc-fixed-y-axis');
 CHK_CH.dsv2=false;applyScatterChamberVisibility(chamberHost);
 ok(chamberHost.querySelector('.sc-scroll svg')===cachedSvg&&chamberHost.querySelector('.sc-fixed-y-axis')===cachedAxis,'cached chamber toggle preserves SVG and pinned Y-axis elements');
 ok(Array.from(cachedSvg.querySelectorAll('[data-sc-chamber="dsv2"]')).every(el=>el.style.display==='none'),'hidden chamber line, fill and markers are all hidden');
 ok(Array.from(cachedSvg.querySelectorAll('[data-sc-chamber="dsv1"]')).every(el=>el.style.display!== 'none'),'selected chamber remains visible');
 ok(chamberHost.querySelector('.scatter-chamber-analysis').disabled,'hidden chamber is excluded from comparison analysis');
 CHK_CH.dsv2=true;applyScatterChamberVisibility(chamberHost);
 ok(!chamberHost.querySelector('.scatter-chamber-analysis').disabled&&Array.from(cachedSvg.querySelectorAll('[data-sc-chamber="dsv2"]')).every(el=>el.style.display!== 'none'),'rechecking restores chamber without regenerating SVG');
 CHK_CH.dsv2=false;applyScatterChamberVisibility(chamberHost);
 drawScatter(chamberHost,chamberData,{scaleMin:'10m'});await pause();
 ok(!chamberHost.querySelector('.sc-wafer-marker[data-sc-chamber="dsv2"]'),'zoomed viewport markers exclude deselected chamber');
 CHK_CH.dsv1=false;applyScatterChamberVisibility(chamberHost);
 ok(Array.from(chamberHost.querySelectorAll('[data-sc-chamber]')).every(el=>el.style.display==='none'),'all deselected shows no cached chamber data');
 CHK_CH.dsv1=true;CHK_CH.dsv2=true;
 FullAnalysis.renderOverviewPreview=previousPreview;cancelScatterPreview(chamberHost);chamberHost.remove();
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack})}));
'''
selection_css=''.join(re.findall(r'(?:\.scatter-pick-mode|\.scatter-range-analyze|\.scatter-full-analysis)[^{]*\{[^}]+\}',source[:source.index('</style>')]))
html = '<!doctype html><meta charset="utf-8"><style>'+selection_css+'</style><div id="drillTrendChart" style="width:740px"></div><script>' + js + setup + '</script>'
result = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())

    def do_POST(self):
        result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
        self.send_response(200)
        self.end_headers()


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory(prefix='scatter-axis-browser-') as profile:
    with open(Path(profile) / 'browser.log', 'w') as log:
        proc = subprocess.Popen([args.firefox, '--headless', '--no-remote', '--profile', profile,
                                 'http://127.0.0.1:' + str(server.server_port)], stdout=log, stderr=log)
        try:
            for _ in range(120):
                if result:
                    break
                time.sleep(.25)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
print(json.dumps(result, ensure_ascii=False))
server.shutdown()
if not result.get('ok'):
    raise SystemExit(1)
