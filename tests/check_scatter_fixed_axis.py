"""Browser regression for pinned scatter axes, redraws and range coordinates."""
import argparse
import json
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
setup = r'''
var browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));
var checks=0,opened=[],INTEGRATED_SCORE_MODE='original',SC_RULE=null,SC_TRC='__all__',SC_RECIPES=[];
var SC_SCALE_KEYS=['10m','30m','60m','6h','12h','day'],SC_SENSOR_VIEW_STATE={};
function ok(v,m){checks++;if(!v)throw Error(m);}function flr2(x){return Math.floor(x*100)/100;}
function esc(v){return String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');}
function scMountSteps(){return false;}function clearTrendAnalysis(){}function trendAnalysisLoaded(){return {};}
function syncTrendAnalysis(){}function setBands(){}function refreshAfterRuleChange(){}
var fullSelections=[],fullSelectionClears=0;var fullRefs=[],fullRefClears=0,views=[];window.FullAnalysis={setSelection:(selection,model)=>{fullSelections.push({selection:selection,model:model});return true;},clearSelection:()=>fullSelectionClears++,saveRef:(period,model)=>fullRefs.push({period:period,model:model}),clearRef:()=>fullRefClears++};function switchView(view){views.push(view);}
function scScaleLoad(){return '10m';}function scScaleSave(){}function scRecipeShapeIndex(){return 0;}
function dispFirstOn(){return true;}function integratedTooltip(){return '';}
function scatterScoreText(p){return Number(p.ratio).toFixed(2);}
function mountTrendToggle(){}
function scSensorProcessOrder(names){return names.sort();}
function scSensorGroup(name){return name[0]==='T'?'temperature':'pressure';}
function scSensorColors(){return {T_900:'#ea580c',P_900:'#2563eb'};}
function scSensorScoreKey(){return '';}function scSensorScoreGet(){return null;}function scSensorScorePut(){}
function openWaferInDetail(wid){opened.push(wid);}
function scoreRegionTime(value){return value;}function sensorTrendEquipment(){return 'fixture';}
var nativeFetch=window.fetch;
window.fetch=async function(url,opts){
 if(url==='/api/sensors')return {ok:true,json:async()=>({recon_sensors:['T_900','P_900']})};
 if(url==='/api/scatter/sensors-max')return {ok:true,json:async()=>({wafers:JSON.parse(opts.body).wafers.map(w=>({wid:w.wid,scores:{T_900:5.2,P_900:6.8}}))})};
 return nativeFetch(url,opts);
};
function calibrated(c){c.scaling_applied=true;c.raw_ratio=c.ratio;c.normalized_ratio=c.ratio;return c;}
function pause(){return new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}
async function waitFor(fn){for(var i=0;i<120;i++){if(fn())return;await new Promise(r=>setTimeout(r,25));}throw Error('timeout '+fn+' errors='+JSON.stringify(browserErrors)+' step='+JSON.stringify({open:document.querySelector('[data-score-mode=step_time]').open,html:document.querySelector('[data-score-mode=step_time]').innerHTML.slice(0,400)}));}
function state(box){return Array.from(box.querySelectorAll('.sc-scroll')).map(scroll=>{
 var axis=scroll.querySelector('.sc-fixed-y-axis'),rect=axis.getBoundingClientRect();
 return {scroll:scroll,axis:axis,left:rect.left,top:rect.top,ticks:Array.from(axis.querySelectorAll('text')).map(t=>t.textContent).join('|')};
});}
(async function(){
 var box=document.getElementById('drillTrendChart'),data={model_id:'fixture',rule:{mode:'raw',bands:{warn:2,crit:3}},_sensorSelection:{temperature:['T_900'],pressure:['P_900']},points:[]};
 for(var i=0;i<60;i++)data.points.push({wafer_id:'wafer'+i,ts:new Date(Date.UTC(2026,0,1,i)).toISOString(),ratio:.5+(i%4)*.4,score:1,band:'ok',chamber:'dsv1',recipe:'A'});
 box._fitWidth=false;
 data.points.forEach(p=>p.score_components={tcn:calibrated({available:true,ratio:p.ratio})});
 drawScatter(box,data,{scaleMin:'10m'});
 await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===3);
 ok(box.querySelector('.sc-scroll svg').viewBox.baseVal.height===280,'OPTIMA default Overview scatter height remains 280');
 var before=state(box),main=before[0].scroll,svg=main.querySelector('svg');
 ok(before.length===3,'overall, temperature and pressure scatter axes rendered');
 ok(Array.from(box.querySelectorAll('.sensor-score-point')).every(el=>el.getAttribute('fill')===chamberColor(el.dataset.chamber)),'sensor score scatters use the same chamber palette as overall scatter');
 ok(Array.from(box.querySelectorAll('.sensor-score-point')).every(p=>Number(p.getAttribute('cy'))===26),'sensor scores above three sit at top Y position');
 ok(before.every(s=>s.scroll.scrollWidth>s.scroll.clientWidth+500),'fixture overflows horizontally');
 var dot=svg.querySelector('g[onclick] path'),dotBefore=dot.getBoundingClientRect().left;
 main.scrollLeft=500;await pause();
 var after=state(box);
 after.forEach((s,i)=>{ok(Math.abs(s.left-before[i].left)<1,'Y axis stays visible while scrolling');ok(Math.abs(s.top-before[i].top)<1,'tick vertical positions unchanged');ok(s.ticks===before[i].ticks,'tick values unchanged');ok(Math.abs(s.scroll.scrollLeft-500)<1,'scatter scrolling remains synchronized');});
 function axisBackgroundCoversLeft(s){var background=s.axis.querySelector('.sc-fixed-y-background'),rect=background.getBoundingClientRect(),edge=s.scroll.getBoundingClientRect().left+s.scroll.clientLeft;return rect.left<=edge&&rect.right>=edge+45;}
 ok(after.every(axisBackgroundCoversLeft),'all fixed-axis backgrounds cover left padding through the scroll viewport edge');
 var backgroundRight=after[0].axis.querySelector('.sc-fixed-y-background').getBoundingClientRect().right,axisLabelRight=after[0].axis.querySelector('text').getBoundingClientRect().right;
 ok(axisLabelRight<=backgroundRight,'extending left background keeps original labels covered');
 var originalPadding=main.style.paddingLeft;main.style.paddingLeft='13.5px';main.scrollLeft=501;await pause();
 ok(axisBackgroundCoversLeft(state(box)[0]),'background also covers fractional left padding after scroll');main.style.paddingLeft=originalPadding;main.scrollLeft=500;await pause();
 ok(Math.abs(dot.getBoundingClientRect().left-dotBefore+500)<1,'wafer points continue moving horizontally');
 dot.parentNode.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened[0]==='wafer0','point still opens wafer detail');
 var hit=svg.querySelector('rect[fill-opacity=".06"]');
 function clickRange(x){var p=svg.createSVGPoint();p.x=x;p.y=svg.viewBox.baseVal.height-15;p=p.matrixTransform(svg.getScreenCTM());hit.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:p.x,clientY:p.y}));}
 clickRange(650);clickRange(850);
 var saved=box._modelPanels.integrated.chart._curationRangeSelection.ranges[0],W=svg.viewBox.baseVal.width;
 ok(Math.abs(saved[0]-(650-50)/(W-70))<.00001&&Math.abs(saved[1]-(850-50)/(W-70))<.00001,'range selection retains original SVG coordinates after scrolling');
 var selection=box._modelPanels.integrated.chart._curationRangeSelection,pickMode=box.querySelector('.scatter-pick-mode');
 pickMode.value='reference';pickMode.dispatchEvent(new Event('change'));
 var markers=Array.from(svg.querySelectorAll('g[onclick] path'));
 function markerX(index){var rect=markers[index].getBBox();return rect.x+rect.width/2;}
 pickMode.value='analysis';pickMode.dispatchEvent(new Event('change'));box.querySelector('.scatter-range-list button').click();clickRange(markerX(8));clickRange(markerX(10));pickMode.value='reference';pickMode.dispatchEvent(new Event('change'));
 clickRange(markerX(2));clickRange(markerX(4));
 ok(selection.referencePeriod.points.length===3,'two X-axis clicks select inclusive reference wafer interval');
 ok(selection.ranges.length===1,'reference picking preserves analysis ranges');
 ok(!!svg.querySelector('.scatter-reference-shade'),'reference interval highlighted on integrated scatter');
 ok(fullRefs.length===1&&fullRefs[0].period.points.length===3&&fullRefs[0].model==='fixture','Overview selection publishes actual period as full-analysis REF');
 box.querySelector('.scatter-full-analysis').click();ok(views[0]==='full-analysis','Overview REF comparison action opens full-analysis tab '+JSON.stringify({disabled:box.querySelector('.scatter-full-analysis').disabled,status:box.querySelector('.scatter-range-status').textContent,ranges:selection.ranges,mode:pickMode.value,transfers:fullSelections.length}));
 var exportedSelection=fullSelections[fullSelections.length-1];ok(exportedSelection.model==='fixture'&&exportedSelection.selection.analysis.points.length>0,'full-analysis transition transfers selected analysis wafers');ok(exportedSelection.selection.reference.points.map(p=>p.wafer_id).join()===selection.referencePeriod.points.map(p=>p.wafer_id).join(),'full-analysis transition transfers exact comparison wafers together');

 ok(exportedSelection.selection.analysis.timeSegments.length===1,'direct transfer includes the selected range boundaries');
 pickMode.value='analysis';pickMode.dispatchEvent(new Event('change'));clickRange(markerX(20));clickRange(markerX(22));box.querySelector('.scatter-full-analysis').click();
 var multiTransfer=fullSelections[fullSelections.length-1].selection.analysis;ok(multiTransfer.timeSegments.length===2&&multiTransfer.points.length>exportedSelection.selection.analysis.points.length,'multiple range boundaries transfer with exact selected wafers');
 box.querySelectorAll('.scatter-range-list button')[1].click();pickMode.value='reference';pickMode.dispatchEvent(new Event('change'));
 var referenceStart=selection.referencePeriod.from;
 var retainedReference=selection.referencePeriod;selection.referencePeriod=null;box.querySelector('.scatter-full-analysis').click();ok(!fullSelections[fullSelections.length-1].selection.reference,'full analysis accepts an analysis range without REF');selection.referencePeriod=retainedReference;

 ok(!box.querySelector('.sc-ymax').disabled&&box.querySelector('.sc-ymax').value==='3','score Y maximum defaults to three and is editable');
 var yControl=box.querySelector('.sc-ymax');yControl.value='7.5';yControl.dispatchEvent(new Event('change'));await pause();
 ok(state(box)[0].ticks.split('|').includes('7.5'),'decimal Y maximum updates tick domain');
 yControl=box.querySelector('.sc-ymax');yControl.value='0';yControl.dispatchEvent(new Event('change'));
 ok(box.querySelector('.sc-yerror').textContent.includes('0보다')&&state(box)[0].ticks.split('|').includes('7.5'),'invalid maximum preserves current axis');
 drawScatter(box,data,box._opts);await pause();ok(box.querySelector('.sc-ymax').value==='7.5','manual score maximum survives parent redraw');
 box.querySelector('.sc-yauto').click();await pause();ok(box.querySelector('.sc-ymax').value==='3','default reset restores three');
 box._ymax=7;drawScatter(box,data,box._opts);
 await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===3);await pause();
 ok(state(box)[0].ticks.split('|').includes('3'),'default maximum ignores obsolete state');
 ok(box.querySelector('.sc-scroll').scrollLeft>400,'redraw restores horizontal position');
 var normal=state(box);normal[0].scroll.scrollLeft=900;await pause();state(box).forEach((s,i)=>ok(Math.abs(s.left-normal[i].left)<1,'redrawn axes stay pinned'));
 var sensorY=box.querySelector('.sensor-ymax');ok(!sensorY.disabled&&sensorY.value==='3','sensor maximum defaults to three and is editable');await pause();
 sensorY.value='8';sensorY.dispatchEvent(new Event('change'));await pause();ok(state(box)[1].ticks.split('|').includes('8'),'sensor maximum updates tick domain');ok(Array.from(box.querySelectorAll('.sensor-score-point')).some(p=>Number(p.getAttribute('cy'))>26),'sensor scores below raised cap use actual heights');
 sensorY.value='-2';sensorY.dispatchEvent(new Event('change'));ok(box.querySelector('.sensor-yerror').textContent.includes('0보다')&&state(box)[1].ticks.split('|').includes('8'),'negative sensor maximum rejected');
 box.querySelector('.sensor-yauto').click();await pause();
 ok(state(box)[1].ticks.split('|').includes('3'),'sensor axis maximum is three');
 box.querySelector('.sc-size').click();await waitFor(()=>box.querySelectorAll('.sc-fixed-y-axis').length===3);await pause();
 ok(state(box).every(s=>s.scroll.scrollWidth<=s.scroll.clientWidth+2),'compact scatter keeps responsive width');
 ok(state(box)[0].ticks.split('|').includes('3'),'compact mode retains default Y maximum');
 ok(box.querySelector('.sc-scroll svg').viewBox.baseVal.height===150,'OPTIMA compact Overview scatter height remains 150');


 var integrated=box._modelPanels.integrated.chart;integrated._scatterExpanded=true;
 data.points.forEach(function(p){p.score_components={tcn:calibrated({available:true,ratio:p.ratio}),step_time:calibrated({available:true,ratio:1.4}),cylinder:calibrated({available:true,ratio:5.6})};});
 drawScatter(box,data,box._opts);await pause();
 function panel(mode){return box.querySelector('.scatter-model-panel[data-score-mode="'+mode+'"]');}
 function chart(mode){return box._modelPanels[mode].chart;}
 function shownScore(mode){var el=chart(mode).querySelector('.sc-scroll g[onclick] title');if(!el)throw Error('missing points '+mode+' '+chart(mode).textContent.slice(0,400)+' '+JSON.stringify(data.points[0]));return el.textContent;}
 ok(box.querySelectorAll('.scatter-model-panel').length===4,'four scatter choices');
 ok(chart('integrated').querySelector('.sc-fit'),'OPTIMA fit-width control retained');
 ok(shownScore('integrated').includes('이상점수 5.60'),'integrated displays maximum model score');
 panel('step_time').querySelector('summary').click();await waitFor(()=>chart('step_time').querySelector('.sc-scroll'));await pause();
 ok(panel('integrated').open&&panel('step_time').open,'multiple panels remain expanded together');
 ok(shownScore('step_time').includes('이상점수 1.40'),'step-time displays its own score');
 ok(chart('step_time').querySelector('.sc-thr').disabled,'component threshold is fixed');
 var scroll=chart('step_time').querySelector('.sc-scroll'),axis=scroll.querySelector('.sc-fixed-y-axis'),left=axis.getBoundingClientRect().left;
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
 ok(chart('integrated').querySelectorAll('.scatter-range-analyze').length===1,'integrated scatter keeps range analysis');
 ok(['tcn','step_time','cylinder'].every(mode=>!chart(mode).querySelector('.scatter-range-analyze')),'model-only scatters omit range analysis');
 var scale=chart('tcn').querySelector('.sc-scale');scale.value='60m';scale.dispatchEvent(new Event('change'));await pause();
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>chart(mode).querySelector('.sc-scale').value==='60m'),'axis unit change updates all four plots');
 ok(chart('integrated')._curationRangeSelection.ranges.length===1,'shared scale retains integrated selection');
 ok(chart('integrated')._curationRangeSelection.referencePeriod.from===referenceStart,'reference click selection survives scale changes');
 var sourceScroll=chart('step_time').querySelector('.sc-scroll');sourceScroll.scrollLeft=(sourceScroll.scrollWidth-sourceScroll.clientWidth)/3;await pause();
 function ratio(mode){var el=chart(mode).querySelector('.sc-scroll');return el.scrollLeft/(el.scrollWidth-el.clientWidth);}
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>Math.abs(ratio(mode)-1/3)<.002),'scrolling one model synchronizes all four');
 await new Promise(r=>setTimeout(r,100));ok(Math.abs(ratio('step_time')-1/3)<.002,'synchronized scroll has no feedback loop');
 var sensorScroll=chart('integrated').querySelectorAll('.sc-scroll')[1];sensorScroll.scrollLeft=(sensorScroll.scrollWidth-sensorScroll.clientWidth)*.6;await pause();
 ok(['integrated','tcn','step_time','cylinder'].every(mode=>Math.abs(ratio(mode)-.6)<.002),'sensor scroll also synchronizes model views');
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
 ok(shownScore('tcn').includes('이상점수 0.50'),'TCN retains original score');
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

 var sensorScale=chart('integrated').querySelector('.sensor-scale');sensorScale.value='30m';sensorScale.dispatchEvent(new Event('change'));await pause();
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
 ok(shownScore('tcn').includes('이상점수 0.50')&&panel('tcn').open,'other models stay visible when one is missing');

 chart('integrated').querySelector('.scatter-drag-clear').click();
 var cleared=chart('integrated')._curationRangeSelection;
 ok(cleared.ranges.length===0&&!cleared.analyzed,'clear all removes analysis ranges and results');
 ok(cleared.referenceRange===null&&cleared.referencePeriod===null,'clear all also removes mean comparison period');
 ok(fullRefClears===1,'clear all also clears full-analysis session REF');
 ok(!chart('integrated').querySelector('.scatter-reference-shade'),'clear all removes reference overlay');
 ok(chart('integrated').querySelector('.scatter-pick-mode').value==='analysis','clear all resets selection mode');
 drawScatter(box,data,box._opts);await pause();
 ok(!chart('integrated')._curationRangeSelection.referencePeriod&&!chart('integrated').querySelector('.scatter-reference-shade'),'cleared comparison period stays cleared after redraw');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack})}));
'''
html = '<!doctype html><meta charset="utf-8"><div id="drillTrendChart" style="width:740px"></div><script>' + js + setup + '</script>'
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
