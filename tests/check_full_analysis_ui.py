"""Fixture-only browser coverage of measured full analysis and REF controls."""
import argparse
import json
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--firefox', required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
source = (root/'src/app/static/index.html').read_text()
module = (root/'src/app/static/full_analysis.js').read_text()
helpers = source[source.index('var CHAMBER_COLORS='):source.index('function color(d)')]
helpers += source[source.index('var INTEGRATED_SCORE_MODE='):source.index('var SC_SENSOR_VIEW_STATE=')]
helpers += source[source.index('async function fetchTrendBatch('):source.index('// Match the existing server filename convention:')]
helpers += source[source.index('function sensorTrendEquipment('):source.index('function equipmentTrendColor(')]
helpers += source[source.index('var TREND_ROUTE_ORDER='):source.index('function syncTrendScroll(')]
setup = r'''
var SC_RULE=null,checks=0,opened=[],requests=[],metadataCalls=0,fixtureNow=Date.now(),waferHistory=[],rows={},badModel=false,fixtureRevision=0,revisionCalls=0;
localStorage.setItem('semes-full-analysis-custom-phases-v1',JSON.stringify([{id:'custom_previous',name:'이전 빌드 단계',from:1,to:2}]));
function ok(v,m){checks++;if(!v)throw Error(m);}
function switchView(){}function openWaferInDetail(id,date){opened.push({id:decodeURIComponent(id),date:date});}
var nativeFetch=window.fetch;
['EQ_A','EQ_B'].forEach(function(eq,e){['dsv1','dsv2'].forEach(function(ch,c){for(var i=0;i<12;i++){
 var p={tool:eq,chamber:ch,recipe:'A',wafer_id:eq+'_'+ch+'_'+i,ts:new Date(fixtureNow-1800000+i*60000).toISOString(),ratio:i===11?2:.2};waferHistory.push(p);
 var means={},mins={},stds={},peaks={},counts={};['T_950','P_950','S_950','d_001_PV','d_004_PV'].forEach(function(name,j){means[name]={};mins[name]={};stds[name]={};peaks[name]={};counts[name]={};for(var step=1;step<=5;step++){var v=10+e*20+c*5+step+i*.01+j+(i===11?100:0);means[name][step]=v;mins[name][step]=v-2;peaks[name][step]=v+2;stds[name][step]=1.25;counts[name][step]=step===3?1:3;}});
 rows[p.wafer_id]={wid:p.wafer_id,date:p.ts.slice(0,10),sensor_metrics:{mean:means,min:mins,std:stds,count:counts},peaks:peaks,step_timing:{steps:{1:{seconds:5},2:{seconds:7},3:{seconds:9},4:{seconds:11},5:{seconds:13}}},valve_phases:{version:2,status:i===10?'missing':'ok',steps:{supply:[0,1],wait:[2],process:[3,4],discharge:[5]}}};
}});});
waferHistory.sort((a,b)=>Date.parse(a.ts)-Date.parse(b.ts));
window.fetch=async function(url,opts){
 if(url==='/api/full-analysis/revision'){revisionCalls++;return {ok:true,json:async()=>({model_id:'fixture',revision:'fixture:'+fixtureRevision+':'+waferHistory.length,sensors:{recon_sensors:['T_950','P_950'],input_sensors:['T_950','P_950','S_950','V_950','d_001_PV','d_004_PV'],io:['V_950']}})};}
 if(url==='/api/ping-app')return {ok:true,json:async()=>({install_id:'fixture-install',build_id:'fixture-build'})};
 if(url.startsWith('/api/scatter?')){metadataCalls++;return {ok:true,json:async()=>({model_id:'fixture',points:waferHistory,rule:{bands:{warn:2,crit:3}}})};}
 if(url==='/api/sensors')return {ok:true,json:async()=>({recon_sensors:['T_950','P_950'],input_sensors:['T_950','P_950','S_950','V_950','d_001_PV','d_004_PV'],io:['V_950']})};
 if(url==='/api/scatter/step-times'){var req=JSON.parse(opts.body);requests.push(req);return {ok:true,json:async()=>({model_id:badModel?'wrong':req.model_id,wafers:req.wafers.map(p=>rows[p.wid])})};}
 return nativeFetch(url,opts);
};
function pause(){return new Promise(r=>setTimeout(r,80));}
async function waitFor(fn){for(var i=0;i<200;i++){if(fn())return;await new Promise(r=>setTimeout(r,25));}throw Error('timeout '+fn);}
function local(t){var d=new Date(t),p=n=>String(n).padStart(2,'0');return d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate())+'T'+p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds());}
document.getElementById('drillTrendChart')._opts={axisStart:new Date(fixtureNow-3600000).toISOString(),axisEnd:new Date(fixtureNow).toISOString()};
'''
checks = r'''
(async function(){
 await FullAnalysis.init();var app=document.getElementById('fullAnalysisApp');
 function sensorRow(){return app.querySelector('.fa-row[data-sensor="T_950"]');}
 ok(FullAnalysis.state.chartType==='scatter'&&app.querySelector('.fa-chart-type[data-chart-type="scatter"]').getAttribute('aria-pressed')==='true'&&!app.querySelector('.fa-boxplot'),'scatter is the default and box plot is an explicit option');
 function plotType(type){app.querySelector('.fa-chart-type[data-chart-type="'+type+'"]').click();}
 ok(!app.querySelector('.fa-chart-layout')&&FullAnalysis.state.chartLayout==='fit'&&app.querySelector('.fa-chart-width-status').textContent==='자동 너비','width selector is removed and graphs default to automatic width');
 function redrawCharts(){app.querySelector('.fa-stat[data-stat="'+FullAnalysis.state.stat+'"]').click();}
 ok(!FullAnalysis.state.customPhases.length&&!app.textContent.includes('이전 빌드 단계'),'previous-build common storage is not restored');
 ok(FullAnalysis.state.customStorageKey==='semes-full-analysis-custom-phases-v2:fixture-install:fixture-build','custom phases use install and build identity');

 var sidebar=app.querySelector('.fa-sidebar'),workspace=app.querySelector('.fa-workspace');
 ok(!!sidebar&&!!workspace,'analysis workspace and right selection sidebar exist');
 ok(!app.querySelector('.fa-sidebar-width')&&!app.textContent.includes('옵션 패널 너비'),'option panel width selection is removed');
 ok(app.querySelector('.fa-sidebar-toggle').getAttribute('aria-expanded')==='true'&&app.querySelector('.fa-sidebar-toggle').getAttribute('aria-controls')===sidebar.id,'panel toggle starts expanded and identifies its controlled panel');
 ok(sidebar.getBoundingClientRect().left>=workspace.getBoundingClientRect().right,'selection sidebar is to the right of analysis');
 ['.fa-equipments','.fa-equipment-chamber-choices','.fa-sensor-search','.fa-sensors'].forEach(function(selector){ok(sidebar.contains(app.querySelector(selector)),selector+' is in right sidebar');});
 ok(!app.querySelector('details,summary'),'selection sections have no individual collapse toggles');
 ok(sidebar.querySelectorAll('.fa-selection-section').length===4&&Array.from(sidebar.querySelectorAll('.fa-selection-section')).every(s=>s.getBoundingClientRect().height>0),'equipment, chamber and sensor sections always visible');

 ok(FullAnalysis.state.loaded&&FullAnalysis.state.display.current.length===24,'full analysis loads current equipment measured cohort');
 var initialMetadata=metadataCalls,initialBatches=requests.length,initialPhaseMisses=FullAnalysis.state.cacheStats.phaseMisses;app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);
 ok(metadataCalls===initialMetadata&&requests.length===initialBatches&&FullAnalysis.state.cacheStats.metadataHits>0,'repeated query checks revision but reuses both metadata and wafer summaries');
 ok(FullAnalysis.state.cacheStats.queryHits>0&&app.querySelector('.fa-status').textContent.includes('캐시 재사용'),'same query reuses cached cohort and reports cached data');

 ok(requests.every(r=>r.wafers.length<=64&&r.model_id==='fixture'),'bounded model-checked wafer batches');
 ok(!Array.from(app.querySelectorAll('.fa-sensors input')).some(c=>c.value==='V_950'),'valve channels excluded from sensor choices');
 var favoriteNames=()=>Array.from(app.querySelectorAll('.fa-sensor-favorite[aria-pressed="true"]')).map(b=>b.dataset.sensor).sort().join();
 ok(favoriteNames()==='P_950,T_950,__duration__,d_001_PV,d_004_PV','anomaly model reconstruction sensors are favorites by default');
 ok(app.querySelector('.fa-sensor-favorite[data-sensor="__duration__"][aria-pressed="true"]')&&!app.querySelector('.fa-sensor-favorite[data-sensor="V_950"]'),'duration is a default favorite while IO channels stay excluded');
 ['d_001_PV','__duration__'].forEach(function(name){app.querySelector('.fa-sensor-favorite[data-sensor="'+name+'"]').click();FullAnalysis.utils.restoreFavorites('fixture');ok(!FullAnalysis.utils.isFavorite(name),'auxiliary favorite removals persist');FullAnalysis.utils.restoreFavorites('other-model');ok(FullAnalysis.utils.isFavorite(name),'auxiliary favorites default on for other models');FullAnalysis.utils.restoreFavorites('fixture');app.querySelector('.fa-sensor-favorite[data-sensor="'+name+'"]').click();ok(FullAnalysis.utils.isFavorite(name),'auxiliary favorites can be restored');});
 var favoriteSelection=FullAnalysis.state.sensors.join(),favoriteRequests=requests.length;
 app.querySelector('.fa-sensor-favorite[data-sensor="T_950"]').click();app.querySelector('.fa-sensor-favorite[data-sensor="S_950"]').click();
 ok(favoriteNames()==='P_950,S_950,__duration__,d_001_PV,d_004_PV'&&FullAnalysis.state.sensors.join()===favoriteSelection,'stars change favorites without changing selected graphs');
 ok(requests.length===favoriteRequests,'favorite edits do not query measurements');
 FullAnalysis.utils.restoreFavorites('fixture');ok(!FullAnalysis.utils.isFavorite('T_950')&&FullAnalysis.utils.isFavorite('S_950'),'favorite overrides restore from persistent storage including default removal');
 FullAnalysis.utils.restoreFavorites('other-model');ok(FullAnalysis.utils.isFavorite('T_950')&&!FullAnalysis.utils.isFavorite('S_950'),'favorite edits are isolated by model');FullAnalysis.utils.restoreFavorites('fixture');
 ok(!app.querySelector('.fa-favorites-only')&&!app.textContent.includes('즐겨찾기만 보기'),'favorites-only control is removed');
 function favoriteFirst(){var labels=Array.from(app.querySelectorAll('.fa-sensors label[data-name]')),otherSeen=false;return labels.every(label=>{var favorite=label.dataset.sensorSection==='favorites';if(!favorite)otherSeen=true;return !favorite||!otherSeen;});}
 ok(favoriteFirst()&&Array.from(app.querySelectorAll('.fa-sensors label[data-name]')).slice(0,2).every(label=>label.dataset.sensorSection==='favorites'),'favorite sensors appear above every other sensor and duration');
 ok(Array.from(app.querySelectorAll('.fa-sensors label[data-name]')).every(label=>!label.hidden)&&app.querySelector('.fa-sensors input[value="T_950"]'),'nonfavorite sensors stay visible below favorites');
 var favoriteSearch=app.querySelector('.fa-sensor-search');favoriteSearch.value='S_950';favoriteSearch.dispatchEvent(new Event('input'));
 ok(app.querySelector('.fa-sensors input[value="P_950"]').parentNode.hidden&&!app.querySelector('.fa-sensors input[value="S_950"]').parentNode.hidden,'search filters favorite and other lists together');
 app.querySelector('.fa-sensors button').click();await waitFor(()=>!app.hasAttribute('aria-busy'));ok(FullAnalysis.state.sensors.join()==='S_950','select all respects current sensor search');
 favoriteSearch.value='';favoriteSearch.dispatchEvent(new Event('input'));
 app.querySelector('.fa-favorites-select').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.sensors.slice().sort().join()==='P_950,S_950,__duration__,d_001_PV,d_004_PV'&&app.querySelectorAll('.fa-row').length===5,'favorites selection displays exactly favorite sensor graphs');
 app.querySelector('.fa-sensor-favorite[data-sensor="T_950"]').click();app.querySelector('.fa-sensor-favorite[data-sensor="S_950"]').click();
 ok(favoriteNames()==='P_950,T_950,__duration__,d_001_PV,d_004_PV'&&favoriteFirst(),'star changes immediately regroup favorites at the top');
 app.querySelectorAll('.fa-sensors button')[1].click();app.querySelector('.fa-sensors input[value="T_950"]').click();app.querySelector('.fa-sensors input[value="__duration__"]').click();
 await waitFor(()=>app.querySelectorAll('.fa-row').length===2&&!app.hasAttribute('aria-busy'));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(app.querySelectorAll('.fa-row').length===2,'sensor and duration produce separate rows');
 ok(sensorRow().querySelector('.fa-row-type-toggle').textContent==='박스플롯'&&!app.textContent.includes('이 그래프만'),'individual scatter chart uses the short box-plot button label');
 ok(app.querySelectorAll('.fa-row')[0].querySelectorAll('.fa-stage').length===4,'four actual valve phases');
 ok(!app.querySelector('.fa-point[data-step]'),'points aggregate phases rather than individual steps');
 ok(!app.querySelector('.fa-ng-ring,.fa-outlier')&&!app.textContent.includes('정상 범위 밖')&&!app.textContent.includes('종합 점수 1 이상'),'anomaly marks and legends removed');
 ok(!app.querySelector('.fa-point[data-anomaly],.fa-ng-ring,.fa-outlier')&&!app.textContent.includes('평균 이탈'),'average-deviation calculation, markers and legend removed');
 ok(Array.from(sensorRow().querySelectorAll('.fa-point')).every(p=>p.getAttribute('fill')===chamberColor(p.dataset.chamber)),'every process uses the application chamber palette');
 ok(new Set(Array.from(sensorRow().querySelectorAll('.fa-point[data-chamber="dsv1"]')).map(p=>p.getAttribute('fill'))).size===1,'one chamber keeps one color across all processes');
 ok(Array.from(app.querySelectorAll('.fa-chamber-legend')).every(el=>el.style.color===getComputedStyle(sensorRow().querySelector('.fa-point[data-chamber="'+el.dataset.chamber+'"]')).fill),'chamber legend matches actual plotted colors');
 ok(!sensorRow().querySelector('[data-fa-wafer] title').textContent.includes('기준 평균'),'point tooltips do not show deviation metadata');
 ok(sensorRow().querySelectorAll('.fa-stage[data-phase="process"] .fa-point').length===22,'one process point per wafer even with two process steps');
 ok(Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)===13.75,'process mean uses unequal sample counts across steps');
 ok(sensorRow().querySelector('.fa-stage[data-phase="process"] .fa-step-range').textContent.includes('스텝 3–4'),'process step range displayed without individual step cells');
 ok(!sensorRow().querySelector('[data-fa-wafer] title').textContent.includes('종합 점수'),'tooltip contains phase measurements without composite score');
 var durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();await waitFor(()=>durationRow.querySelector('.fa-point[data-phase="process"]'));ok(Number(durationRow.querySelector('.fa-point[data-phase="process"]').dataset.value)===20,'process duration sums steps three and four');
 ok(app.querySelector('.fa-status').textContent.includes('미확인 2매'),'missing valve phases reported');

 // Axis controls belong to each sensor and update only the display, including zoom.
 var axisRequests=requests.length,axisRaw=JSON.stringify(FullAnalysis.state.display.cache);
 function domain(row){return Array.from(row.querySelectorAll('.fa-stage')).map(p=>[Number(p.dataset.yMin),Number(p.dataset.yMax)]);}
 function sameDomain(row,lo,hi){return domain(row).every(p=>p[0]===lo&&p[1]===hi);}
 function axisApply(row,lo,hi){var form=row.querySelector('.fa-y-controls');form.querySelector('.fa-y-min').value=lo;form.querySelector('.fa-y-max').value=hi;form.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));}
 var durationDomain=JSON.stringify(domain(durationRow));axisApply(sensorRow(),'-5','50');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(sameDomain(sensorRow(),-5,50),'sensor manual range is shared by all selected phases');
 durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();await waitFor(()=>durationRow.querySelector('.fa-svg'));
 ok(JSON.stringify(domain(durationRow))===durationDomain,'one sensor range does not change another graph');
 var clipped=Array.from(sensorRow().querySelectorAll('.fa-point')).find(p=>Number(p.dataset.value)>50);
 ok(clipped&&Number(clipped.getAttribute('cy'))<68&&clipped.closest('.fa-plot-points').getAttribute('clip-path').startsWith('url(#faYClip'),'out-of-range values remain unchanged and are clipped within the plot');
 axisApply(sensorRow(),'10','-10');ok(sameDomain(sensorRow(),-5,50)&&sensorRow().querySelector('.fa-y-status').textContent.includes('작아야'),'reversed limits show an error without changing the active range');
 axisApply(sensorRow(),'','10');ok(sameDomain(sensorRow(),-5,50)&&sensorRow().querySelector('.fa-y-status').textContent.includes('모두 입력'),'incomplete limits keep the previous range');
 app.querySelector('.fa-stat[data-stat="max"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(sensorRow().querySelector('.fa-y-min').value===''&&!sameDomain(sensorRow(),-5,50),'each statistic starts with an independent automatic range');
 app.querySelector('.fa-stat[data-stat="mean"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(sameDomain(sensorRow(),-5,50)&&sensorRow().querySelector('.fa-y-min').value==='-5','returning to the statistic restores its sensor range');
 var phaseBeforeAxis=app.querySelector('.fa-phases input[value="wait"]');phaseBeforeAxis.click();phaseBeforeAxis.click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(sameDomain(sensorRow(),-5,50),'phase changes preserve the manual range');
 sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-y-controls'));
 ok(sameDomain(document.querySelector('.fa-zoom'),-5,50),'zoom starts with the sensor manual range');
 axisApply(document.querySelector('.fa-zoom'),'-10','80');
 ok(sameDomain(document.querySelector('.fa-zoom'),-10,80)&&sameDomain(sensorRow(),-10,80),'editing zoom axes updates base graph and zoom together');
 ok(JSON.stringify(FullAnalysis.state.display.cache)===axisRaw&&requests.length===axisRequests,'axis edits never refetch or modify measurements');
 document.querySelector('.fa-zoom .fa-y-reset').click();
 ok(document.querySelector('.fa-zoom .fa-y-min').value===''&&sensorRow().querySelector('.fa-y-min').value===''&&!sameDomain(sensorRow(),-10,80),'automatic reset updates both views');
 document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));
 var reference=waferHistory.filter(p=>p.tool==='EQ_B'&&p.chamber==='dsv1').slice(0,6);
 FullAnalysis.saveRef({from:reference[0].ts,to:reference[5].ts,points:reference},'fixture');
 await waitFor(()=>FullAnalysis.state.display.reference.length===6&&!app.hasAttribute('aria-busy'));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(JSON.parse(sessionStorage.getItem('semes-full-analysis-ref-v1')).groups[0].equipment==='EQ_B','single REF saved to session storage');
 ok(app.querySelector('.fa-ref-label').textContent.includes('EQ_B'),'REF provenance visible');
 ok(app.querySelector('.fa-row-head').textContent.includes('동일 설비·챔버 REF 없음'),'missing matching REF explicitly labelled');
 ok(!sensorRow().querySelector('.fa-point[data-reference="true"]'),'unmatched REF contributes no plotted wafers');
 ok(!sensorRow().querySelector('.fa-chamber-segment[data-equipment="EQ_A"][data-reference="true"]'),'REF from another equipment is never substituted');
 var firstRow=sensorRow(),phase=firstRow.querySelector('.fa-stage[data-phase="supply"]');
 ok(Number(phase.dataset.yMin)<11&&Number(phase.dataset.yMax)>31,'phase Y domain includes selected measurements even when REF does not match');
 ['max','min','std','mean'].forEach(function(stat){var before=requests.length;app.querySelector('.fa-stat[data-stat="'+stat+'"]').click();ok(requests.length===before,'stat switch reuses measurements');});
 app.querySelector('.fa-stat[data-stat="std"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point[data-phase="supply"]'));
 ok(Number(sensorRow().querySelector('.fa-point[data-phase="supply"]').dataset.value)===1.25,'population std from measured summary');
 ok(Math.abs(Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)-Math.sqrt(1.75))<1e-9,'process std pools within and between step variance');
 app.querySelector('.fa-stat[data-stat="mean"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point[data-phase="supply"]'));
 var phaseCheck=app.querySelector('.fa-phases input[value="wait"]');phaseCheck.click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(!app.querySelector('.fa-stage[data-phase="wait"]'),'phase toggle removes just selected phase');phaseCheck.click();
 sensorRow().scrollIntoView();await waitFor(()=>app.querySelectorAll('.fa-svg').length===2);await pause();
 var scrollers=app.querySelectorAll('.fa-chart-scroll');scrollers[0].scrollLeft=300;await pause();
 ok(Math.abs(scrollers[0].scrollLeft/(scrollers[0].scrollWidth-scrollers[0].clientWidth)-scrollers[1].scrollLeft/(scrollers[1].scrollWidth-scrollers[1].clientWidth))<.01,'row scrolling synchronized');
 var shown=app.querySelector('.fa-point').closest('[data-fa-wafer]');shown.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened.length===1&&opened[0].id.indexOf('EQ_')===0,'measured point opens wafer detail');
 var search=app.querySelector('.fa-sensor-search');search.value='T_950';search.dispatchEvent(new Event('input'));ok(app.querySelector('.fa-sensors input[value="P_950"]').parentNode.hidden,'sensor search filters choices');search.value='';search.dispatchEvent(new Event('input'));
 var memoMisses=FullAnalysis.state.cacheStats.phaseMisses,memoHits=FullAnalysis.state.cacheStats.phaseHits;redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(FullAnalysis.state.cacheStats.phaseMisses===memoMisses&&FullAnalysis.state.cacheStats.phaseHits>memoHits,'redrawing an unchanged chart reuses calculated phase values');
 var reqBefore=requests.length,scopeFetch=window.fetch,scopeRequests=0,scopeCache=FullAnalysis.state.display.cache;
 window.fetch=async function(){scopeRequests++;throw Error('DSV removal must not access the server');};
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv2"]').click();
 ok(FullAnalysis.state.display.current.length===12&&!app.hasAttribute('aria-busy'),'DSV deselection removes its cohort immediately');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));await new Promise(r=>setTimeout(r,300));
 ok(scopeRequests===0&&requests.length===reqBefore&&FullAnalysis.state.display.cache===scopeCache,'DSV deselection makes zero requests and retains measured cache even with server offline');
 ok(!sensorRow().querySelector('.fa-chamber-segment[data-chamber="dsv2"]'),'deselected DSV graph disappears immediately');window.fetch=scopeFetch;
 ok(!app.querySelector('.fa-equipment')&&!app.textContent.includes('기준 설비')&&!app.textContent.includes('비교 설비'),'equipment selection has no primary or comparison roles');
 app.querySelector('.fa-equipments input[value="EQ_B"]').click();await waitFor(()=>FullAnalysis.state.display.current.length===36);ok(app.querySelectorAll('.fa-row').length===2,'adding equipment extends existing sensor rows horizontally');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var phaseGroups=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block'));ok(phaseGroups.map(g=>g.dataset.equipment).join()==='EQ_A,EQ_B','equipment blocks share the same phase row');
 var segments=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-reference="false"]'));
 ok(segments.map(g=>g.dataset.equipment+':'+g.dataset.chamber).join()==='EQ_A:dsv1,EQ_B:dsv1,EQ_B:dsv2','equipment chambers are laid out side by side in selection order');
 ok(segments.every((g,i)=>!i||Number(g.querySelector('rect').getAttribute('x'))>Number(segments[i-1].querySelector('rect').getAttribute('x'))),'all selected equipment columns progress to the right');
 ok(segments.every(g=>Array.from(g.querySelectorAll('[data-fa-wafer] title')).every(t=>t.textContent.includes(g.dataset.equipment+' · '+g.dataset.chamber))),'equipment chamber columns contain only their own measured wafers');
 var matchingRefs=Array.from(sensorRow().querySelectorAll('.fa-chamber-segment[data-reference="true"]'));ok(matchingRefs.length===4&&matchingRefs.every(g=>g.dataset.equipment==='EQ_B'&&g.dataset.chamber==='dsv1'),'matching REF appears only in its own equipment and chamber across all phases');
 ok(matchingRefs.every(g=>Array.from(g.querySelectorAll('[data-fa-wafer] title')).every(t=>t.textContent.includes('EQ_B · dsv1'))),'REF wafer provenance matches every plotted REF column');
 ok(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"]').length===1,'all equipment in a phase share one Y domain');
 var scopeRacePoint=FullAnalysis.state.display.current[0],scopeRaceKey=JSON.stringify([scopeRacePoint.ts.slice(0,10),scopeRacePoint.wafer_id]);delete FullAnalysis.state.source._stepTimingRows[scopeRaceKey];
 var scopeRaceFetch=window.fetch,releaseScopeRace,scopeRaceStarted=false,scopeRaceGate=new Promise(r=>{releaseScopeRace=r;});
 window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'){scopeRaceStarted=true;await scopeRaceGate;}return scopeRaceFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>scopeRaceStarted);

 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display.current.length===24);
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(Array.from(sensorRow().querySelectorAll('.fa-equipment-block[data-equipment="EQ_B"] .fa-chamber-segment[data-reference="false"]')).every(g=>g.dataset.chamber==='dsv2'),'equipment chamber selection filters only its own columns');
 releaseScopeRace();await pause();window.fetch=scopeRaceFetch;
 ok(!FullAnalysis.state.display.current.some(p=>p.tool==='EQ_B'&&p.chamber==='dsv1')&&!app.hasAttribute('aria-busy'),'in-flight response cannot resurrect a deselected DSV');

 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display.current.length===36);
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(FullAnalysis.state.equipmentChambers.EQ_B.join()==='dsv1,dsv2','reselecting a chamber sorts selection rather than appending click order');
 ok(Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block[data-equipment="EQ_B"] .fa-chamber-segment[data-reference="false"]')).map(g=>g.dataset.chamber).join()==='dsv1,dsv2','rendered chambers remain sorted after reverse selection');
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display.current.length===24);
 var bulkScopeCalls=revisionCalls;app.querySelectorAll('.fa-equipment-chambers[data-equipment="EQ_B"] button')[1].click();await waitFor(()=>FullAnalysis.state.display.current.length===12);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(!sensorRow().querySelector('.fa-equipment-block[data-equipment="EQ_B"]'),'clearing equipment chambers removes its horizontal block');ok(revisionCalls===bulkScopeCalls,'clearing all DSV selections skips the revision query too');
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display.current.length===24);ok(app.querySelectorAll('.fa-row').length===2,'reselecting equipment chamber restores columns without adding rows');
 app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);ok(FullAnalysis.state.equipmentChambers.EQ_B.join()==='dsv1','refresh preserves per-equipment chamber selection');
 app.querySelector('.fa-ref-edit').click();var editor=app.querySelector('.fa-ref-editor');
 editor.querySelector('.fa-r-previous').click();ok(Date.parse(editor.querySelector('.fa-r-to').value)===Date.parse(app.querySelector('.fa-from').value),'previous same length shortcut');
 editor.querySelector('.fa-r-day').click();ok(Date.parse(editor.querySelector('.fa-r-from').value)===Date.parse(app.querySelector('.fa-from').value)-86400000,'day-before REF shortcut');
 editor.querySelector('.fa-r-week').click();ok(Date.parse(editor.querySelector('.fa-r-from').value)===Date.parse(app.querySelector('.fa-from').value)-604800000,'week-before REF shortcut');
 var select=editor.querySelector('.fa-r-equipment');select.value='EQ_A';select.dispatchEvent(new Event('change'));
 editor.querySelectorAll('.fa-ref-chambers button')[1].click();editor.querySelector('.fa-r-save').click();ok(editor.querySelector('.fa-r-status').textContent.includes('챔버'),'REF empty chamber selection rejected');
 editor.querySelector('.fa-ref-chambers input[value="dsv1"]').click();
 var own=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1');editor.querySelector('.fa-r-from').value=local(Date.parse(own[0].ts)-1000);editor.querySelector('.fa-r-to').value=local(Date.parse(own[5].ts)+1000);editor.querySelector('.fa-r-save').click();
 await waitFor(()=>FullAnalysis.getRef().groups[0].equipment==='EQ_A'&&editor.hidden);
 ok(FullAnalysis.getRef().groups[0].chambers.join()==='dsv1','manual REF preserves explicit equipment and chamber');
 app.querySelector('.fa-use-ref').click();await waitFor(()=>!FullAnalysis.state.display.useRef);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(!app.querySelector('.fa-point[data-reference="true"]'),'REF comparison toggle hides reference');app.querySelector('.fa-use-ref').click();await waitFor(()=>FullAnalysis.state.display.useRef);
 var beforeClearCurrent=FullAnalysis.state.display.current,beforeClearCache=FullAnalysis.state.display.cache,beforeClearSelection=FullAnalysis.state.selection,clearFetch=window.fetch,clearRequests=0;
 window.fetch=async function(){clearRequests++;throw Error('REF clear must not access the server');};
 app.querySelector('.fa-ref-clear').click();
 ok(!FullAnalysis.getRef()&&FullAnalysis.state.display.reference.length===0&&!FullAnalysis.state.display.ref,'REF clears synchronously without waiting for a query');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));await new Promise(r=>setTimeout(r,300));
 ok(clearRequests===0&&!app.hasAttribute('aria-busy')&&!sensorRow().querySelector('.fa-chamber-segment[data-reference="true"]'),'REF clear removes graphs with zero network requests even when the server is unavailable');
 ok(FullAnalysis.state.display.current===beforeClearCurrent&&FullAnalysis.state.display.cache===beforeClearCache&&FullAnalysis.state.selection===beforeClearSelection,'REF clear preserves current cohort, measurements and selection');
 window.fetch=clearFetch;ok(!sessionStorage.getItem('semes-full-analysis-ref-v1'),'REF clear removes session record');
 // A query already fetching measurements must not resurrect a cleared REF.
 FullAnalysis.saveRef({from:reference[0].ts,to:reference[5].ts,points:reference},'fixture');await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.reference.length===6);
 var racePoint=FullAnalysis.state.display.current[0],raceKey=JSON.stringify([racePoint.ts.slice(0,10),racePoint.wafer_id]);delete FullAnalysis.state.source._stepTimingRows[raceKey];
 var raceFetch=window.fetch,releaseRefRace,refRaceStarted=false,refRaceGate=new Promise(r=>{releaseRefRace=r;});
 window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'){refRaceStarted=true;await refRaceGate;}return raceFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>refRaceStarted);app.querySelector('.fa-ref-clear').click();
 ok(!FullAnalysis.state.display.reference.length,'REF clears immediately during an in-flight query');releaseRefRace();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(!FullAnalysis.state.display.ref&&!FullAnalysis.state.display.reference.length&&!FullAnalysis.getRef(),'in-flight query cannot restore cleared REF');window.fetch=raceFetch;

 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));sensorRow().querySelector('button').click();var zoom=document.querySelector('.fa-zoom');ok(zoom&&zoom.getAttribute('role')==='dialog'&&zoom.querySelector('svg'),'row zoom opens measured SVG');
 var downloads=[],anchorClick=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){if(this.download)downloads.push({name:this.download,href:this.href});else anchorClick.call(this);};
 zoom.querySelector('.fa-save-image').click();await waitFor(()=>downloads.length);ok(downloads[0].name.endsWith('.png')&&downloads[0].href.startsWith('data:image/png'),'row export creates actual PNG');HTMLAnchorElement.prototype.click=anchorClick;
 zoom.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));ok(!document.querySelector('.fa-zoom'),'zoom closes with escape');
 ok(app.querySelector('.fa-recipe').value==='','recipe filter defaults to all');
 var recipePoints=[];waferHistory.slice().filter(p=>p.wafer_id.endsWith('_0')||p.wafer_id.endsWith('_1')||p.wafer_id.endsWith('_2')||p.wafer_id.endsWith('_3')||p.wafer_id.endsWith('_4')||p.wafer_id.endsWith('_5')).forEach(function(p){var b=Object.assign({},p,{wafer_id:p.wafer_id+'_B',recipe:'B',ts:new Date(Date.parse(p.ts)+500).toISOString()});recipePoints.push(b);rows[b.wafer_id]=Object.assign({},rows[p.wafer_id],{wid:b.wafer_id,date:b.ts.slice(0,10)});});waferHistory.push(...recipePoints);
 app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);
 ok(Array.from(app.querySelector('.fa-recipe').options).map(o=>o.value).join()===',A,B','recipe list comes from loaded metadata');
 var scopeBefore=JSON.stringify([FullAnalysis.state.equipmentChambers,FullAnalysis.state.equipments,FullAnalysis.state.sensors]);
 app.querySelector('.fa-recipe').value='B';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.current.length===12);
 ok(FullAnalysis.state.display.current.every(p=>p.recipe==='B'),'selected recipe filters primary and comparison equipment');
 ok(JSON.stringify([FullAnalysis.state.equipmentChambers,FullAnalysis.state.equipments,FullAnalysis.state.sensors])===scopeBefore,'recipe change preserves sensors equipment and chambers');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(sensorRow().querySelector('.fa-row-head').textContent.includes('레시피 B'),'displayed graph labels selected recipe');
 var beforeRecipeSwitch=requests.length;app.querySelector('.fa-recipe').value='A';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display.recipe==='A');ok(requests.length===beforeRecipeSwitch&&FullAnalysis.state.display.current.length===24,'recipe switch reuses measured cache');
 var bRef=recipePoints.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1');FullAnalysis.saveRef({from:bRef[0].ts,to:bRef[5].ts,points:bRef},'fixture');await waitFor(()=>FullAnalysis.state.display.ref&&FullAnalysis.state.display.ref.recipes[0]==='B');
 ok(FullAnalysis.state.display.reference.length===0&&FullAnalysis.getRef().recipes[0]==='B','recipe filter intersects saved REF scope without rewriting it');
 app.querySelector('.fa-recipe').value='B';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.reference.length===6);
 ok(FullAnalysis.state.display.reference.every(p=>p.recipe==='B'),'REF and current cohorts use selected recipe');
 app.querySelector('.fa-ref-edit').click();var recipeEditor=app.querySelector('.fa-ref-editor');recipeEditor.querySelector('.fa-r-from').value=local(Date.parse(bRef[0].ts)-1000);recipeEditor.querySelector('.fa-r-to').value=local(Date.parse(bRef[5].ts)+1000);recipeEditor.querySelector('.fa-r-save').click();await waitFor(()=>recipeEditor.hidden&&!app.hasAttribute('aria-busy'));ok(FullAnalysis.getRef().recipes.join()==='B','manual REF captures active recipe');
 var withRecipes=waferHistory.slice();waferHistory=waferHistory.filter(p=>p.recipe!=='B');app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);
 ok(FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.current.length===0&&app.querySelector('.fa-recipe option:checked').textContent.includes('자료 없음'),'vanished recipe never silently widens query to all');
 waferHistory=withRecipes;app.querySelector('.fa-recipe').value='';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled&&FullAnalysis.state.display.recipe==='');ok(FullAnalysis.state.display.current.length===36,'all recipes restores all matching equipment chamber data');
 FullAnalysis.clearRef();await waitFor(()=>FullAnalysis.state.display.reference.length===0);
 var thirdChamber=waferHistory.filter(p=>p.recipe==='A'&&p.chamber==='dsv1').map(function(p){var third=Object.assign({},p,{wafer_id:p.wafer_id+'_third',chamber:'dsv3'});rows[third.wafer_id]=Object.assign({},rows[p.wafer_id],{wid:third.wafer_id});return third;});waferHistory.push(...thirdChamber);app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);
 ['EQ_A','EQ_B'].forEach(e=>app.querySelectorAll('.fa-equipment-chambers[data-equipment="'+e+'"] button')[0].click());await waitFor(()=>FullAnalysis.state.display.groups.every(g=>g.chambers.length===3));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var six=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-reference="false"]'));ok(six.map(g=>g.dataset.equipment+':'+g.dataset.chamber).join()==='EQ_A:dsv1,EQ_A:dsv2,EQ_A:dsv3,EQ_B:dsv1,EQ_B:dsv2,EQ_B:dsv3','A 1 2 3 then B 1 2 3 all appear in one horizontal comparison');
 app.querySelectorAll('.fa-equipments button')[1].click();await waitFor(()=>FullAnalysis.state.display.current.length===0&&app.querySelectorAll('.fa-row').length===0);app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);ok(FullAnalysis.state.equipments.length===0&&!app.querySelector('.fa-row'),'clear all equipment remains empty after refresh');
 app.querySelector('.fa-equipments input[value="EQ_B"]').click();app.querySelector('.fa-equipments input[value="EQ_A"]').click();await waitFor(()=>FullAnalysis.state.display.groups.length===2&&FullAnalysis.state.display.groups[0].equipment==='EQ_B');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block')).map(g=>g.dataset.equipment).join()==='EQ_B,EQ_A','equipment click order controls horizontal order');

 // Named ranges are saved, selected and used for measured statistics and duration.
 function fillCustom(name,from,to){app.querySelector('.fa-custom-name').value=name;app.querySelector('.fa-custom-from').value=from;app.querySelector('.fa-custom-to').value=to;app.querySelector('.fa-custom-save').click();}
 var callsBeforeCustom=requests.length;fillCustom('안정화',3,4);
 var customId=FullAnalysis.state.customPhases[0].id;
 ok(JSON.parse(localStorage.getItem(FullAnalysis.state.customStorageKey))[0].name==='안정화','named custom range persists in browser storage');
 ok(sidebar.contains(app.querySelector('.fa-custom-phase-form'))&&!app.querySelector('details'),'custom editor stays visible in right sidebar without toggles');
 ok(app.querySelector('.fa-phases input[value="'+customId+'"]').checked,'new saved range is selected immediately');
 app.querySelectorAll('.fa-phases input').forEach(c=>{if(c.value!==customId&&c.checked)c.click();});app.querySelector('.fa-stat[data-stat="mean"]').click();
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-stage[data-phase="'+customId+'"] .fa-point'));
 var customStage=sensorRow().querySelector('.fa-stage'),customOriginal=Array.from(customStage.querySelectorAll('[data-fa-wafer]')).find(e=>JSON.parse(e.dataset.faWafer)[1]==='EQ_B_dsv1_0');
 ok(sensorRow().querySelectorAll('.fa-stage').length===1&&Number(customOriginal.querySelector('.fa-point').dataset.value)===33.75,'custom range uses weighted step 3–4 mean instead of automatic phases');
 ok(customStage.querySelector('.fa-step-range').textContent.includes('스텝 3–4'),'saved range is written under chamber graphs');
 ok(Array.from(customStage.querySelectorAll('[data-fa-wafer]')).some(e=>JSON.parse(e.dataset.faWafer)[1]==='EQ_B_dsv1_10'),'manual ranges work when automatic valve-phase detection is unavailable');
 var customDuration=app.querySelector('.fa-row[data-sensor="__duration__"]');customDuration.scrollIntoView();await waitFor(()=>customDuration.querySelector('.fa-point'));
 ok(Number(customDuration.querySelector('.fa-point').dataset.value)===20,'custom duration sums the full selected step range');
 ok(requests.length===callsBeforeCustom,'adding and selecting custom phases reuses stored measurements');

 var customRef=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1'&&p.recipe==='A').slice(0,6);FullAnalysis.saveRef({from:customRef[0].ts,to:customRef[5].ts,points:customRef},'fixture');
 await waitFor(()=>FullAnalysis.state.display.reference.length===6);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point[data-reference="true"]'));
 ok(Number(sensorRow().querySelector('.fa-point[data-reference="true"]').dataset.value)===13.75,'REF applies the same saved custom range and weighted mean');
 var oldCustomSnapshot=FullAnalysis.utils.phaseCatalog().find(p=>p[0]===customId),rawCustom=FullAnalysis.state.display.cache[JSON.stringify([waferHistory.find(p=>p.wafer_id==='EQ_B_dsv1_0').ts.slice(0,10),'EQ_B_dsv1_0'])];
 app.querySelector('.fa-custom-edit').click();fillCustom('안정화 수정',4,5);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 var changedCustom=Array.from(sensorRow().querySelectorAll('[data-fa-wafer]')).find(e=>JSON.parse(e.dataset.faWafer)[1]==='EQ_B_dsv1_0');
 ok(Number(changedCustom.querySelector('.fa-point').dataset.value)===34.5,'editing saved range refreshes the chart using new steps');
 ok(FullAnalysis.utils.phaseValue(rawCustom,'T_950',oldCustomSnapshot,'mean')===33.75,'existing graph snapshots retain their original range after edits');
 var savedBeforeInvalid=localStorage.getItem(FullAnalysis.state.customStorageKey);app.querySelector('.fa-custom-edit').click();fillCustom('잘못된 범위',5,4);
 ok(localStorage.getItem(FullAnalysis.state.customStorageKey)===savedBeforeInvalid&&app.querySelector('.fa-custom-status').textContent.includes('시작'),'invalid reversed range cannot overwrite saved definition');
 fillCustom('<img src=x onerror=alert(1)>',4,5);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(!app.querySelector('img')&&app.querySelector('.fa-legend').textContent.includes('<img src=x onerror=alert(1)>'),'custom names are rendered as text in labels and SVG');
 app.querySelector('.fa-custom-new').click();fillCustom('<img src=x onerror=alert(1)>',1,2);ok(FullAnalysis.state.customPhases.length===1&&app.querySelector('.fa-custom-status').textContent.includes('같은 이름'),'duplicate names rejected without adding another phase');
 await new Promise((resolve,reject)=>{var script=document.createElement('script');script.src='/static/full_analysis.js';script.onload=resolve;script.onerror=reject;document.body.appendChild(script);});await FullAnalysis.init();
 ok(FullAnalysis.state.customPhases.length===1&&FullAnalysis.state.customPhases[0].from===4&&FullAnalysis.state.customPhases[0].to===5,'saved ranges survive module reload and reinitialization');
 ok(!!app.querySelector('.fa-phases input[value="'+customId+'"]'),'restored range is available to select after reopening');

 var nativeStorageSet=Storage.prototype.setItem;Storage.prototype.setItem=function(k,v){if(k===FullAnalysis.state.customStorageKey)throw Error('storage blocked');return nativeStorageSet.call(this,k,v);};
 app.querySelector('.fa-custom-new').click();fillCustom('저장 실패',1,2);ok(FullAnalysis.state.customPhases.length===1&&app.querySelector('.fa-custom-status').textContent.includes('저장하지 못'),'blocked persistence does not report success or add an unsaved phase');Storage.prototype.setItem=nativeStorageSet;
 app.querySelector('.fa-custom-delete').click();ok(!FullAnalysis.state.customPhases.length&&!app.querySelector('.fa-phases input[value="'+customId+'"]')&&JSON.parse(localStorage.getItem(FullAnalysis.state.customStorageKey)).length===0,'deleting phase removes stored definition and its selection');

 // Every graph and an open zoom follow the same option selection.
 app.querySelectorAll('.fa-sensors button')[1].click();app.querySelector('.fa-sensors input[value="T_950"]').click();app.querySelector('.fa-sensors input[value="__duration__"]').click();
 await waitFor(()=>!app.hasAttribute('aria-busy')&&app.querySelectorAll('.fa-row').length===2);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var optionsCalls=requests.length;sensorRow().querySelector('.fa-row-head button').click();
 app.querySelector('.fa-stat[data-stat="max"]').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point[data-phase="supply"]'));
 ok(Number(document.querySelector('.fa-zoom .fa-point[data-phase="supply"]').dataset.value)===Number(sensorRow().querySelector('.fa-point[data-phase="supply"]').dataset.value),'open zoom and base graph share current statistic');
 ok(document.querySelector('.fa-zoom [data-fa-wafer] title').textContent.includes('최대'),'zoom tooltip reflects changed statistic');
 var syncedPhase=app.querySelector('.fa-phases input[value="wait"]');syncedPhase.click();
 ok(!app.querySelector('.fa-stage[data-phase="wait"]')&&!document.querySelector('.fa-zoom .fa-stage[data-phase="wait"]')&&!app.querySelector('.fa-legend').textContent.includes('대기'),'phase option updates all graphs, zoom and legend together');
 syncedPhase.click();app.querySelector('.fa-stat[data-stat="mean"]').click();
 ok(requests.length===optionsCalls,'statistic and phase synchronization do not refetch measurements');
 var zoomScroll=document.querySelector('.fa-zoom-scroll');zoomScroll.scrollLeft=zoomScroll.scrollWidth*.4;zoomScroll.dispatchEvent(new Event('scroll'));await pause();
 var zoomFraction=zoomScroll.scrollLeft/(zoomScroll.scrollWidth-zoomScroll.clientWidth);ok(Array.from(app.querySelectorAll('.fa-chart-scroll')).every(el=>Math.abs(el.scrollLeft/Math.max(1,el.scrollWidth-el.clientWidth)-zoomFraction)<.01),'zoom scrolling synchronizes every base graph');
 var previousCount=FullAnalysis.state.display.current.length,newFrom=local(fixtureNow-25*60000);app.querySelector('.fa-from').value=newFrom;newFrom=app.querySelector('.fa-from').value;app.querySelector('.fa-from').dispatchEvent(new Event('change'));
 var appliedFrom=FullAnalysis.state.display.from,periodCalls=metadataCalls,periodRequests=requests.length;await new Promise(r=>setTimeout(r,300));
 ok(FullAnalysis.state.display.from===appliedFrom&&metadataCalls===periodCalls&&requests.length===periodRequests&&!app.hasAttribute('aria-busy'),'editing dates does not query or replace displayed results');
 app.querySelector('.fa-sensors input[value="P_950"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.from===appliedFrom&&app.querySelector('.fa-from').value===newFrom,'sensor changes reuse applied period and preserve pending dates');
 app.querySelector('.fa-sensors input[value="P_950"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 app.querySelector('.fa-query').click();
 await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.from===newFrom);
 ok(FullAnalysis.state.display.current.length<previousCount&&FullAnalysis.state.display.current.every(p=>Date.parse(p.ts)>=Date.parse(newFrom)),'query button applies edited dates to all cohorts');
 ok(document.querySelector('.fa-zoom .fa-svg').textContent.includes(newFrom.replace('T',' ')),'zoom period label updates with query option');
 var quickFrom=FullAnalysis.state.display.from,quickTo=FullAnalysis.state.display.to,quickCalls=metadataCalls,quickRequests=requests.length;
 app.querySelector('.fa-quick[data-range="7d"]').click();await new Promise(r=>setTimeout(r,300));
 ok(FullAnalysis.state.display.from===quickFrom&&FullAnalysis.state.display.to===quickTo&&metadataCalls===quickCalls&&requests.length===quickRequests,'quick date buttons also wait for the query button');
 await FullAnalysis.init();ok(Date.parse(FullAnalysis.state.display.from)===Date.parse(quickFrom)&&Date.parse(FullAnalysis.state.display.to)===Date.parse(quickTo),'reopening the tab keeps the applied period while dates are pending');
 app.querySelector('.fa-from').value=quickFrom;app.querySelector('.fa-to').value=quickTo;

 app.querySelector('.fa-sensors input[value="T_950"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(!document.querySelector('.fa-zoom')&&!sensorRow(),'removing selected sensor closes obsolete zoom automatically');
 app.querySelector('.fa-sensors input[value="T_950"]').click();app.querySelector('.fa-from').value=local(fixtureNow-3600000);app.querySelector('.fa-from').dispatchEvent(new Event('change'));app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy')&&!!sensorRow());
 // An old in-flight response must not repaint a previous selection during debounce.
 var priorDisplay=FullAnalysis.state.display,pendingPoint=priorDisplay.current[0],pendingKey=JSON.stringify([pendingPoint.ts.slice(0,10),pendingPoint.wafer_id]);delete FullAnalysis.state.source._stepTimingRows[pendingKey];
 var syncFetch=window.fetch,releaseOld,oldStarted=false,gateOnce=true;window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'&&gateOnce){gateOnce=false;oldStarted=true;await new Promise(r=>releaseOld=r);}return syncFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>oldStarted);
 var syncRecipe=app.querySelector('.fa-recipe');syncRecipe.value='A';syncRecipe.dispatchEvent(new Event('change'));releaseOld();await pause();
 ok(FullAnalysis.state.display===priorDisplay,'superseded response cannot repaint stale options before next query');
 await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.recipe==='A');window.fetch=syncFetch;
 syncRecipe.value='';syncRecipe.dispatchEvent(new Event('change'));await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.recipe==='');

 var beforeLayoutRequests=requests.length;app.querySelectorAll('.fa-phases input').forEach(c=>{if(c.checked&&c.value!=='process')c.click();});
 sidebar=app.querySelector('.fa-sidebar');workspace=app.querySelector('.fa-workspace');
 redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));await pause();
 var fittedPlot=sensorRow().querySelector('.fa-chart-scroll'),fittedSvg=fittedPlot.querySelector('.fa-svg');
 function readableColumns(plot){return Array.from(plot.querySelectorAll('.fa-chamber-segment>rect')).every(r=>Number(r.getAttribute('width'))>=240);}
 ok(readableColumns(fittedPlot),'automatic layout keeps each chamber and REF column at least 240px wide');
 ok(fittedPlot.scrollWidth>fittedPlot.clientWidth&&getComputedStyle(fittedPlot).overflowX==='auto','many equipment/chamber columns scroll horizontally instead of being squeezed');
 fittedPlot.scrollLeft=(fittedPlot.scrollWidth-fittedPlot.clientWidth)*.4;fittedPlot.dispatchEvent(new Event('scroll'));await pause();
 var initialPlotWidth=fittedPlot.clientWidth,initialRatio=FullAnalysis.state.scrollRatio,panelToggle=app.querySelector('.fa-sidebar-toggle'),selectionBeforePanel=JSON.stringify([FullAnalysis.state.equipments,FullAnalysis.state.equipmentChambers,FullAnalysis.state.sensors,FullAnalysis.state.ref]),initialPoints=fittedPlot.querySelectorAll('.fa-point').length;
 panelToggle.click();await pause();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 fittedPlot=sensorRow().querySelector('.fa-chart-scroll');ok(sidebar.hidden&&getComputedStyle(sidebar).display==='none'&&panelToggle.getAttribute('aria-expanded')==='false'&&panelToggle.textContent.includes('펼치기'),'whole options panel collapses and its reopen button remains visible');
 ok(fittedPlot.clientWidth>initialPlotWidth,'collapsed panel releases its space to analysis graphs');
 ok(JSON.stringify([FullAnalysis.state.equipments,FullAnalysis.state.equipmentChambers,FullAnalysis.state.sensors,FullAnalysis.state.ref])===selectionBeforePanel&&fittedPlot.querySelectorAll('.fa-point').length===initialPoints,'collapsing preserves selected equipment, chambers, sensors, REF and plotted values');
 ok(fittedPlot.scrollWidth-fittedPlot.clientWidth<=2||Math.abs(fittedPlot.scrollLeft/(fittedPlot.scrollWidth-fittedPlot.clientWidth)-initialRatio)<.01,'collapse preserves horizontal scroll position when content still overflows, otherwise all columns fit');
 panelToggle.click();await pause();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 fittedPlot=sensorRow().querySelector('.fa-chart-scroll');ok(!sidebar.hidden&&panelToggle.getAttribute('aria-expanded')==='true'&&panelToggle.textContent.includes('접기'),'panel can reopen with accessible expanded state');
 ok(Math.abs(fittedPlot.clientWidth-initialPlotWidth)<2&&readableColumns(fittedPlot),'reopening restores graph workspace without squeezing chamber columns');
 app.querySelectorAll('.fa-phases input').forEach(c=>{if(!c.checked)c.click();});await pause();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('svg'));
 fittedPlot=sensorRow().querySelector('.fa-chart-scroll');ok(readableColumns(fittedPlot)&&fittedPlot.scrollWidth>fittedPlot.clientWidth,'multiple phases retain readable chamber/REF columns with horizontal overflow');
 ok(app.querySelector('.fa-layout').getBoundingClientRect().right<=app.getBoundingClientRect().right+1,'overflow stays inside graphs rather than widening the entire app');

 // True overview fits all selected phases and columns rather than requiring horizontal scrolling.
 var overviewButton=app.querySelector('.fa-chart-overview'),overviewPoints=Array.from(sensorRow().querySelectorAll('.fa-point')).map(p=>p.dataset.value).join();
 axisApply(sensorRow(),'-5','200');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var overviewSelection=JSON.stringify([FullAnalysis.state.equipments,FullAnalysis.state.equipmentChambers,FullAnalysis.state.phases,FullAnalysis.state.ref,FullAnalysis.state.display.current.map(p=>p.wafer_id)]);
 overviewButton.click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 function fitsScreen(){return Array.from(app.querySelectorAll('.fa-chart-scroll')).every(p=>p.scrollWidth<=p.clientWidth+2);}
 ok(overviewButton.getAttribute('aria-pressed')==='true'&&FullAnalysis.state.chartLayout==='overview'&&overviewButton.textContent==='자동 너비로 보기','overview button selects no-scroll mode and offers return action');
 ok(fitsScreen()&&sensorRow().querySelectorAll('.fa-stage').length===4,'all four selected phases and all chamber/REF columns fit without horizontal scroll');
 var phaseLabels=Array.from(sensorRow().querySelectorAll('.fa-phase-label'));
 ok(new Set(phaseLabels.map(n=>n.getAttribute('fill'))).size===4,'phase headings use four distinct colors while chamber colors stay unchanged');
 ok(app.querySelectorAll('.fa-phase-legend').length===4,'legend identifies the colored phase names');
 var labelDisplay=FullAnalysis.state.display,longEquipment='EQUIPMENT_LONG_NAME_123456789';
 FullAnalysis.state.display=Object.assign({},labelDisplay,{groups:labelDisplay.groups.map(g=>Object.assign({},g,{equipment:longEquipment+g.equipment})),current:labelDisplay.current.map(p=>Object.assign({},p,{tool:longEquipment+p.tool})),reference:labelDisplay.reference.map(p=>Object.assign({},p,{tool:longEquipment+p.tool}))});
 app.querySelector('.fa-stat[data-stat="mean"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var fullLabels=Array.from(sensorRow().querySelectorAll('.fa-equipment-label'));
 ok(fullLabels.length>0&&fullLabels.every(n=>Array.from(n.childNodes).filter(c=>c.nodeType===3).map(c=>c.textContent).join()===n.parentNode.dataset.equipment),'overview visibly retains full long equipment names without ellipsis');
 ok(fullLabels.some(n=>n.hasAttribute('textLength'))&&fitsScreen(),'long equipment names fit within their equipment block without scrolling');
 FullAnalysis.state.display=labelDisplay;app.querySelector('.fa-stat[data-stat="mean"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));

 ok(Array.from(sensorRow().querySelectorAll('.fa-point')).map(p=>p.dataset.value).join()===overviewPoints&&sameDomain(sensorRow(),-5,200),'overview preserves plotted measurements and manual Y-axis range');
 app.querySelectorAll('.fa-phases input').forEach(c=>{if(c.checked&&c.value!=='process')c.click();});sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(fitsScreen()&&sensorRow().querySelectorAll('.fa-stage').length===1&&FullAnalysis.state.chartLayout==='overview','single selected process automatically fits while overview stays active');
 app.querySelectorAll('.fa-phases input').forEach(c=>{if(!c.checked)c.click();});sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(fitsScreen()&&sensorRow().querySelectorAll('.fa-stage').length===4,'selecting every process again still fits');
 var priorWidth=app.style.width;app.style.width='620px';await pause();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));await pause();
 ok(fitsScreen(),'overview recomputes layout when the available width narrows');app.style.width=priorWidth;await pause();
 panelToggle.click();await pause();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(fitsScreen(),'overview fits with the options panel collapsed');panelToggle.click();await pause();
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(fitsScreen(),'overview fits after reopening the options panel');
 sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-svg'));
 var overviewZoom=document.querySelector('.fa-zoom-scroll');ok(overviewZoom.scrollWidth<=overviewZoom.clientWidth+2,'zoom overview fits all selected phases horizontally');
 document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));
 ok(JSON.stringify([FullAnalysis.state.equipments,FullAnalysis.state.equipmentChambers,FullAnalysis.state.phases,FullAnalysis.state.ref,FullAnalysis.state.display.current.map(p=>p.wafer_id)])===overviewSelection,'overview, resizing and zoom preserve the exact selected cohort and REF');
 overviewButton.click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(FullAnalysis.state.chartLayout==='fit'&&overviewButton.getAttribute('aria-pressed')==='false'&&sensorRow().querySelector('.fa-chart-scroll').scrollWidth>sensorRow().querySelector('.fa-chart-scroll').clientWidth,'return restores automatic width with scrolling');
 ok(sameDomain(sensorRow(),-5,200),'return keeps per-sensor Y-axis settings');sensorRow().querySelector('.fa-y-reset').click();
 // Dense and sparse cohorts must retain the same marker and chart dimensions.
 var savedDisplay=FullAnalysis.state.display,seed=savedDisplay.current[0],denseCache={};
 var seedSummary=savedDisplay.cache[JSON.stringify([seed.ts.slice(0,10),seed.wafer_id])];
 var densePoints=Array.from({length:220},(_,i)=>Object.assign({},seed,{wafer_id:'size-'+i,ts:new Date(Date.parse(seed.ts)+i*1000).toISOString()}));
 densePoints.forEach(p=>{denseCache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]=seedSummary;});
 var sampledIds=new Set(FullAnalysis.utils.thin(densePoints,160).points.map(p=>p.wafer_id)),unsampled=densePoints.find(p=>!sampledIds.has(p.wafer_id)),extreme=JSON.parse(JSON.stringify(seedSummary));Object.keys(extreme.sensor_metrics.mean.T_950).forEach(step=>{extreme.sensor_metrics.mean.T_950[step]+=1000;});denseCache[JSON.stringify([unsampled.ts.slice(0,10),unsampled.wafer_id])]=extreme;
 FullAnalysis.state.display=Object.assign({},savedDisplay,{current:densePoints,reference:[],useRef:false,groups:[{equipment:seed.tool||seed.equipment,chambers:[seed.chamber]}],cache:denseCache,selectionRanges:[],rangeByWafer:{}});
 redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 function markerGeometry(){var svg=sensorRow().querySelector('.fa-svg');return [svg.getAttribute('width'),svg.getAttribute('height'),sensorRow().querySelector('.fa-point').getAttribute('r')];}
 var denseGeometry=markerGeometry();ok(Number(denseGeometry[2])===3.5,'dense cohort uses a readable fixed marker radius');
 var requestsBeforeBox=requests.length,cohortBeforeBox=FullAnalysis.state.display.current.map(p=>p.wafer_id).join();
 plotType('box');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));
 ok(app.querySelector('.fa-chart-type[data-chart-type="box"]').getAttribute('aria-pressed')==='true'&&!sensorRow().querySelector('.fa-point'),'box plot button switches the rendering mode');
 ok(Array.from(sensorRow().querySelectorAll('.fa-boxplot')).every(el=>Number(el.dataset.count)===220),'box plots use all 220 observations instead of the 160 scatter sample');
 ok(Number(sensorRow().querySelector('.fa-boxplot').dataset.max)>1000&&sensorRow().querySelector('.fa-box-outside'),'box statistics include the extreme wafer omitted by scatter sampling');
 ok(sensorRow().querySelector('.fa-box-body').getAttribute('fill')===chamberColor(seed.chamber),'box colors match chamber colors');
 sensorRow().querySelector('.fa-box-outside').parentElement.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened[opened.length-1].id===unsampled.wafer_id,'whisker-external point opens its exact wafer detail');
 axisApply(sensorRow(),'-20','2000');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));ok(sameDomain(sensorRow(),-20,2000),'manual Y range works in box mode');
 plotType('scatter');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));ok(sameDomain(sensorRow(),-20,2000),'switching chart type preserves manual Y settings');sensorRow().querySelector('.fa-y-reset').click();
 ok(requests.length===requestsBeforeBox&&FullAnalysis.state.display.current.map(p=>p.wafer_id).join()===cohortBeforeBox,'chart type switches reuse cached measurements and preserve exact cohort');

 FullAnalysis.state.display.current=densePoints.slice(0,1);redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 ok(JSON.stringify(markerGeometry())===JSON.stringify(denseGeometry),'one wafer retains the same chart dimensions and marker radius as 220 wafers');
 plotType('box');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));ok(Number(sensorRow().querySelector('.fa-boxplot').dataset.count)===1&&sensorRow().querySelector('.fa-box-median'),'singleton cohort still shows its median');plotType('scatter');
 FullAnalysis.state.display=savedDisplay;redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(requests.length===beforeLayoutRequests,'layout and panel collapse/reopen reuse existing measurements');

 // Import both selections without widening a disjoint analysis interval into its gaps.
 var importSource=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1'&&p.recipe==='A').slice(0,12),importAnalysis=[importSource[0],importSource[1],importSource[8],importSource[9]],importReference=importSource.slice(2,8);
 var importSegments=[[Date.parse(importAnalysis[0].ts),Date.parse(importAnalysis[1].ts)],[Date.parse(importAnalysis[2].ts),Date.parse(importAnalysis[3].ts)]];
 ok(FullAnalysis.setSelection({analysis:{points:importAnalysis,timeSegments:importSegments},reference:{points:importReference}},'fixture'),'analysis and reference accepted together');await FullAnalysis.init();
 ok(FullAnalysis.state.display.current.map(p=>p.wafer_id).sort().join()===importAnalysis.map(p=>p.wafer_id).sort().join(),'multiple analysis ranges exclude intermediate unselected wafers');
 ok(FullAnalysis.state.display.reference.map(p=>p.wafer_id).sort().join()===importReference.map(p=>p.wafer_id).sort().join(),'exact reference membership transferred independently');
 ok(FullAnalysis.state.equipments.join()==='EQ_A'&&FullAnalysis.state.equipmentChambers.EQ_A.join()==='dsv1'&&app.querySelector('.fa-recipe').value==='A','equipment, chamber and recipe selectors follow imported analysis');
 ok(Date.parse(app.querySelector('.fa-from').value)===Date.parse(local(Date.parse(importAnalysis[0].ts)))&&Date.parse(app.querySelector('.fa-to').value)===Date.parse(local(Date.parse(importAnalysis[3].ts))),'period fields follow analysis endpoints');
 ok(!app.querySelector('.fa-selection-notice').hidden&&app.querySelector('.fa-selection-notice').textContent.includes('4매'),'exact analysis membership is visible in selection notice');
 async function drawImported(){sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));}
 await drawImported();
 ok(!app.querySelector('.fa-range-section')&&app.querySelectorAll('.fa-row').length===2,'multiple selections stay in the same sensor graph instead of separate stacked sections');
 var phaseCount=sensorRow().querySelectorAll('.fa-stage').length;
 function firstAnalysis(){return sensorRow().querySelector('.fa-stage .fa-chamber-segment[data-reference="false"]');}
 function rangeKeys(n){return Array.from(sensorRow().querySelectorAll('.fa-point[data-reference="false"][data-selection-range="'+n+'"]')).map(p=>p.parentElement.dataset.faWafer).filter((v,i,a)=>a.indexOf(v)===i).sort().join();}
 var firstKeys=importAnalysis.slice(0,2).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])).sort().join(),secondKeys=importAnalysis.slice(2).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])).sort().join();
 ok(rangeKeys(1)===firstKeys&&rangeKeys(2)===secondKeys,'each same-graph region contains its exact selected wafers and excludes gap wafers');
 ok(sensorRow().querySelectorAll('.fa-selection-region').length===phaseCount*2&&sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'every process has two shaded regions separated by a dashed line');
 var regionRects=firstAnalysis().querySelectorAll('.fa-selection-region'),regionBoundary=firstAnalysis().querySelector('.fa-selection-range-break');
 ok(regionBoundary.getAttribute('stroke-dasharray')==='4 4'&&Math.abs(Number(regionBoundary.getAttribute('x1'))-Number(regionRects[1].getAttribute('x')))<.001,'dashed line marks the exact region edge');
 ok(Number(regionRects[0].getAttribute('width'))===Number(regionRects[1].getAttribute('width'))&&regionRects[0].getAttribute('fill-opacity')!==regionRects[1].getAttribute('fill-opacity'),'range regions have aligned widths and alternating light backgrounds');
 function equalReferenceWidth(host){return Array.from((host||sensorRow()).querySelectorAll('.fa-stage')).every(stage=>{var selected=stage.querySelector('.fa-selection-region'),ref=stage.querySelector('.fa-chamber-segment[data-reference="true"]>rect');return selected&&ref&&Math.abs(Number(selected.getAttribute('width'))-Number(ref.getAttribute('width')))<.001;});}
 ok(equalReferenceWidth(),'automatic width renders each analysis interval and REF at equal widths');

 ok(Array.from(firstAnalysis().querySelectorAll('.fa-point[data-selection-range="1"]')).every(p=>Number(p.getAttribute('cx'))<Number(regionBoundary.getAttribute('x1')))&&Array.from(firstAnalysis().querySelectorAll('.fa-point[data-selection-range="2"]')).every(p=>Number(p.getAttribute('cx'))>Number(regionBoundary.getAttribute('x1'))),'points stay on their own side of the range boundary');
 var regionLabel=firstAnalysis().querySelector('.fa-selection-range-label[data-selection-range="2"]');ok(regionLabel.textContent.includes('구간 2')&&regionLabel.textContent.includes('2매')&&regionLabel.querySelector('title').textContent.includes(local(importSegments[1][0]).replace('T',' ')),'region labels show number, count and period tooltip');
 ok(!sensorRow().querySelector('.fa-chamber-segment[data-reference="true"] .fa-selection-region,.fa-chamber-segment[data-reference="true"] .fa-selection-range-break')&&sensorRow().querySelectorAll('.fa-point[data-reference="true"]').length===phaseCount*6,'common reference is displayed once beside the combined analysis graph');
 ok(Array.from(sensorRow().querySelectorAll('.fa-point')).every(el=>el.getAttribute('fill')===chamberColor(el.dataset.chamber)),'same-graph regions retain chamber colors');
 axisApply(sensorRow(),'-10','300');await drawImported();ok(sameDomain(sensorRow(),-10,300)&&sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'manual Y axes preserve combined range boundaries');
 app.querySelector('.fa-chart-overview').click();await drawImported();ok(fitsScreen()&&sensorRow().querySelectorAll('.fa-selection-region').length===phaseCount*2,'overview fits all same-graph regions without horizontal scroll');ok(equalReferenceWidth(),'overview REF width equals each single selected interval');
 sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-selection-region'));ok(document.querySelectorAll('.fa-zoom .fa-selection-range-break').length===phaseCount,'zoom retains same-graph boundaries');ok(equalReferenceWidth(document.querySelector('.fa-zoom')),'zoom overview keeps REF equal to a single selected interval');
 app.querySelector('.fa-stat[data-stat="min"]').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));
 ok(new Set(Array.from(document.querySelectorAll('.fa-zoom .fa-point[data-reference="false"]')).map(el=>el.dataset.selectionRange)).size===2,'zoom and statistic updates retain every selected region');
 document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));app.querySelector('.fa-chart-overview').click();sensorRow().querySelector('.fa-y-reset').click();
 app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);await drawImported();ok(FullAnalysis.state.display.current.length===4&&rangeKeys(1)===firstKeys&&rangeKeys(2)===secondKeys,'refresh preserves exact multi-range membership in one graph');
 var rangeBoxCalls=requests.length;plotType('box');await drawImported();
 ok(!app.querySelector('.fa-range-section')&&sensorRow().querySelectorAll('.fa-boxplot[data-reference="false"]').length===phaseCount*2,'box mode draws separate range distributions inside the same graph');
 ok(Array.from(sensorRow().querySelectorAll('.fa-boxplot[data-reference="false"]')).every(el=>Number(el.dataset.count)===2&&['1','2'].includes(el.dataset.selectionRange)),'each range box uses only its own exact observations');
 ok(equalReferenceWidth(),'box plots also keep REF and selected intervals at equal widths');
 ok(sensorRow().querySelectorAll('.fa-boxplot[data-reference="true"]').length===phaseCount&&Array.from(sensorRow().querySelectorAll('.fa-boxplot[data-reference="true"]')).every(el=>Number(el.dataset.count)===6),'reference box is not repeated for every selected range');
 ok(sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'box plots keep the same dashed region boundaries');
 var beforeIndividual=JSON.stringify([FullAnalysis.state.display.current.map(p=>p.wafer_id),FullAnalysis.state.display.reference.map(p=>p.wafer_id)]);sensorRow().querySelector('.fa-row-type-toggle').click();await drawImported();
 ok(sensorRow().dataset.chartType==='scatter'&&sensorRow().querySelector('.fa-point')&&app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.chartType==='box','individual type switch affects only its sensor graph and retains all ranges');
 ok(!app.querySelector('.fa-chart-type-status').hidden&&JSON.stringify([FullAnalysis.state.display.current.map(p=>p.wafer_id),FullAnalysis.state.display.reference.map(p=>p.wafer_id)])===beforeIndividual,'mixed chart types preserve exact analysis and reference cohorts');
 app.querySelector('.fa-stat[data-stat="max"]').click();app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);await drawImported();ok(sensorRow().dataset.chartType==='scatter'&&app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.chartType==='box','refresh and statistic changes preserve individual sensor display settings');
 plotType('box');await drawImported();ok(!FullAnalysis.state.chartTypes.size&&Array.from(app.querySelectorAll('.fa-row')).every(el=>el.dataset.chartType==='box'),'all-box option still resets individual settings');
 app.querySelector('.fa-chart-overview').click();await drawImported();ok(fitsScreen(),'multiple range boxes also support overview layout');ok(equalReferenceWidth(),'box overview REF equals each selected interval');sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-boxplot'));
 document.querySelector('.fa-zoom-type-toggle').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));ok(new Set(Array.from(document.querySelectorAll('.fa-zoom .fa-point[data-reference="false"]')).map(el=>el.dataset.selectionRange)).size===2,'zoom type switch retains all regions on the same graph');
 document.querySelector('.fa-zoom-type-toggle').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-boxplot'));ok(document.querySelectorAll('.fa-zoom .fa-boxplot[data-reference="false"]').length===phaseCount*2,'zoom can restore separate range boxes in one graph');
 plotType('scatter');await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));app.querySelector('.fa-chart-overview').click();ok(requests.length===rangeBoxCalls,'range rendering and chart type changes reuse measured cache');
 var keptSelection=FullAnalysis.state.selection,keptRanges=JSON.stringify(keptSelection.ranges),keptKeys=JSON.stringify(keptSelection.waferKeys);
 function staysInImportedRanges(){return FullAnalysis.state.display.current.every(p=>keptSelection.ranges.some(r=>Date.parse(p.ts)>=r[0]&&Date.parse(p.ts)<=r[1]));}
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv2"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(FullAnalysis.state.selection===keptSelection&&!app.querySelector('.fa-selection-notice').hidden&&JSON.stringify(FullAnalysis.state.display.selectionRanges)===keptRanges,'adding a chamber keeps imported multi-range state and boundaries');
 ok(FullAnalysis.state.display.current.length===8&&staysInImportedRanges()&&!FullAnalysis.state.display.current.some(p=>p.wafer_id===importSource[4].wafer_id),'added chamber uses the same two time windows and excludes all intervening wafers');
 ok(sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount*2,'both chambers retain dashed separators for the same intervals');
 var rangeOptionCalls=revisionCalls;app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv1"]').click();await drawImported();
 ok(revisionCalls===rangeOptionCalls&&FullAnalysis.state.display.current.length===4&&FullAnalysis.state.selection===keptSelection&&JSON.stringify(keptSelection.waferKeys)===keptKeys,'deselecting original chamber keeps original membership for later restoration without querying');
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv1"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(FullAnalysis.state.display.current.length===8&&rangeKeys(1)===Array.from(new Set(FullAnalysis.state.display.current.filter(p=>Date.parse(p.ts)<=keptSelection.ranges[0][1]).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])))).sort().join(),'reselecting original chamber restores its exact selected wafers');
 app.querySelector('.fa-recipe').value='B';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(FullAnalysis.state.selection===keptSelection&&staysInImportedRanges()&&FullAnalysis.state.display.current.length>0&&FullAnalysis.state.display.current.every(p=>p.recipe==='B'),'recipe changes preserve multi-range filtering');
 app.querySelector('.fa-recipe').value='A';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>!app.hasAttribute('aria-busy'));
 app.querySelector('.fa-equipments input[value="EQ_B"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(FullAnalysis.state.selection===keptSelection&&staysInImportedRanges()&&FullAnalysis.state.display.current.some(p=>p.tool==='EQ_B')&&JSON.stringify(FullAnalysis.state.display.selectionRanges)===keptRanges,'equipment additions also use only imported intervals');
 app.querySelector('.fa-from').value=local(Date.parse(importSource[0].ts)-60000);app.querySelector('.fa-from').dispatchEvent(new Event('change'));
 app.querySelector('.fa-stat[data-stat="mean"]').click();await drawImported();ok(FullAnalysis.state.selection===keptSelection,'editing pending dates and changing plot options never releases imported intervals');
 app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(!FullAnalysis.state.selection&&app.querySelector('.fa-selection-notice').hidden&&FullAnalysis.state.display.current.some(p=>p.wafer_id===importSource[4].wafer_id),'explicit query with a changed period releases imported selection');
 ok(!app.querySelector('.fa-selection-range-break,.fa-selection-range-label'),'manual period query removes imported range boundaries');
 FullAnalysis.setSelection({analysis:{points:importAnalysis},reference:{points:importReference}},'previous-model');await FullAnalysis.init();ok(app.querySelector('.fa-status').textContent.includes('모델이 변경'),'imported model mismatch is explicit rather than silently showing another cohort');
 FullAnalysis.clearSelection(false);FullAnalysis.clearRef();app.querySelector('.fa-from').value=local(fixtureNow-3600000);app.querySelector('.fa-to').value=local(fixtureNow);app.querySelector('.fa-recipe').value='';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 var beforeInvalid=metadataCalls;app.querySelector('.fa-from').value=local(fixtureNow+86400000);app.querySelector('.fa-query').click();await pause();ok(metadataCalls===beforeInvalid&&app.querySelector('.fa-status').textContent.includes('올바르게'),'invalid period rejected before API work');
 app.querySelector('.fa-from').value=local(fixtureNow-3600000);app.querySelector('.fa-to').value=local(fixtureNow);
 var reinspected=FullAnalysis.state.display.current.find(p=>p.chamber==='dsv1'&&rows[p.wafer_id].valve_phases.status==='ok'),reinspectionCount=waferHistory.length,reinspectionMeta=metadataCalls,reinspectionBatches=requests.length;
 rows[reinspected.wafer_id]=JSON.parse(JSON.stringify(rows[reinspected.wafer_id]));rows[reinspected.wafer_id].sensor_metrics.mean.T_950[1]=987;fixtureRevision++;
 app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);
 ok(metadataCalls===reinspectionMeta+1&&requests.length>reinspectionBatches&&waferHistory.length===reinspectionCount,'same-count reinspection invalidates metadata and measurement cache');
 ok(FullAnalysis.state.display.cache[JSON.stringify([reinspected.ts.slice(0,10),reinspected.wafer_id])].sensor_metrics.mean.T_950[1]===987,'refreshed measurements replace old cached values after reinspection');
 var refreshedMeta=metadataCalls,refreshedBatches=requests.length;app.querySelector('.fa-query').click();await waitFor(()=>!app.querySelector('.fa-query').disabled);ok(metadataCalls===refreshedMeta&&requests.length===refreshedBatches,'next unchanged query immediately reuses refreshed cache');
 // A new uncached wafer plus a mismatched response must never be silently shown.
 var extra=Object.assign({},own[0],{wafer_id:'EQ_A_new',ts:new Date(fixtureNow-1000).toISOString()});waferHistory.push(extra);rows[extra.wafer_id]=Object.assign({},rows[own[0].wafer_id],{wid:extra.wafer_id,date:extra.ts.slice(0,10)});badModel=true;app.querySelector('.fa-query').click();await waitFor(()=>app.querySelector('.fa-status').textContent.includes('모델이 변경'));ok(!app.querySelector('.fa-query').disabled,'model mismatch unlocks query');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks,requests:requests.length})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,status:document.querySelector('.fa-status')?.textContent})}));
'''
page = '<!doctype html><meta charset="utf-8"><style>:root{--panel:#fff;--line:#dbe2ec;--txt:#172033;--txt-dim:#64748b}body{font-family:sans-serif}button,input,select{font:inherit}.btn{padding:4px 8px}</style><div id="drillTrendChart"></div><div id="view-full-analysis" class="active"><div id="fullAnalysisApp"></div></div><script>'+helpers+setup+'</script><script src="/static/full_analysis.js"></script><script>'+checks+'</script>'
result = {}
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        payload = module if self.path == '/static/full_analysis.js' else page
        self.send_response(200); self.send_header('Content-Type', 'text/javascript; charset=utf-8' if self.path.endswith('.js') else 'text/html; charset=utf-8'); self.end_headers(); self.wfile.write(payload.encode())
    def do_POST(self):
        result.update(json.loads(self.rfile.read(int(self.headers['Content-Length'])))); self.send_response(200); self.end_headers()
server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='full-analysis-browser-') as profile:
    with open(Path(profile)/'browser.log','w') as log:
        proc = subprocess.Popen([args.firefox,'--headless','--no-remote','--profile',profile,'http://127.0.0.1:'+str(server.server_port)], stdout=log, stderr=log)
        try:
            for _ in range(240):
                if result: break
                time.sleep(.25)
        finally:
            proc.terminate(); proc.wait(timeout=10)
print(json.dumps(result,ensure_ascii=False)); server.shutdown()
if not result.get('ok'): raise SystemExit(1)
