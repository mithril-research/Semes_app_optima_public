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
helpers += source[source.index('function curationSensorPriority('):source.index('function curationSensorAreas(')]
helpers += source[source.index('var TAB_VIEW_POSITIONS={};'):source.index('// ===================== 학습 탭')].replace('function switchView(', 'function actualSwitchView(', 1)
helpers += source[source.index('var STATUS_REQUESTS='):source.index('async function mtProgTick(')]
setup = r'''
window.addEventListener('error',e=>window.lastAppError=e.message+' '+e.error?.stack);
var differenceRequests=[],SC_RULE=null,checks=0,opened=[],requests=[],metadataCalls=0,fixtureNow=Date.now(),waferHistory=[],rows={},badModel=false,fixtureRevision=0,revisionCalls=0;
var idleTasks=new Map(),idleId=0;
window.requestIdleCallback=function(callback){idleTasks.set(++idleId,callback);return idleId;};
window.cancelIdleCallback=function(id){idleTasks.delete(id);};
var OV={},overviewPaintCalls=0;function render(){overviewPaintCalls++;}function closeWaferModal(){}function closeManualModal(){}function initSettings(){}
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
 if(url==='/api/equipment-dashboard')return {ok:true,json:async()=>({slots:[{id:'EQ_A'},{id:'EQ_B'}]})};
 if(url==='/api/full-analysis/sensor-catalog')return {ok:true,json:async()=>({model_id:'fixture',sensors:{recon_sensors:['T_950','P_950'],input_sensors:['T_950','P_950','S_950','V_950','d_001_PV','d_004_PV'],io:['V_950']}})};
 if(url==='/api/full-analysis/revision'){revisionCalls++;return {ok:true,json:async()=>({model_id:'fixture',revision:'fixture:'+fixtureRevision+':'+waferHistory.length,sensors:{recon_sensors:['T_950','P_950'],input_sensors:['T_950','P_950','S_950','V_950','d_001_PV','d_004_PV'],io:['V_950']}})};}
 if(url==='/api/ping-app')return {ok:true,json:async()=>({install_id:'fixture-install',build_id:'fixture-build'})};
 if(url.startsWith('/api/scatter?')){metadataCalls++;var params=new URL(url,'http://fixture.test').searchParams,periods=JSON.parse(params.get('periods')||'null'),selected=periods?waferHistory.filter(p=>periods.some(r=>Date.parse(p.ts)>=r[0]&&Date.parse(p.ts)<=r[1])):waferHistory;return {ok:true,json:async()=>({model_id:'fixture',points:selected,rule:{bands:{warn:2,crit:3}}})};}
 if(url==='/api/sensors')return {ok:true,json:async()=>({recon_sensors:['T_950','P_950'],input_sensors:['T_950','P_950','S_950','V_950','d_001_PV','d_004_PV'],io:['V_950']})};
 if(url==='/api/scatter/differences'){var request=JSON.parse(opts.body);differenceRequests.push(request);return {ok:true,json:async()=>({model_id:badModel?'wrong':request.model_id,wafers:request.wafers.map(function(p){var base=rows[p.wid];return {date:p.date,wid:p.wid,series:request.pairs.map(function(pair){var stats={};for(var step=1;step<=5;step++)stats[step]={mean:base.sensor_metrics.mean[pair[0]][step]-base.sensor_metrics.mean[pair[1]][step],min:-3,max:1,std:.5,count:step===3?1:3};return {left:pair[0],right:pair[1],step_stats:stats};})};})})};}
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
 // A slow status endpoint is shared only while its response is pending.
 var statusFetch=window.fetch,statusCalls=[],statusPending=[];
 window.fetch=function(url){statusCalls.push(url);return new Promise(resolve=>statusPending.push(resolve));};
 var statusA=statusJSON('/api/progress?equipment=A'),statusAgain=statusJSON('/api/progress?equipment=A'),statusB=statusJSON('/api/progress?equipment=B');
 ok(statusA===statusAgain&&statusA!==statusB&&statusCalls.length===2,'overlapping polls coalesce by exact equipment URL');
 statusPending.forEach(resolve=>resolve({ok:true,json:async()=>({done:1})}));await Promise.all([statusA,statusB]);
 var statusNext=statusJSON('/api/progress?equipment=A');ok(statusCalls.length===3,'completed status responses are never cached');statusPending[2]({ok:true,json:async()=>({done:2})});ok((await statusNext).done===2,'next progress poll gets fresh state');
 var failed=statusJSON('/api/autopilot');statusPending[3]({ok:false});try{await failed;}catch(error){}
 var retryStatus=statusJSON('/api/autopilot');ok(statusCalls.length===5,'failed status request is released for retry');statusPending[4]({ok:true,json:async()=>({enabled:false})});await retryStatus;window.fetch=statusFetch;
 // A stalled endpoint cannot retain its shared promise indefinitely.
 var oldTimeout=window.setTimeout,oldClearTimeout=window.clearTimeout,timeoutCallback;
 window.fetch=function(){return new Promise(function(){});};window.setTimeout=function(fn){timeoutCallback=fn;return 987654;};window.clearTimeout=function(){};
 var stalled=statusJSON('/api/progress?equipment=stalled');timeoutCallback();var timedOut=false;try{await stalled;}catch(error){timedOut=true;}
 ok(timedOut&&!STATUS_REQUESTS.has('/api/progress?equipment=stalled'),'a stalled status request times out and releases its coalescing slot');window.setTimeout=oldTimeout;window.clearTimeout=oldClearTimeout;window.fetch=statusFetch;
 // Grouping cost must depend on wafer count, not wafer count times sensor count.
 var equipmentHelper=sensorTrendEquipment,equipmentLookups=0;sensorTrendEquipment=function(p){equipmentLookups++;return equipmentHelper(p);};
 var groupedDisplay={current:waferHistory,reference:waferHistory.slice(0,6),groups:[{equipment:'EQ_A',chambers:['dsv1','dsv2']},{equipment:'EQ_B',chambers:['dsv1','dsv2']}],recipe:'A'};
 var groupedRows=FullAnalysis.utils.rowsFor(groupedDisplay,Array.from({length:20},(_,i)=>'sensor'+i));sensorTrendEquipment=equipmentHelper;
 ok(equipmentLookups===groupedDisplay.current.length+groupedDisplay.reference.length,'twenty sensor graphs classify every wafer only once');
 ok(groupedRows.length===20&&groupedRows[0].segments===groupedRows[19].segments&&groupedRows[0].segments.every(s=>s.points.every(p=>equipmentHelper(p)===s.equipment&&p.chamber===s.label)&&s.ref.every(p=>equipmentHelper(p)===s.equipment&&p.chamber===s.label)),'shared cohort partitions preserve exact equipment/chamber/reference membership');
 var oldParse=Date.parse,parseCalls=0,sortFixture=Array.from({length:100},(_,i)=>({wafer_id:String(i),ts:new Date(fixtureNow-i*1000).toISOString()}));
 Date.parse=function(value){parseCalls++;return oldParse(value);};FullAnalysis.utils.thin(sortFixture,160);var firstParseCalls=parseCalls;FullAnalysis.utils.thin(sortFixture,160);
 ok(firstParseCalls===100&&parseCalls===100,'repeat sorting parses each wafer timestamp once');sortFixture[0].ts=new Date(fixtureNow-200000).toISOString();
 ok(FullAnalysis.utils.thin(sortFixture,160).points[0]===sortFixture[0]&&parseCalls===101,'timestamp cache detects a changed date on the same point');Date.parse=oldParse;
 // Combined statistics build their cache signatures per row/phase, not per wafer.
 var measuredDisplay=Object.assign({},groupedDisplay,{cache:{},useRef:false,stat:'combined',selectionRanges:[],phases:[['supply','가압','#2563eb']]});waferHistory.forEach(p=>{measuredDisplay.cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]=rows[p.wafer_id];});
 var signatureStringify=JSON.stringify,signatureCalls=0;JSON.stringify=function(value){if(Array.isArray(value)&&value.length===3&&value[0]==='T_950'&&Array.isArray(value[2]))signatureCalls++;return signatureStringify.apply(JSON,arguments);};
 var preparedCombined=FullAnalysis.utils.prepare(FullAnalysis.utils.rowsFor(measuredDisplay,['T_950'])[0],measuredDisplay,'combined',measuredDisplay.phases);JSON.stringify=signatureStringify;
 ok(signatureCalls===4,'combined statistics create only four cache signatures per phase, independent of wafer count');
 ok(preparedCombined.sets.every(set=>set.points.every(p=>{var pointKey=signatureStringify([p.ts.slice(0,10),p.wafer_id]);return set.values.get(pointKey).supply===set.metrics.get(pointKey).supply.mean;})),'combined mean reuses the same computed value as its extrema glyph');
 // A real partial-summary contract: warm all chambers for selected sensors first.
 var backgroundFetch=window.fetch,savedWarmState={source:FullAnalysis.state.source,model:FullAnalysis.state.model,catalog:FullAnalysis.state.catalog,job:FullAnalysis.state.backgroundQuery},warmSource={_stepTimingRows:{}},warmRequests=[];
 function partialSummary(row,sensors){var copy=JSON.parse(JSON.stringify(row));if(sensors){copy.summary_sensors=sensors.slice();['mean','min','std','count'].forEach(stat=>{Object.keys(copy.sensor_metrics[stat]).forEach(name=>{if(!sensors.includes(name))delete copy.sensor_metrics[stat][name];});});Object.keys(copy.peaks).forEach(name=>{if(!sensors.includes(name))delete copy.peaks[name];});}return copy;}
 waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1').forEach(p=>{warmSource._stepTimingRows[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]=partialSummary(rows[p.wafer_id],['T_950']);});
 FullAnalysis.state.source=warmSource;FullAnalysis.state.model='fixture';FullAnalysis.state.catalog={all_sensors:['T_950','P_950','S_950','d_001_PV','d_004_PV'],io:['V_950']};
 window.fetch=async function(url,options){if(url!=='/api/scatter/step-times')return backgroundFetch(url,options);var req=JSON.parse(options.body);warmRequests.push(req);return {ok:true,json:async()=>({model_id:'fixture',wafers:req.wafers.map(p=>partialSummary(rows[p.wid],req.summary_sensors))})};};
 var allChamberOrder=FullAnalysis.utils.interleaveChambers(waferHistory),warmController=new AbortController(),allChamberJob=FullAnalysis.utils.prefetchSummaries(allChamberOrder,warmSource,'fixture',warmController,['T_950']);
 for(var backgroundPass=0;backgroundPass<150&&allChamberJob.active;backgroundPass++){var task=idleTasks.entries().next().value;if(task){idleTasks.delete(task[0]);task[1]();}await pause();}
 await allChamberJob.promise;
 var allSensorPass=warmRequests.findIndex(req=>!req.summary_sensors),pointsById=new Map(waferHistory.map(p=>[p.wafer_id,p])),firstChambers=new Set(warmRequests[0].wafers.map(w=>{var p=pointsById.get(w.wid);return p.tool+':'+p.chamber;}));
 var favoritePass=warmRequests.findIndex(req=>req.summary_sensors&&req.summary_sensors.join()!=='T_950');ok(favoritePass>0&&allSensorPass>favoritePass&&warmRequests.slice(0,favoritePass).every(req=>req.summary_sensors.join()==='T_950')&&warmRequests.slice(favoritePass,allSensorPass).every(req=>req.summary_sensors.every(name=>FullAnalysis.utils.isFavorite(name)))&&warmRequests.slice(allSensorPass).every(req=>!req.summary_sensors),'background prepares selected sensors, then favorites, then all remaining sensors');
 ok(firstChambers.size===3&&!firstChambers.has('EQ_A:dsv1'),'the first background batch covers the other three chambers instead of repeating the foreground-ready chamber');
 ok(waferHistory.every(p=>FullAnalysis.state.source._stepTimingRows[JSON.stringify([p.ts.slice(0,10),p.wafer_id])].sensor_metrics.mean.S_950)&&!allChamberJob.error&&allChamberJob.completed===allChamberJob.total,'all chamber caches finish with sensors in memory without database');
 ok(FullAnalysis.utils.interleaveChambers(waferHistory.slice().reverse()).map(p=>p.wafer_id).join()===allChamberOrder.map(p=>p.wafer_id).join(),'warming order stays stable when the selected foreground chamber changes');
 window.fetch=backgroundFetch;FullAnalysis.state.source=savedWarmState.source;FullAnalysis.state.model=savedWarmState.model;FullAnalysis.state.catalog=savedWarmState.catalog;FullAnalysis.state.backgroundQuery=savedWarmState.job;
 var startupFetch=window.fetch,releaseStartup,startupGate=new Promise(resolve=>{releaseStartup=resolve;});
 window.fetch=async function(url,opts){if(url==='/api/ping-app')await startupGate;return startupFetch(url,opts);};
 actualSwitchView('full-analysis');
 var startupHost=document.getElementById('fullAnalysisApp');
 ok(!startupHost.querySelector('.fa-show-trend').checked,'trend checkbox defaults to off on first entry');startupHost.querySelector('.fa-show-trend').click();
 ok(!!startupHost.querySelector('.fa-from')&&!!startupHost.querySelector('.fa-to')&&!startupHost.querySelector('.fa-query').disabled,'first tab entry mounts date inputs and enables query before preparation finishes');
 ok(metadataCalls===0&&requests.length===0,'first tab entry does not start a blocking automatic measurement query');
 await waitFor(()=>startupHost.querySelector('.fa-sensors input[value="S_950"]'));
 var initialChambers=Array.from(startupHost.querySelectorAll('.fa-equipment-chambers input')).map(c=>c.value);
 ok(initialChambers.join()==='dsv1,dsv2,dsv3,dsv4,dsv5,dsv6','all six chambers are selectable before history query');
 var initialStatusRequests=requests.length;startupHost.querySelector('.fa-equipment-chambers input[value="dsv6"]').click();
 ok(FullAnalysis.state.equipmentChambers[FullAnalysis.state.equipments[0]].includes('dsv6')&&requests.length===initialStatusRequests,'chamber six can be selected before query without data lookup');
 startupHost.querySelector('.fa-equipment-chambers input[value="dsv6"]').click();delete FullAnalysis.state.equipmentChambers[FullAnalysis.state.equipments[0]];
 ok(['T_950','P_950','S_950','d_001_PV','d_004_PV','__duration__'].every(name=>startupHost.querySelector('.fa-sensors input[value="'+name+'"]'))&&!startupHost.querySelector('.fa-sensors input[value="V_950"]'),'full sensor catalog and duration are visible before the first query, while IO stays excluded');
 ok(startupHost.querySelector('.fa-sensor-section[data-section="favorites"]')&&startupHost.querySelector('.fa-sensor-favorite[data-sensor="T_950"][aria-pressed="true"]'),'favorites section and default favorite stars appear without querying');
 startupHost.querySelector('.fa-sensor-favorite[data-sensor="S_950"]').click();
 ok(FullAnalysis.utils.isFavorite('S_950')&&JSON.parse(localStorage.getItem('semes-full-analysis-sensor-favorites-v1:'+JSON.stringify('fixture'))).S_950===true&&metadataCalls===0&&requests.length===0,'favorite edits persist before any measurement query');
 startupHost.querySelector('.fa-sensor-favorite[data-sensor="S_950"]').click();
 ok(!FullAnalysis.state.source&&!FullAnalysis.state.display&&!FullAnalysis.state.loaded,'initial sensor options do not query or render analysis results');

 var fromDate=startupHost.querySelector('.fa-from-date'),fromClock=startupHost.querySelector('.fa-from-time'),toDate=startupHost.querySelector('.fa-to-date'),toClock=startupHost.querySelector('.fa-to-time');
 ok(fromDate.type==='date'&&fromClock.type==='time'&&!fromClock.required,'date and optional time can be chosen independently');
 fromDate.value=local(fixtureNow-86400000).slice(0,10);fromDate.dispatchEvent(new Event('input',{bubbles:true}));toDate.value=local(fixtureNow+86400000).slice(0,10);toDate.dispatchEvent(new Event('input',{bubbles:true}));
 ok(startupHost.querySelector('.fa-from').value===fromDate.value+'T12:00:00'&&startupHost.querySelector('.fa-to').value===toDate.value+'T12:00:00','choosing dates without touching either time uses noon, not inherited preset hours');
 fromClock.value='04:05:06';fromClock.dispatchEvent(new Event('input',{bubbles:true}));fromDate.dispatchEvent(new Event('change',{bubbles:true}));ok(startupHost.querySelector('.fa-from').value.endsWith('T04:05:06'),'explicit time survives later date edits');
 fromClock.value='00:00:00';fromClock.dispatchEvent(new Event('change',{bubbles:true}));ok(Date.parse(startupHost.querySelector('.fa-from').value)===Date.parse(fromDate.value+'T00:00:00'),'explicit midnight remains midnight rather than noon');
 fromClock.value='';fromClock.dispatchEvent(new Event('input',{bubbles:true}));ok(startupHost.querySelector('.fa-from').value.endsWith('T12:00:00'),'clearing a time restores noon');
 var keptDate=fromDate.value;fromDate.value='';fromDate.dispatchEvent(new Event('input',{bubbles:true}));ok(startupHost.querySelector('.fa-from').value==='','missing date is still invalid');fromDate.value=keptDate;fromDate.dispatchEvent(new Event('input',{bubbles:true}));await pause();
 ok(metadataCalls===0&&requests.length===0,'date or time edits still wait for the query button');
 startupHost.querySelector('.fa-query').click();var startupController=FullAnalysis.state.controller;
 actualSwitchView('settings');actualSwitchView('full-analysis');actualSwitchView('settings');
 releaseStartup();await waitFor(()=>FullAnalysis.state.loaded&&!startupHost.hasAttribute('aria-busy'));await pause();
 ok(!startupController.signal.aborted&&FullAnalysis.state.controller===startupController&&requests.length===1,'leaving and reentering during initial query keeps the original request');
 ok(Date.parse(FullAnalysis.state.display.from)===Date.parse(startupHost.querySelector('.fa-from').value)&&document.getElementById('view-settings').classList.contains('active'),'requested dates finish loading while another tab is active');
 ok(FullAnalysis.state.display.from.endsWith('T12:00:00')&&FullAnalysis.state.display.to.endsWith('T12:00:00'),'actual query applies noon to both date-only boundaries');
 var finishedRequests=requests.length,finishedRevisions=revisionCalls;actualSwitchView('full-analysis');await pause();
 ok(requests.length===finishedRequests&&revisionCalls===finishedRevisions,'returning to a finished query displays its result without restarting');
 ok(requests[0].summary_sensors.length===FullAnalysis.state.sensors.length&&requests[0].wafers.every(p=>p.wid.startsWith('EQ_A_')),'foreground requests only the selected sensors and equipment');
 ok(!!FullAnalysis.state.backgroundQuery&&!startupHost.hasAttribute('aria-busy'),'selected query completes without waiting for background preparation');
 var backgroundPoint=waferHistory.find(p=>p.tool==='EQ_A'&&p.chamber==='dsv2'),backgroundOnlyRow=rows[backgroundPoint.wafer_id];backgroundOnlyRow.sensor_metrics.mean.Z_BackgroundOnly={1:42};delete FullAnalysis.state.source._stepTimingRows[JSON.stringify([backgroundPoint.ts.slice(0,10),backgroundPoint.wafer_id])];FullAnalysis.utils.prefetchSummaries(FullAnalysis.state.history,FullAnalysis.state.source,'fixture',startupController,FullAnalysis.state.sensors.filter(name=>name!=='__duration__'));
 for(var idlePass=0;idlePass<20&&!startupHost.querySelector('.fa-sensors input[value="Z_BackgroundOnly"]');idlePass++){
  var firstIdle=idleTasks.entries().next().value;if(firstIdle){idleTasks.delete(firstIdle[0]);firstIdle[1]();}await pause();
 }
 await waitFor(()=>startupHost.querySelector('.fa-sensors input[value="Z_BackgroundOnly"]'));
 ok(FullAnalysis.state.catalog.all_sensors.includes('Z_BackgroundOnly'),'background-discovered sensor appears immediately without a sensor click and is retained outside cache');
 delete backgroundOnlyRow.sensor_metrics.mean.Z_BackgroundOnly;
 var warmSensorCalls=requests.length,warmSensorMeta=metadataCalls,warmSensorRevisions=revisionCalls;
 startupHost.querySelector('.fa-sensors input[value="S_950"]').click();
 ok(!!startupHost.querySelector('.fa-row[data-sensor="S_950"]')&&!startupHost.hasAttribute('aria-busy'),'cached sensor is added synchronously without waiting for a query');await pause();
 ok(requests.length===warmSensorCalls&&metadataCalls===warmSensorMeta&&revisionCalls===warmSensorRevisions&&FullAnalysis.state.controller===startupController&&!startupController.signal.aborted,'cached addition reuses measurements without API calls and preserves running background prefetch');
 startupHost.querySelector('.fa-sensors input[value="S_950"]').click();
 ok(!startupController.signal.aborted&&(FullAnalysis.state.backgroundQuery.active||FullAnalysis.state.backgroundQuery.phase==='complete'),'removing a sensor preserves background preparation');
 startupController.abort();ok(idleTasks.size===0,'aborting an obsolete query cancels queued idle work');await pause();
 // Sensor-only additions preserve existing jobs; explicitly resume a canceled period's prefetch.
 // A partial cache must still fetch missing selected sensor summaries first.
 var partialPoint=FullAnalysis.state.display.current[0],partialKey=JSON.stringify([partialPoint.ts.slice(0,10),partialPoint.wafer_id]),partialCalls=requests.length;
 FullAnalysis.state.source._stepTimingRows[partialKey]=Object.assign({},FullAnalysis.state.source._stepTimingRows[partialKey],{summary_sensors:FullAnalysis.state.sensors.slice()});
 var resumedWarmController=new AbortController();FullAnalysis.state.controller=resumedWarmController;FullAnalysis.utils.prefetchSummaries(FullAnalysis.utils.interleaveChambers(FullAnalysis.state.history),FullAnalysis.state.source,'fixture',resumedWarmController,FullAnalysis.state.sensors.filter(name=>name!=='__duration__'));
 startupHost.querySelector('.fa-sensors input[value="S_950"]').click();await waitFor(()=>requests.length>partialCalls&&!startupHost.hasAttribute('aria-busy'));
 ok(requests[requests.length-1].summary_sensors.includes('S_950')&&requests[requests.length-1].wafers.length===1,'missing selected sensor is fetched only for the incomplete wafer, ahead of background warming');
 startupHost.querySelector('.fa-sensors input[value="S_950"]').click();
 var continuingWarm=FullAnalysis.state.backgroundQuery,continuingController=continuingWarm.controller;
 var coldNext=startupHost.querySelector('.fa-sensors input[value="P_950"]').checked?'T_950':'P_950';
 var incomplete=FullAnalysis.state.display.current[0],incompleteKey=JSON.stringify([incomplete.ts.slice(0,10),incomplete.wafer_id]);
 FullAnalysis.state.source._stepTimingRows[incompleteKey]=Object.assign({},FullAnalysis.state.source._stepTimingRows[incompleteKey],{summary_sensors:FullAnalysis.state.sensors.slice()});
 var coldBefore=requests.length;startupHost.querySelector('.fa-sensors input[value="'+coldNext+'"]').click();
 ok(!continuingController.signal.aborted&&continuingWarm.active,'cold sensor selection keeps the background owner alive while selected measurements are fetched');
 await waitFor(()=>requests.length>coldBefore&&!startupHost.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.backgroundQuery===continuingWarm&&continuingWarm.active&&!continuingController.signal.aborted,'automatic sensor query does not reset the original warming queue');
 for(var warmPass=0;warmPass<150&&continuingWarm.active;warmPass++){var idle=idleTasks.entries().next().value;if(idle){idleTasks.delete(idle[0]);idle[1]();}await pause();}
 await waitFor(()=>!continuingWarm.active);ok(!continuingWarm.error&&continuingWarm.completed===continuingWarm.total,'remaining sensor preparation completes across foreground sensor changes');
 var readyCalls=requests.length,readyRevisions=revisionCalls;startupHost.querySelector('.fa-sensors input[value="S_950"]').click();await pause();
 ok(requests.length===readyCalls&&revisionCalls===readyRevisions&&startupHost.querySelector('.fa-row[data-sensor="S_950"]'),'prepared sensor appears without a new metadata or measurement query');
 startupHost.querySelector('.fa-sensors input[value="S_950"]').click();startupHost.querySelector('.fa-sensors input[value="'+coldNext+'"]').click();
 // Calendar ranges are drafts until explicit query, and remain time-based across scopes.
 function pickCalendar(start,end){[['from',start],['to',end]].forEach(function(pair){var stamp=local(pair[1]),date=startupHost.querySelector('.fa-'+pair[0]+'-date'),clock=startupHost.querySelector('.fa-'+pair[0]+'-time');date.value=stamp.slice(0,10);date.dispatchEvent(new Event('input',{bubbles:true}));clock.value=stamp.slice(11,19);clock.dispatchEvent(new Event('input',{bubbles:true}));});}
 var calendarPoints=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1'),calendarCalls=requests.length,calendarMeta=metadataCalls;
 pickCalendar(Date.parse(calendarPoints[8].ts),Date.parse(calendarPoints[9].ts)+1000);startupHost.querySelector('.fa-period-add').click();
 pickCalendar(Date.parse(calendarPoints[1].ts),Date.parse(calendarPoints[2].ts)+1000);startupHost.querySelector('.fa-period-add').click();
 ok(startupHost.querySelectorAll('.fa-calendar-period').length===2&&FullAnalysis.state.calendarRanges[0][0]<FullAnalysis.state.calendarRanges[1][0],'calendar periods are listed chronologically even when added backwards');
 pickCalendar(Date.parse(calendarPoints[1].ts),Date.parse(calendarPoints[2].ts)+1000);startupHost.querySelector('.fa-period-add').click();ok(FullAnalysis.state.calendarRanges.length===3,'duplicate periods stay separate');startupHost.querySelectorAll('.fa-period-remove')[1].click();
 pickCalendar(Date.parse(calendarPoints[9].ts),Date.parse(calendarPoints[1].ts));startupHost.querySelector('.fa-period-add').click();ok(FullAnalysis.state.calendarRanges.length===2&&startupHost.querySelector('.fa-period-status').textContent.includes('올바르게'),'reversed calendar period rejected');
 ok(requests.length===calendarCalls&&metadataCalls===calendarMeta&&FullAnalysis.state.display.current.length===24,'editing calendar periods does not query or change the applied result');
 startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.current.length===8&&FullAnalysis.state.selection.kind==='calendar'&&FullAnalysis.state.display.selectionRanges.length===2,'explicit query includes only the union of added periods, with gaps excluded');
 startupHost.querySelector('.fa-rows').scrollIntoView();await waitFor(()=>startupHost.querySelector('.fa-selection-region[data-selection-range="2"]'));
 ok(!!startupHost.querySelector('.fa-selection-region[data-selection-range="1"]'),'calendar periods share a graph with visible region boundaries');
 var calendarLabels=startupHost.querySelector('.fa-row .fa-svg');ok(calendarLabels.querySelectorAll('.fa-period-summary[data-selection-range]').length===2&&FullAnalysis.state.display.selectionRanges.every((range,i)=>{var label=calendarLabels.querySelector('.fa-period-summary[data-selection-range="'+(i+1)+'"]');return label.textContent.includes(local(range[0]).replace('T',' '))&&label.textContent.includes(local(range[1]).replace('T',' '));}),'calendar graph footer lists every selected date range, not the outer bounding period');

 startupHost.querySelector('.fa-equipments input[value="EQ_B"]').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy')&&FullAnalysis.state.display.current.length===16);
 ok(FullAnalysis.state.display.selectionRanges.length===2,'equipment option changes preserve calendar periods and include the new equipment in each period');
 startupHost.querySelector('.fa-equipments input[value="EQ_B"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===8);
 startupHost.querySelector('.fa-period-remove').click();ok(FullAnalysis.state.display.current.length===8&&FullAnalysis.state.calendarDirty,'removing a draft period also waits for explicit query');
 startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));ok(FullAnalysis.state.display.current.length===4&&FullAnalysis.state.display.selectionRanges.length===1,'only the remaining calendar period is applied');
 startupHost.querySelector('.fa-period-clear').click();pickCalendar(Date.parse(calendarPoints[0].ts)-1000,Date.parse(calendarPoints[11].ts)+1000);startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 ok(!FullAnalysis.state.selection&&FullAnalysis.state.display.current.length===24&&!startupHost.querySelector('.fa-calendar-period'),'clearing calendar periods returns to a single date query without a lingering filter');
 // Nested periods include their common wafers in each section, without extra data rows.
 pickCalendar(Date.parse(calendarPoints[0].ts)-1000,Date.parse(calendarPoints[11].ts)+1000);startupHost.querySelector('.fa-period-add').click();
 pickCalendar(Date.parse(calendarPoints[1].ts),Date.parse(calendarPoints[2].ts)+1000);startupHost.querySelector('.fa-period-add').click();startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.current.length===24&&FullAnalysis.state.display.selectionRanges.length===2&&Date.parse(FullAnalysis.state.display.to)>Date.parse(calendarPoints[11].ts),'nested period does not shorten the outer period or duplicate fetched wafers');
 startupHost.querySelector('.fa-rows').scrollIntoView();await waitFor(()=>startupHost.querySelector('.fa-point[data-selection-range="2"]'));
 var repeatedKey=JSON.stringify([calendarPoints[1].ts.slice(0,10),calendarPoints[1].wafer_id]);
 function repeatedPoints(host,selector){return Array.from(host.querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-chamber="dsv1"][data-reference="false"] [data-fa-wafer]')).filter(g=>g.getAttribute('data-fa-wafer')===repeatedKey).map(g=>g.querySelector(selector));}
 var periodGuides=startupHost.querySelectorAll('.fa-scatter-trend');
 ok(periodGuides.length>0&&Array.from(periodGuides).filter(line=>line.dataset.reference==='false').every(line=>['1','2'].includes(line.dataset.selectionRange)),'overlapping periods receive separate trend guides inside their own sections');
 var repeated=repeatedPoints(startupHost,'.fa-point');ok(repeated.length===2&&repeated.map(p=>p.dataset.selectionRange).join()==='1,2'&&Number(repeated[0].getAttribute('cx'))<Number(repeated[1].getAttribute('cx')),'shared wafer appears at separate positions in both overlapping scatter sections');
 repeated[1].dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:100,clientY:100}));ok(document.getElementById('fa-wafer-tooltip').textContent.includes('선택 구간 2'),'overlap tooltip identifies the section actually hovered');
 startupHost.querySelector('.fa-chart-type[data-chart-type="box"]').click();await waitFor(()=>startupHost.querySelector('.fa-boxplot[data-selection-range="2"]'));
 var overlapBoxes=startupHost.querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-chamber="dsv1"][data-reference="false"] .fa-boxplot');ok(overlapBoxes.length===2&&overlapBoxes[0].dataset.count==='11'&&overlapBoxes[1].dataset.count==='2','each overlapping boxplot uses its own complete wafer distribution');
 startupHost.querySelector('.fa-chart-type[data-chart-type="scatter"]').click();startupHost.querySelector('.fa-stat[data-stat="combined"]').click();await waitFor(()=>startupHost.querySelector('.fa-range-mean[data-selection-range="2"]'));
 repeated=repeatedPoints(startupHost,'.fa-range-mean');ok(repeated.length===2&&repeated.map(p=>p.dataset.selectionRange).join()==='1,2','combined scatter preserves both copies of an overlapping wafer');
 startupHost.querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-range-mean[data-selection-range="2"]'));
 ok(repeatedPoints(document.querySelector('.fa-zoom'),'.fa-range-mean').length===2,'zoom retains independent overlapping sections');FullAnalysis.state.zoom.close();
 startupHost.querySelector('.fa-period-remove').click();startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.current.length===4&&FullAnalysis.state.display.selectionRanges.length===1,'removing the outer period retains the inner period and its wafers');
 var warmCounts={};for(var si=0;si<100;si++){warmCounts['unused_'+si]={};for(var st=1;st<=100;st++)warmCounts['unused_'+si][st]=1;}
 var warmRow={sensor_metrics:{count:warmCounts},peaks:{}},warmCache=FullAnalysis.state.source._stepTimingRows;
 for(var wi=0;wi<40;wi++)warmCache['unused-'+wi]=warmRow;
 FullAnalysis.state.display.current.forEach(p=>{delete warmCache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])];});
 startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 var activeWarmCache=FullAnalysis.state.source._stepTimingRows,allowedWarm=new Set(waferHistory.filter(p=>Date.parse(p.ts)>=Date.parse(FullAnalysis.state.display.from)&&Date.parse(p.ts)<=Date.parse(FullAnalysis.state.display.to)).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])));
 ok(FullAnalysis.state.display.current.length===4&&(warmCache===activeWarmCache||Object.keys(warmCache).length===0)&&Object.keys(activeWarmCache).length>=4&&Object.keys(activeWarmCache).every(k=>allowedWarm.has(k))&&!document.getElementById('render-memory-warning'),'refresh prunes unrelated measurements and retains only the current period cache');


 actualSwitchView('overview');await pause();
 var keptChart=document.getElementById('drillTrendChart').firstElementChild;
 document.getElementById('overviewKeepDate').value='2026-09-01';document.getElementById('overviewKeepChoice').checked=true;
 keptChart.scrollLeft=350;window.scrollTo(0,500);await pause();
 actualSwitchView('full-analysis');await pause();
 startupHost.querySelector('.fa-period-clear').click();pickCalendar(Date.parse(calendarPoints[0].ts)-1000,Date.parse(calendarPoints[11].ts)+1000);
 startupHost.querySelector('.fa-query').click();await waitFor(()=>!startupHost.hasAttribute('aria-busy'));
 actualSwitchView('overview');await pause();await pause();
 ok(document.getElementById('overviewKeepDate').value==='2026-09-01'&&document.getElementById('overviewKeepChoice').checked,'phase date query preserves overview date and option controls');
 ok(document.getElementById('drillTrendChart').firstElementChild===keptChart&&document.getElementById('overviewKeepPanel').open&&overviewPaintCalls===0,'returning to overview preserves the same expanded graph without querying again');
 ok(keptChart.scrollLeft===350&&Math.abs(window.scrollY-500)<=1,'returning restores overview horizontal chart scroll and page position');
 actualSwitchView('full-analysis');await pause();
 // Re-query uses real button clicks while responses are delayed and may ignore abort.
 var restartFetch=window.fetch,restartGates=[],previousController=FullAnalysis.state.controller;
 window.fetch=async function(url,opts){if(url==='/api/full-analysis/revision')return await new Promise(resolve=>restartGates.push({release:resolve,signal:opts.signal,url:url,opts:opts}));return restartFetch(url,opts);};
 FullAnalysis.state.calendarRanges=[];FullAnalysis.state.calendarDirty=true;
 startupHost.querySelector('.fa-from').value=local(fixtureNow-3600000);startupHost.querySelector('.fa-to').value=local(fixtureNow);
 startupHost.querySelector('.fa-query').click();await waitFor(()=>restartGates.length===1);var firstPending=FullAnalysis.state.pendingQuery,firstController=FullAnalysis.state.controller;
 ok(previousController.signal.aborted&&!startupHost.querySelector('.fa-query').disabled,'clicking query cancels old background work and keeps the button enabled during metadata loading');
 startupHost.querySelector('.fa-from').value=local(fixtureNow-1200000);var expectedRestartFrom=startupHost.querySelector('.fa-from').value;
 startupHost.querySelector('.fa-query').click();await waitFor(()=>restartGates.length===2);var latestPending=FullAnalysis.state.pendingQuery,latestController=FullAnalysis.state.controller;
 ok(firstController.signal.aborted&&restartGates[0].signal.aborted&&latestController!==firstController&&!startupHost.querySelector('.fa-query').disabled,'a second real click aborts the pending query and starts a replacement immediately');
 restartGates[0].release({ok:true,json:async()=>({model_id:'obsolete',revision:'obsolete',sensors:{}})});await firstPending;
 ok(startupHost.hasAttribute('aria-busy')&&FullAnalysis.state.pendingQuery===latestPending&&!startupHost.querySelector('.fa-query').disabled,'late aborted request cannot clear progress or pending state of the newest query');
 restartGates[1].release(await restartFetch(restartGates[1].url,restartGates[1].opts));await latestPending;
 ok(!startupHost.hasAttribute('aria-busy')&&FullAnalysis.state.display.from===expectedRestartFrom&&FullAnalysis.state.controller===latestController&&!startupHost.querySelector('.fa-query').disabled,'only the newest query publishes its requested period and completes progress');
 startupHost.querySelector('.fa-query').click();await waitFor(()=>restartGates.length===3);var invalidPending=FullAnalysis.state.pendingQuery,invalidController=FullAnalysis.state.controller,keptDisplay=FullAnalysis.state.display;
 startupHost.querySelector('.fa-from').value=local(fixtureNow+86400000);startupHost.querySelector('.fa-query').click();await pause();
 ok(invalidController.signal.aborted&&restartGates.length===3&&!startupHost.hasAttribute('aria-busy')&&!startupHost.querySelector('.fa-query').disabled&&startupHost.querySelector('.fa-status').textContent.includes('올바르게'),'invalid replacement dates still cancel earlier work and leave query enabled with a validation message');
 restartGates[2].release(await restartFetch(restartGates[2].url,restartGates[2].opts));await invalidPending;ok(FullAnalysis.state.display===keptDisplay,'late canceled query cannot overwrite results after invalid replacement dates');window.fetch=restartFetch;
 if(FullAnalysis.state.controller)FullAnalysis.state.controller.abort();await pause();

 FullAnalysis.state.layoutObserver.disconnect();if(FullAnalysis.state.observer)FullAnalysis.state.observer.disconnect();startupHost.innerHTML='';window.fetch=startupFetch;
 await new Promise((resolve,reject)=>{var script=document.createElement('script');script.src='/static/full_analysis.js';script.onload=resolve;script.onerror=reject;document.body.appendChild(script);});requests.length=0;metadataCalls=0;revisionCalls=0;
 function hoverWafer(marker,edge){var r=marker.getBoundingClientRect();marker.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:edge?window.innerWidth-2:r.left+r.width/2,clientY:edge?window.innerHeight-2:r.top+r.height/2}));return document.getElementById('fa-wafer-tooltip');}
 // Controlled measured offsets: score must be unit-invariant and recipe-matched.
 var offsetCache={},offsetCurrent=[],offsetRef=[];
 function offsetPoint(id,recipe,values,reference){var p={tool:'OFFSET_EQ',chamber:'dsv1',recipe:recipe,wafer_id:id,ts:'2026-11-17T01:00:00'};var metrics={},counts={};Object.keys(values).forEach(function(sensor){metrics[sensor]={1:values[sensor]};counts[sensor]={1:1};});offsetCache[JSON.stringify(['2026-11-17',id])]={sensor_metrics:{mean:metrics,count:counts},valve_phases:{version:2,status:'ok',steps:{supply:[1],wait:[1],process:[1],discharge:[1]}}};(reference?offsetRef:offsetCurrent).push(p);return p;}
 offsetPoint('base1','A',{unit:100,scaled:1000000,weak:1000000,zero:0,equal:7},true);offsetPoint('base2','A',{unit:100,scaled:1000000,weak:1000000,zero:0,equal:7},true);
 offsetPoint('sample1','A',{unit:110,scaled:1100000,weak:1000001,zero:2,equal:7},false);offsetPoint('sample2','A',{unit:110,scaled:1100000,weak:1000001,zero:2,equal:7},false);
 var offsetPhase=['supply','가압','#2563eb'],offsetUtils=FullAnalysis.utils;
 function offsetOf(sensor,current,ref){return offsetUtils.offsetCandidate(current||offsetCurrent,ref||offsetRef,offsetCache,sensor,offsetPhase);}
 ok(Math.abs(offsetOf('unit').score-10/11)<1e-12&&offsetOf('unit').score===offsetOf('scaled').score,'offset scores normalize measurement units against their own reference scale');
 ok(offsetOf('unit').score>offsetOf('weak').score&&offsetOf('equal').score===0,'large raw units do not outrank larger relative offsets and equal means score zero');
 var unitComparison=offsetOf('unit').comparisons[0];
 ok(unitComparison.referenceMean===100&&unitComparison.analysisMean===110&&unitComparison.signedOffset===10&&unitComparison.absoluteOffset===10&&unitComparison.referenceCount===2&&unitComparison.analysisCount===2,'offset explanation records the same reference and analysis averages used for ranking');
 offsetPoint('Bbase','B',{unit:200},true);offsetPoint('Bsample','B',{unit:190},false);
 var mixedOffset=offsetOf('unit');offsetRef.pop();offsetCurrent.pop();
 ok(mixedOffset.comparisons.length===2&&mixedOffset.comparisons.find(c=>c.recipe==='B').signedOffset===-10&&mixedOffset.offset===10,'opposite recipe shifts stay separate instead of canceling in a pooled offset');

 ok(Number.isFinite(offsetOf('zero').score)&&offsetOf('zero').score>0&&offsetOf('zero').score<=1,'constant zero reference is safe and normalized to zero through one');
 var wrongRecipe=offsetRef.map(p=>Object.assign({},p,{recipe:'OTHER'}));ok(offsetOf('unit',offsetCurrent,wrongRecipe).assessed===0,'another recipe cannot supply a reference baseline');
 ok(offsetOf('unit',offsetCurrent,[]).assessed===0&&offsetOf('unknown').assessed===0,'missing reference or sensor data cannot enter offset ranking');
 var rankedOffset=await offsetUtils.rankPhaseOffsets(offsetCurrent,offsetRef,offsetCache,['unit','scaled','weak','equal'],offsetUtils.phaseCatalog().slice(0,4));
 ok(rankedOffset.top.length===12&&rankedOffset.top.every(x=>x.score>0&&x.sensor!=='equal'),'each phase independently selects its three largest positive sensor offsets');
 ok(rankedOffset.top.every((x,i)=>!i||offsetUtils.comparePhaseOrder(rankedOffset.top[i-1],x)<=0)&&new Set(rankedOffset.top.map(x=>x.offsetRank)).size===3,'per-phase ranks restart at one and results remain in phase order');
 var duplicateScopes=offsetCurrent.map(p=>Object.assign({},p,{tool:'OTHER_EQ',chamber:'dsv2'})),duplicateRefs=offsetRef.map(p=>Object.assign({},p,{tool:'OTHER_EQ',chamber:'dsv2'}));
 var deduplicatedRanks=await offsetUtils.rankPhaseOffsets(offsetCurrent.concat(duplicateScopes),offsetRef.concat(duplicateRefs),offsetCache,['unit','scaled','weak','equal'],offsetUtils.phaseCatalog().slice(0,4));
 ok(['supply','wait','process','discharge'].every(phase=>{var items=deduplicatedRanks.top.filter(item=>item.phase[0]===phase);return items.length===3&&new Set(items.map(item=>item.sensor)).size===3&&items.map(item=>item.offsetRank).join()==='1,2,3';}),'multiple chamber candidates for one sensor do not take multiple top-three slots in a phase');

 var offsetAborted=new AbortController();offsetAborted.abort();var offsetCancelled=false;try{await offsetUtils.rankPhaseOffsets(offsetCurrent,offsetRef,offsetCache,['unit'],[offsetPhase],offsetAborted.signal);}catch(e){offsetCancelled=true;}ok(offsetCancelled,'offset ranking respects request cancellation');
 var chamberPoints=[];
 function comparePoint(id,ch,recipe,values){var p=offsetPoint(id,recipe,values,false);p.chamber=ch;chamberPoints.push(p);return p;}
 comparePoint('ch1','dsv1','A',{unit:100,scaled:1000000,weak:1000000,equal:7});comparePoint('ch2','dsv2','A',{unit:110,scaled:1100000,weak:1000001,equal:7});
 var pairOffset=offsetUtils.chamberOffsetCandidate(chamberPoints,offsetCache,'unit',offsetPhase),scaledPair=offsetUtils.chamberOffsetCandidate(chamberPoints,offsetCache,'scaled',offsetPhase);
 ok(pairOffset.assessed===2&&pairOffset.groups[0].chambers.length===2&&pairOffset.offset===10,'two-chamber comparison measures chamber offset with both chambers in the plot');
 ok(Math.abs(pairOffset.score-scaledPair.score)<1e-12,'chamber comparison is invariant to sensor units');
 ok(offsetUtils.maxDifferenceChambers(pairOffset).length===2,'a symmetric two-chamber difference marks both tied chambers rather than blaming an arbitrary first chamber');
 var pairRanks=await offsetUtils.rankChamberOffsets(chamberPoints,offsetCache,['unit','scaled','weak','equal'],[offsetPhase]);
 ok(pairRanks.top.length===2&&pairRanks.top.every(x=>x.sensor==='unit'||x.sensor==='scaled'),'tiny offsets and equal sensor levels are excluded from chamber results');
 var mismatch=chamberPoints.map((p,i)=>Object.assign({},p,{recipe:String(i)}));ok(offsetUtils.chamberOffsetCandidate(mismatch,offsetCache,'unit',offsetPhase).assessed===0,'different recipes are never treated as chamber offsets');
 comparePoint('ch3','dsv3','A',{unit:150,scaled:1500000,weak:1000000,equal:7});
 ok(offsetUtils.chamberOffsetCandidate(chamberPoints,offsetCache,'unit',offsetPhase).chamber==='dsv3','multi-chamber comparison identifies the chamber farthest from peer median');
 var worstThree=offsetUtils.maxDifferenceChambers(offsetUtils.chamberOffsetCandidate(chamberPoints,offsetCache,'unit',offsetPhase));ok(worstThree.length===1&&worstThree[0].chamber==='dsv3','only the greatest normalized chamber difference is flagged when one chamber is clearly worst');
 var chamberRanks=await offsetUtils.rankChamberOffsets(chamberPoints,offsetCache,['unit','scaled'],offsetUtils.phaseCatalog().slice(0,4));
 ok(chamberRanks.top.length===8&&chamberRanks.top.every((x,i)=>!i||offsetUtils.comparePhaseOrder(chamberRanks.top[i-1],x)<=0),'chamber comparison ranks available sensors separately for all four phases');
 var chamberCancelled=false;try{await offsetUtils.rankChamberOffsets(chamberPoints,offsetCache,['unit'],[offsetPhase],offsetAborted.signal);}catch(e){chamberCancelled=true;}ok(chamberCancelled,'chamber ranking respects cancellation');
 var phasePreview=document.createElement('section');document.body.appendChild(phasePreview);
 var previewPoints=waferHistory.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1').slice(),previewReference=previewPoints.slice(2,8),previewSource={model_id:'fixture'};
 var previewTransfer={analysis:{points:previewPoints,timeSegments:[[Date.parse(previewPoints[0].ts),Date.parse(previewPoints[previewPoints.length-1].ts)]]},reference:{points:previewReference}};
 await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);
 var previewCards=Array.from(phasePreview.querySelectorAll('.phase-preview-card'));
 ok(previewCards.length===3&&previewCards.every(c=>c.querySelector('.fa-svg')&&c.dataset.equipment==='EQ_A'&&c.dataset.chamber==='dsv1'),'preview defaults to three supply-phase scatter graphs before tab initialization');
 ok(previewCards.every((c,i)=>Number(c.dataset.offsetScore)>0&&Number(c.dataset.offsetScore)<=1&&(!i||['supply','wait','process','discharge'].indexOf(previewCards[i-1].dataset.phase)<=['supply','wait','process','discharge'].indexOf(c.dataset.phase))),'preview displays positive normalized offset scores in process phase order');
 ok(new Set(previewCards.map(c=>Number(c.dataset.offsetRank))).size===3&&Math.max(...previewCards.map(c=>Number(c.dataset.offsetRank)))===3,'preview shows ranks one through three independently within each phase');
 ok(previewCards.every(card=>!card.querySelector('.phase-offset-summary,.phase-offset-rank,.phase-offset-recipe')&&!card.textContent.includes('정규화 차이')&&!card.textContent.includes('평균 절대 차이')),'reference preview cards remove ranking and offset explanation panels');
 ok(previewCards.every(card=>Array.from(card.querySelectorAll('.fa-preview-offset')).length>0&&Array.from(card.querySelectorAll('.fa-preview-offset')).every(label=>Math.abs(Number(label.dataset.analysisMean)-Number(label.dataset.referenceMean)-Number(label.dataset.value))<1e-10)),'graphs display only signed analysis-minus-reference offsets in original units');
 ok(previewCards.every(card=>card.querySelector('.fa-svg .fa-preview-offset').textContent.startsWith('오프셋 +')),'offset value is drawn inside SVG and keeps its direction');

 ok(previewCards.every(card=>card.querySelectorAll('.fa-offset-reference-mean').length===2&&card.querySelectorAll('.fa-offset-analysis-mean').length===1&&card.querySelectorAll('.fa-offset-arrow').length===1),'each reference preview graph draws its baseline on both panels and an analysis mean with a displacement arrow');
 ok(previewCards.every(card=>{var arrow=card.querySelector('.fa-offset-arrow'),line=arrow.querySelector('line'),ref=card.querySelector('.fa-chamber-segment[data-reference="false"] .fa-offset-reference-mean'),actual=card.querySelector('.fa-offset-analysis-mean');return Number(line.getAttribute('y1'))===Number(ref.getAttribute('y1'))&&Number(line.getAttribute('y2'))===Number(actual.getAttribute('y1'))&&Number(line.getAttribute('y1'))>Number(line.getAttribute('y2'))&&Math.abs(Number(arrow.dataset.analysisMean)-Number(arrow.dataset.referenceMean)-Number(arrow.dataset.value))<1e-10;}),'offset arrows connect the exact mean Y coordinates and point upward for a positive displacement');
 // Mixed recipes must still render one signed offset, with matched-recipe weighting.
 var mixedPreview=document.createElement('section');document.body.appendChild(mixedPreview);
 var mixedCurrent=previewPoints.slice(0,8).map((p,i)=>Object.assign({},p,{recipe:i<2?'A':'B'})),mixedRef=previewPoints.slice(2,8).map((p,i)=>Object.assign({},p,{recipe:i<4?'A':'B'}));
 await FullAnalysis.renderOverviewPreview(mixedPreview,{analysis:{points:mixedCurrent},reference:{points:mixedRef}},previewSource);
 var mixedCards=Array.from(mixedPreview.querySelectorAll('.phase-preview-card'));
 ok(mixedCards.length>0&&mixedCards.every(card=>card.querySelectorAll('.fa-preview-offset').length===1&&card.querySelectorAll('.fa-offset-arrow').length===1),'multiple recipes display exactly one offset annotation and arrow per sensor graph');
 mixedCards.forEach(function(card){
   var phase=FullAnalysis.utils.phaseCatalog().find(p=>p[0]===card.dataset.phase),candidate=FullAnalysis.utils.offsetCandidate(mixedCurrent,mixedRef,previewSource._phasePreviewCache.rows,card.dataset.sensor,phase),total=candidate.comparisons.reduce((n,c)=>n+c.analysisCount,0),expected=candidate.comparisons.reduce((n,c)=>n+c.signedOffset*c.analysisCount/total,0),label=card.querySelector('.fa-preview-offset');
   ok(candidate.comparisons.length===2&&Math.abs(Number(label.dataset.value)-expected)<1e-8,'one offset uses analysis-count weighting of matched recipe differences');
 });
 var mixedAxis=mixedCards[0].querySelector('.fa-y-controls');mixedAxis.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));
 ok(mixedCards[0].querySelectorAll('.fa-preview-offset').length===1,'Y-axis redraw does not duplicate the offset');
 FullAnalysis.cancelOverviewPreview(mixedPreview);mixedPreview.remove();
 ok(previewCards.every(c=>!c.querySelector('.fa-cluster-outlier')&&c.querySelector('.fa-chamber-segment').dataset.reference==='true'),'preview places reference graphs first and does not label cluster outliers as offset rankings');
 ok(previewCards.every(c=>c.querySelector('h3').textContent.includes('DSV1')&&!c.querySelector('h3').textContent.includes('dsv1')),'preview chamber headings use uppercase DSV');
 ok(previewCards.every(c=>c.querySelector('h3').firstElementChild.classList.contains('fa-row-sensor')&&c.querySelector('h3').firstElementChild.textContent===c.dataset.sensor),'preview headings lead with the emphasized sensor name');
 var previewHover=previewCards[0].querySelector('.fa-point[data-reference="false"]'),previewTitle=previewHover.parentElement.querySelector('title').textContent,previewTip=hoverWafer(previewHover);
 ok(!previewTip.hidden&&/^\d{4}-\d{2}-\d{2}$/.test(previewTip.querySelector('.fa-tooltip-date').textContent)&&/^\d{2}:\d{2}:\d{2}$/.test(previewTip.querySelector('.fa-tooltip-time').textContent),'preview hover separates readable date and time before tab initialization');
 ok(parseFloat(getComputedStyle(previewTip.querySelector('.fa-tooltip-value strong')).fontSize)>parseFloat(getComputedStyle(previewTip.querySelector('.fa-tooltip-meta')).fontSize)&&parseFloat(getComputedStyle(previewTip.querySelector('.fa-tooltip-date')).fontSize)>parseFloat(getComputedStyle(previewTip.querySelector('.fa-tooltip-meta')).fontSize),'tooltip emphasizes value and date over secondary metadata');
 previewCards[0].querySelector('.fa-chart-scroll').dispatchEvent(new Event('mouseleave'));ok(previewTip.hidden&&previewHover.parentElement.querySelector('title').textContent===previewTitle,'hiding rich hover restores its accessible fallback text');

 ok(previewCards.every(c=>['T_950','P_950','d_001_PV','d_004_PV','__duration__'].includes(c.dataset.sensor)),'default preview candidates are favorite sensors and duration only');
 ok(!FullAnalysis.state.host&&!FullAnalysis.state.selection&&!FullAnalysis.state.display,'preview does not initialize or overwrite the full analysis tab');
 var chamberHost=document.createElement('section');document.body.appendChild(chamberHost);
 var chamberTransfer={analysis:{points:waferHistory.filter(p=>p.tool==='EQ_A'&&Number(p.wafer_id.split('_').pop())<10)}};
 await FullAnalysis.renderOverviewPreview(chamberHost,chamberTransfer,{model_id:'fixture'},{chamberCompare:true});
 var chamberCards=Array.from(chamberHost.querySelectorAll('.phase-preview-card'));ok(chamberCards.length===3&&chamberHost.querySelector('h2').textContent.includes('챔버 비교'),'chamber preview works without a reference and shows three sensors per phase');
 [phasePreview,chamberHost].forEach(function(host){
   var groups=Array.from(host.querySelectorAll('.phase-preview-group'));
   ok(groups.map(group=>group.dataset.phase).join()==='supply'&&groups.every(group=>{var cards=Array.from(group.querySelectorAll('.phase-preview-card'));return cards.length===3&&new Set(cards.map(card=>card.dataset.sensor)).size===3&&cards.map(card=>card.dataset.offsetRank).join()==='1,2,3';}),'both overview analyses have separate ordered phase sections with three unique sensors and local ranks');
 });


 for(var previewHost of [phasePreview,chamberHost]){
   var phaseSwitchCalls=requests.length,phaseSwitchRevisions=revisionCalls,phaseSwitchMetadata=metadataCalls,originalSupply=previewHost.querySelector('.phase-preview-group');
   var phaseButtons=Array.from(previewHost.querySelectorAll('.phase-preview-phase'));
   ok(phaseButtons.map(b=>b.dataset.phase).join()==='supply,wait,process,discharge'&&phaseButtons.filter(b=>b.getAttribute('aria-pressed')==='true').map(b=>b.dataset.phase).join()==='supply','both overview analyses start with supply selected and no all button');
   for(var selectedPhase of ['wait','process','discharge','supply']){
     previewHost.querySelector('.phase-preview-phase[data-phase="'+selectedPhase+'"]').click();
     await waitFor(()=>!previewHost.hasAttribute('aria-busy'));
     ok(previewHost.querySelectorAll('.phase-preview-group').length===1&&previewHost.querySelector('.phase-preview-group').dataset.phase===selectedPhase&&previewHost.querySelectorAll('.phase-preview-card').length===3&&Array.from(previewHost.querySelectorAll('.phase-preview-card')).every(card=>card.dataset.phase===selectedPhase),'phase click displays the precomputed graphs for the selected phase');
     ok(requests.length===phaseSwitchCalls&&revisionCalls===phaseSwitchRevisions&&metadataCalls===phaseSwitchMetadata,'switching phase performs no measurement, revision or metadata query');
     ok(previewHost.querySelector('.fa-svg'),'every phase graph was prepared by the first analysis');
     ok(Array.from(previewHost.querySelectorAll('.phase-preview-phase')).filter(b=>b.getAttribute('aria-pressed')==='true').map(b=>b.dataset.phase).join()===selectedPhase,'exactly one phase button remains active');
   }
   ok(previewHost.querySelector('.phase-preview-group')===originalSupply,'returning to supply restores the original graph and axis controls without rebuilding');
   var currentGraph=previewHost.querySelector('.fa-svg'),samePhaseRequests=requests.length;
   previewHost.querySelector('.phase-preview-phase[data-phase="supply"]').click();await new Promise(r=>setTimeout(r,20));
   ok(previewHost.querySelector('.fa-svg')===currentGraph&&requests.length===samePhaseRequests,'clicking the active phase keeps the graph without clearing or querying it');
 }
 chamberCards=Array.from(chamberHost.querySelectorAll('.phase-preview-card'));
 previewCards=Array.from(phasePreview.querySelectorAll('.phase-preview-card'));
 chamberCards[0].scrollIntoView();await waitFor(()=>chamberCards[0].querySelector('.fa-svg'));
 ok(chamberCards[0].querySelectorAll('.fa-chamber-segment').length===2&&!chamberHost.querySelector('[data-reference="true"]'),'chamber comparison uses the original phase scatter renderer with both selected chambers and no reference');
 ok(chamberCards[0].querySelectorAll('.fa-chamber-anomaly-badge').length===2&&chamberCards[0].querySelectorAll('.fa-chamber-anomaly-label').length===2,'tied maximum chamber names carry visible red exclamation badges in the actual comparison graph');
 ok(chamberCards[0].querySelector('.phase-chamber-anomaly-summary').textContent.includes('공동 최대')&&Array.from(chamberCards[0].querySelectorAll('.fa-chamber-anomaly-badge')).every(badge=>badge.getAttribute('aria-label').includes(badge.closest('.fa-chamber-segment').dataset.equipment)&&badge.getAttribute('aria-label').includes(badge.closest('.fa-chamber-segment').dataset.chamber.toUpperCase())),'anomaly summary and accessible graph labels identify the exact equipment and chamber');
 ok(!phasePreview.querySelector('.fa-chamber-anomaly-badge,.phase-chamber-anomaly-summary'),'reference interval comparison never receives chamber-comparison warning labels');

 ok(chamberCards.every(c=>c.querySelector('.fa-y-controls'))&&!chamberHost.querySelector('.phase-preview-detail'),'each comparison graph supports its own Y-axis scale');
 ok(chamberCards.every(c=>['T_950','P_950','d_001_PV','d_004_PV','__duration__'].includes(c.dataset.sensor)),'chamber comparison excludes nonfavorite candidates before selecting its top five');
 var chamberFavoriteKey='semes-full-analysis-sensor-favorites-v1:'+JSON.stringify('fixture'),chamberFavoriteSaved=localStorage.getItem(chamberFavoriteKey);
 localStorage.setItem(chamberFavoriteKey,JSON.stringify({T_950:false,P_950:false,S_950:true,d_001_PV:false,d_004_PV:false,__duration__:false}));
 await FullAnalysis.renderOverviewPreview(chamberHost,chamberTransfer,{model_id:'fixture'},{chamberCompare:true});
 var favoriteChamberCards=Array.from(chamberHost.querySelectorAll('.phase-preview-card'));
 ok(favoriteChamberCards.length>0&&favoriteChamberCards.every(c=>c.dataset.sensor==='S_950'),'chamber comparison honors persisted favorite additions and removals for the source model');
 localStorage.setItem(chamberFavoriteKey,JSON.stringify({T_950:false,P_950:false,S_950:false,d_001_PV:false,d_004_PV:false,__duration__:false}));
 await FullAnalysis.renderOverviewPreview(chamberHost,chamberTransfer,{model_id:'fixture'},{chamberCompare:true});
 ok(!chamberHost.querySelector('.phase-preview-card')&&chamberHost.textContent.includes('즐겨찾기 항목을 선택'),'chamber comparison with empty favorites shows guidance without falling back to other sensors');
 if(chamberFavoriteSaved===null)localStorage.removeItem(chamberFavoriteKey);else localStorage.setItem(chamberFavoriteKey,chamberFavoriteSaved);
 FullAnalysis.cancelOverviewPreview(chamberHost);
 FullAnalysis.cancelOverviewPreview(chamberHost);chamberHost.remove();phasePreview.scrollIntoView();
 var previewCalls=requests.length,otherDomain=previewCards[1].querySelector('.fa-stage').dataset.yMax;
 function previewAxis(card,minimum,maximum){var form=card.querySelector('.fa-y-controls');form.querySelector('.fa-y-min').value=minimum;form.querySelector('.fa-y-max').value=maximum;form.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));}
 previewAxis(previewCards[0],'-10','200');
 ok(previewCards[0].querySelector('.fa-stage').dataset.yMin==='-10'&&previewCards[0].querySelector('.fa-stage').dataset.yMax==='200','preview axis applies before full tab initialization');
 ok(previewCards[1].querySelector('.fa-stage').dataset.yMax===otherDomain&&requests.length===previewCalls&&!FullAnalysis.state.host,'preview axis changes only its graph and makes no query or tab initialization');
 previewAxis(previewCards[0],'20','10');ok(previewCards[0].querySelector('.fa-y-status').textContent.includes('작아야')&&previewCards[0].querySelector('.fa-stage').dataset.yMin==='-10','invalid preview bounds preserve the last valid range');
 await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);previewCards=Array.from(phasePreview.querySelectorAll('.phase-preview-card'));
 ok(previewCards[0].querySelector('.fa-y-min').value==='-10'&&previewCards[0].querySelector('.fa-stage').dataset.yMax==='200','preview rerender retains its own axis bounds');
 previewCards[0].querySelector('.fa-y-reset').click();ok(previewCards[0].querySelector('.fa-y-min').value===''&&previewCards[0].querySelector('.fa-stage').dataset.yMin!=='-10','preview axis reset restores measured automatic limits');

 await FullAnalysis.renderOverviewPreview(phasePreview,{analysis:previewTransfer.analysis,reference:{points:previewReference.map(p=>Object.assign({},p,{recipe:'OTHER'}))}},previewSource);
 ok(!phasePreview.querySelector('.fa-chamber-segment[data-reference="true"]')&&phasePreview.textContent.includes('기준 구간 없음'),'preview never substitutes REF from another recipe');
 var favoritePreviewKey='semes-full-analysis-sensor-favorites-v1:'+JSON.stringify('fixture'),favoritePreviewSaved=localStorage.getItem(favoritePreviewKey);
 localStorage.setItem(favoritePreviewKey,JSON.stringify({T_950:false,P_950:false,S_950:true,d_001_PV:false,d_004_PV:false,__duration__:false}));
 var savedFavoriteModel=FullAnalysis.state.favoriteModel,savedFavoriteOverrides=FullAnalysis.state.favoriteOverrides;FullAnalysis.state.favoriteModel='fixture';FullAnalysis.state.favoriteOverrides={T_950:true,S_950:false};
 await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);
 ok(phasePreview.querySelectorAll('.phase-preview-card').length===1&&Array.from(phasePreview.querySelectorAll('.phase-preview-card')).every(c=>c.dataset.sensor==='S_950'),'preview honors current persisted favorites even when the full-tab favorite state is stale');
 localStorage.setItem(favoritePreviewKey,JSON.stringify({T_950:false,P_950:false,S_950:false,d_001_PV:false,d_004_PV:false,__duration__:false}));
 await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);ok(!phasePreview.querySelector('.phase-preview-card')&&phasePreview.textContent.includes('즐겨찾기 항목을 선택'),'empty favorites never fall back to nonfavorite sensors');
 if(favoritePreviewSaved===null)localStorage.removeItem(favoritePreviewKey);else localStorage.setItem(favoritePreviewKey,favoritePreviewSaved);
 FullAnalysis.state.favoriteModel=savedFavoriteModel;FullAnalysis.state.favoriteOverrides=savedFavoriteOverrides;
 var previewRequests=requests.length;await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);
 ok(requests.length===previewRequests,'unchanged preview reuses measured wafer summaries');
 phasePreview.style.width='360px';await pause();await pause();ok(Array.from(phasePreview.querySelectorAll('.fa-chart-scroll')).every(p=>p.scrollWidth<=p.clientWidth+2),'preview scatter graphs fit a narrow viewport');
 var sparseTransfer={analysis:{points:previewPoints.slice(0,2)}};await FullAnalysis.renderOverviewPreview(phasePreview,sparseTransfer,previewSource);
 ok(!phasePreview.querySelector('.phase-preview-card')&&phasePreview.textContent.includes('기준 구간을 선택')&&phasePreview.querySelector('.phase-preview-detail'),'missing reference produces an honest empty result with access to detail analysis');
 var previewFetch=window.fetch,releasePreview,previewStarted=false,gatePreview=new Promise(r=>{releasePreview=r;});
 window.fetch=async function(url,opts){if(url==='/api/full-analysis/revision'&&!previewStarted){previewStarted=true;await gatePreview;}return previewFetch(url,opts);};
 var oldPreview=FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);await waitFor(()=>previewStarted);
 await FullAnalysis.renderOverviewPreview(phasePreview,sparseTransfer,previewSource);var currentPreviewText=phasePreview.textContent;releasePreview();await oldPreview;
 ok(phasePreview.textContent===currentPreviewText&&!phasePreview.querySelector('.phase-preview-card'),'late responses cannot replace a newer preview');window.fetch=previewFetch;
 var firstPhaseGate,firstPhaseFetches=0,firstPhaseRelease;
 firstPhaseGate=new Promise(resolve=>firstPhaseRelease=resolve);
 window.fetch=async function(url,opts){if(url==='/api/full-analysis/revision'){firstPhaseFetches++;if(firstPhaseFetches===1)await firstPhaseGate;}return previewFetch(url,opts);};
 var firstPhaseRun=FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,previewSource);
 await waitFor(()=>firstPhaseFetches===1);
 phasePreview.querySelector('.phase-preview-phase[data-phase="process"]').click();
 ok(firstPhaseFetches===1&&phasePreview.hasAttribute('aria-busy'),'choosing another phase during initial calculation does not cancel or restart the query');
 firstPhaseRelease();await firstPhaseRun;
 ok(phasePreview.querySelector('.phase-preview-group').dataset.phase==='process'&&phasePreview.querySelector('.fa-svg'),'initial calculation displays the latest chosen phase from its precomputed graphs');
 var readyPhaseRequests=requests.length,readyPhaseRevisions=revisionCalls;
 phasePreview.querySelector('.phase-preview-phase[data-phase="wait"]').click();
 ok(requests.length===readyPhaseRequests&&revisionCalls===readyPhaseRevisions&&phasePreview.querySelector('.phase-preview-group').dataset.phase==='wait','next phase is available synchronously without any query');
 previewSource._overviewPreviewPhase='supply';window.fetch=previewFetch;
 await FullAnalysis.renderOverviewPreview(phasePreview,previewTransfer,{model_id:'different'});ok(phasePreview.textContent.includes('모델이 변경')&&!phasePreview.querySelector('.phase-preview-card'),'preview rejects another model rather than drawing stale scores');
 FullAnalysis.cancelOverviewPreview(phasePreview);phasePreview.remove();
 await FullAnalysis.init();var app=document.getElementById('fullAnalysisApp');
 ok(!app.querySelector('.fa-show-trend').checked&&!app.querySelector('.fa-scatter-trend'),'default scatter view has no trend guides until explicitly enabled');
 var beforeTrendToggle=requests.length,trendMetadata=metadataCalls,trendRevisions=revisionCalls,trendController=FullAnalysis.state.controller;
 app.querySelector('.fa-show-trend').click();await waitFor(()=>app.querySelector('.fa-scatter-trend'));
 ok(requests.length===beforeTrendToggle&&metadataCalls===trendMetadata&&revisionCalls===trendRevisions&&FullAnalysis.state.controller===trendController,'enabling trend guides reuses cached measurements without querying or cancelling background work');
 app.querySelector('.fa-show-trend').click();ok(!app.querySelector('.fa-scatter-trend')&&!app.textContent.includes('실선: 5매 이동평균'),'disabling trend removes guides and their note immediately');
 app.querySelector('.fa-show-trend').click();await waitFor(()=>app.querySelector('.fa-scatter-trend'));

 function sensorRow(){return app.querySelector('.fa-row[data-sensor="T_950"]');}
 ok(FullAnalysis.state.chartType==='scatter'&&app.querySelector('.fa-chart-type[data-chart-type="scatter"]').getAttribute('aria-pressed')==='true'&&!app.querySelector('.fa-boxplot'),'scatter is the default and box plot is an explicit option');
 function plotType(type){app.querySelector('.fa-chart-type[data-chart-type="'+type+'"]').click();}
 ok(!app.querySelector('.fa-chart-layout')&&FullAnalysis.state.chartLayout==='overview'&&app.querySelector('.fa-chart-width-status').textContent==='한눈에 보기'&&app.querySelector('.fa-chart-overview').getAttribute('aria-pressed')==='true'&&app.querySelector('.fa-chart-overview').textContent==='자동 너비로 보기','graphs default to overview with matching button state');
 ok(Array.from(app.querySelectorAll('.fa-chart-scroll')).every(p=>p.scrollWidth<=p.clientWidth+2),'initial overview graphs fit without horizontal scrolling');
 function redrawCharts(){app.querySelector('.fa-stat[data-stat="'+FullAnalysis.state.stat+'"]').click();}
 ok(!FullAnalysis.state.customPhases.length&&!app.textContent.includes('이전 빌드 단계'),'previous-build common storage is not restored');
 ok(FullAnalysis.state.customStorageKey==='semes-full-analysis-custom-phases-v2:fixture-install:fixture-build','custom phases use install and build identity');

 var sidebar=app.querySelector('.fa-sidebar'),workspace=app.querySelector('.fa-workspace');
 ok(!!sidebar&&!!workspace,'analysis workspace and right selection sidebar exist');
 ok(Math.abs(workspace.querySelector('.fa-controls').getBoundingClientRect().top-app.getBoundingClientRect().top)<2,'period controls start at top without a blank panel-toggle row');
 var graphActions=app.querySelector('.fa-chart-actions'),viewButtons=Array.from(graphActions.querySelectorAll('button'));
 ok(workspace.contains(graphActions)&&viewButtons.length===3&&viewButtons[0].classList.contains('fa-chart-overview')&&graphActions.querySelectorAll('.fa-chart-type').length===2,'three view controls are grouped above the graph area');
 ok(getComputedStyle(graphActions).justifyContent==='flex-end'&&viewButtons[2].getBoundingClientRect().right>workspace.getBoundingClientRect().left+workspace.clientWidth*.8,'view buttons align to the right');
 ok(viewButtons.every(b=>parseFloat(getComputedStyle(b).fontSize)>=14&&b.getBoundingClientRect().height>=42),'view buttons use larger text and click targets');
 ok(graphActions.getBoundingClientRect().width<workspace.clientWidth*.85&&graphActions.getBoundingClientRect().height<=viewButtons[0].getBoundingClientRect().height+15,'gray view toolbar wraps the buttons with compact padding instead of filling the graph width');
 app.querySelector('.fa-chart-overview').click();ok(FullAnalysis.state.chartLayout==='fit','automatic width remains available from the default overview');

 ok(!app.querySelector('.fa-sidebar-width')&&!app.textContent.includes('옵션 패널 너비'),'option panel width selection is removed');
 ok(app.querySelector('.fa-sidebar-toggle').getAttribute('aria-expanded')==='true'&&app.querySelector('.fa-sidebar-toggle').getAttribute('aria-controls')===sidebar.id,'panel toggle starts expanded and identifies its controlled panel');
 ok(Array.from(sidebar.querySelectorAll('.fa-equipment-chambers label')).every(label=>!label.textContent.includes('dsv')&&label.textContent.includes('DSV')),'chamber checkboxes use uppercase DSV labels while keeping original values');
 ok(sidebar.getBoundingClientRect().left>=workspace.getBoundingClientRect().right,'selection sidebar is to the right of analysis');
 ['.fa-equipments','.fa-equipment-chamber-choices','.fa-sensor-search','.fa-sensors'].forEach(function(selector){ok(sidebar.contains(app.querySelector(selector)),selector+' is in right sidebar');});
 ok(!app.querySelector('details,summary'),'selection sections have no individual collapse toggles');
 ok(sidebar.querySelectorAll('.fa-selection-section').length===5&&workspace.contains(app.querySelector('.fa-show-trend'))&&app.querySelector('.fa-trend-option').previousElementSibling===app.querySelector('.fa-statistics')&&Array.from(sidebar.querySelectorAll('.fa-selection-section')).every(s=>s.getBoundingClientRect().height>0),'equipment, chamber and sensor sections always visible');

 ok(FullAnalysis.state.loaded&&FullAnalysis.state.display.current.length===24,'full analysis loads current equipment measured cohort');
 var progressFetch=window.fetch,progressStage=0,releaseProgress,releaseProgressSecond,progressGate=new Promise(r=>{releaseProgress=r;}),progressSecond=new Promise(r=>{releaseProgressSecond=r;});
 var progressHistory=waferHistory,progressSeed=waferHistory.find(p=>p.tool==='EQ_A'&&p.chamber==='dsv1'),progressExtras=Array.from({length:80},(_,i)=>Object.assign({},progressSeed,{wafer_id:'progress_'+i,ts:new Date(Date.parse(progressSeed.ts)+i*1000).toISOString()}));
 progressExtras.forEach(p=>{rows[p.wafer_id]=Object.assign({},rows[progressSeed.wafer_id],{wid:p.wafer_id,date:p.ts.slice(0,10)});});waferHistory=progressHistory.concat(progressExtras);
 window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'){progressStage++;if(progressStage===1)await progressGate;else if(progressStage===2)await progressSecond;}return progressFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>progressStage===1);
 ok(!app.querySelector('.fa-progress').hidden&&app.querySelector('.fa-query-progress').tagName==='PROGRESS'&&app.querySelector('.fa-query-progress').value===0&&app.querySelector('.fa-progress-percent').textContent==='0%','query uses an accessible progress bar and waits for actual batch completion');
 var backgroundController=FullAnalysis.state.controller;actualSwitchView('settings');actualSwitchView('full-analysis');actualSwitchView('settings');await pause();ok(FullAnalysis.state.controller===backgroundController&&!backgroundController.signal.aborted&&progressStage===1,'tab reentry does not cancel or restart a pending batch');
 releaseProgress();await waitFor(()=>progressStage===2);
 ok(app.querySelector('.fa-query-progress').value>0&&app.querySelector('.fa-query-progress').value<100&&app.hasAttribute('aria-busy'),'bar advances only after the first batch and remains incomplete while the second is pending');
 releaseProgressSecond();await waitFor(()=>!app.hasAttribute('aria-busy'));window.fetch=progressFetch;
 ok(app.querySelector('.fa-query-progress').value===100&&app.querySelector('.fa-progress-label').textContent==='조회 완료'&&app.querySelector('.fa-status').hidden,'successful query completes the bar at 100 percent without a summary line');
 ok(document.getElementById('view-settings').classList.contains('active')&&FullAnalysis.state.display.current.length===104,'all measurement batches finish while another tab stays active');var backgroundCalls=requests.length;actualSwitchView('full-analysis');await pause();ok(requests.length===backgroundCalls,'returning shows completed background results without extra measurement queries');
 waferHistory=progressHistory;progressExtras.forEach(p=>{delete rows[p.wafer_id];});app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.current.length===24);
 var initialMetadata=metadataCalls,initialBatches=requests.length,initialPhaseMisses=FullAnalysis.state.cacheStats.phaseMisses;app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(metadataCalls===initialMetadata&&requests.length===initialBatches&&FullAnalysis.state.cacheStats.metadataHits>0,'repeated query checks revision but reuses both metadata and wafer summaries');
 ok(FullAnalysis.state.cacheStats.queryHits>0&&app.querySelector('.fa-status').hidden&&app.querySelector('.fa-query-progress').value===100,'same query reuses cached cohort and finishes progress without a cache summary line');

 ok(requests.every(r=>r.wafers.length<=64&&r.model_id==='fixture'),'bounded model-checked wafer batches');
 ok(!Array.from(app.querySelectorAll('.fa-sensors input')).some(c=>c.value==='V_950'),'valve channels excluded from sensor choices');
 // Full physical catalog is independent of the bounded summary cache.
 var catalogFetch=window.fetch;
 window.fetch=async function(url,opts){var response=await catalogFetch(url,opts);if(url==='/api/full-analysis/revision'){var originalJson=response.json;response.json=async function(){var info=await originalJson();info.sensors.all_sensors=['Physical_Only','V_950'];return info;};}return response;};
 fixtureRevision++;app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(!!app.querySelector('.fa-sensors input[value="Physical_Only"]')&&!app.querySelector('.fa-sensors input[value="V_950"]'),'full physical catalog includes non-model sensors without including IO');
 app.querySelector('.fa-sensor-favorite[data-sensor="Physical_Only"]').click();
 var schemaBefore=FullAnalysis.state.catalog.all_sensors,cachedBefore=FullAnalysis.state.source._stepTimingRows;FullAnalysis.state.catalog.all_sensors=[];FullAnalysis.state.source._stepTimingRows={};
 app.querySelector('.fa-sensor-favorite[data-sensor="P_950"]').click();
 ok(!!app.querySelector('.fa-sensor-favorite[data-sensor="Physical_Only"][aria-pressed="true"]'),'saved favorite remains visible when period cache and temporary catalog omit its measurements');
 FullAnalysis.utils.restoreFavorites('fixture');app.querySelector('.fa-sensor-favorite[data-sensor="P_950"]').click();
 ok(FullAnalysis.utils.isFavorite('Physical_Only'),'physical favorite survives persistent-storage restoration');
 app.querySelector('.fa-sensor-favorite[data-sensor="Physical_Only"]').click();FullAnalysis.state.catalog.all_sensors=schemaBefore;FullAnalysis.state.source._stepTimingRows=cachedBefore;window.fetch=catalogFetch;
 var cylinderInputs=FullAnalysis.state.catalog.input_sensors,cylinderCatalog=FullAnalysis.state.catalog.all_sensors,cylinderCache=FullAnalysis.state.source._stepTimingRows;
 FullAnalysis.state.catalog.input_sensors=cylinderInputs.filter(n=>!/cylinder/i.test(n));FullAnalysis.state.catalog.all_sensors=[];FullAnalysis.state.source._stepTimingRows={};
 app.querySelector('.fa-sensor-favorite[data-sensor="P_950"]').click();
 ok(['.fa-difference-left','.fa-difference-right'].every(selector=>['d_001_PV','d_004_PV'].every(name=>Array.from(app.querySelector(selector).options).some(option=>option.value===name))),'both difference selectors include raw cylinder channels even when the model input list and cache omit them');
 FullAnalysis.state.catalog.input_sensors=cylinderInputs;FullAnalysis.state.catalog.all_sensors=cylinderCatalog;FullAnalysis.state.source._stepTimingRows=cylinderCache;app.querySelector('.fa-sensor-favorite[data-sensor="P_950"]').click();
 function alignedFavorites(){var stars=Array.from(app.querySelectorAll('.fa-sensor-favorite')).filter(b=>b.getClientRects().length);return stars.length>1&&stars.every(b=>Math.abs(b.getBoundingClientRect().right-stars[0].getBoundingClientRect().right)<1);}
 ok(alignedFavorites(),'favorite stars share a fixed right column for short and long sensor names');
 var favoriteSidebarWidth=sidebar.style.width,longSensorLabel=app.querySelector('.fa-sensor-name'),originalSensorLabel=longSensorLabel.textContent;longSensorLabel.textContent='LongSensorNameThatMustWrapAcrossMultipleLines'.repeat(3);sidebar.style.width='190px';await pause();ok(alignedFavorites()&&longSensorLabel.getBoundingClientRect().height>26,'favorite star column stays aligned when sensor names wrap in a narrow panel');longSensorLabel.textContent=originalSensorLabel;sidebar.style.width=favoriteSidebarWidth;await pause();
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
 ok(favoriteNames()==='d_001_PV,d_004_PV,P_950,T_950,__duration__'&&favoriteFirst(),'star changes immediately regroup favorites at the top');
 ok(alignedFavorites(),'favorite regrouping preserves the same star column');
 app.querySelectorAll('.fa-sensors button')[1].click();app.querySelector('.fa-sensors input[value="T_950"]').click();app.querySelector('.fa-sensors input[value="__duration__"]').click();
 await waitFor(()=>app.querySelectorAll('.fa-row').length===2&&!app.hasAttribute('aria-busy'));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(app.querySelectorAll('.fa-row').length===2,'sensor and duration produce separate rows');
 ok(Array.from(app.querySelectorAll('.fa-row')).every(row=>row.querySelector('.fa-row-head').firstElementChild.classList.contains('fa-row-sensor')&&parseFloat(getComputedStyle(row.querySelector('.fa-row-sensor')).fontSize)>parseFloat(getComputedStyle(row.querySelector('.fa-row-context')).fontSize)),'sensor names lead each graph header with larger text');
 ok(sensorRow().querySelector('.fa-row-type-toggle').textContent==='박스플롯'&&!app.textContent.includes('이 그래프만'),'individual scatter chart uses the short box-plot button label');
 ok(app.querySelectorAll('.fa-row')[0].querySelectorAll('.fa-stage').length===4,'four actual valve phases');
 var trendInput=[1,2,3,4,5],trendOriginal=trendInput.slice();
 ok(JSON.stringify(FullAnalysis.utils.movingTrend(trendInput))==='[2,2.5,3,3.5,4]'&&JSON.stringify(trendInput)===JSON.stringify(trendOriginal),'5-wafer centered moving average preserves actual measurements and truncates edge windows');
 ok(JSON.stringify(FullAnalysis.utils.movingTrend([1,3,null,10,14]))==='[2,2,null,12,12]','trend calculations stop at missing values rather than averaging across a gap');
 ok(JSON.stringify(FullAnalysis.utils.movingTrend([1,3,100,102],['A','A','B','B']))==='[2,2,101,101]','different recipes keep separate moving-average baselines');
 var guides=sensorRow().querySelectorAll('.fa-scatter-trend');
 ok(guides.length>0&&Array.from(guides).every(line=>!line.hasAttribute('stroke-dasharray')&&Number(line.getAttribute('stroke-opacity'))<=.4&&line.getAttribute('pointer-events')==='none'&&line.closest('.fa-chamber-segment').dataset.chamber===line.dataset.chamber),'scatter guides are faint chamber-colored solid paths behind interactive points');

 ok(!app.querySelector('.fa-point[data-step]'),'points aggregate phases rather than individual steps');
 ok(!app.querySelector('.fa-ng-ring,.fa-outlier')&&!app.textContent.includes('정상 범위 밖')&&!app.textContent.includes('종합 점수 1 이상'),'anomaly marks and legends removed');
 ok(!app.querySelector('.fa-point[data-anomaly],.fa-ng-ring,.fa-outlier')&&!app.textContent.includes('평균 이탈'),'average-deviation calculation, markers and legend removed');
 ok(chamberColor('DSV1')==='#0891b2'&&chamberColor('dsv1')!== '#dc2626','DSV1 uses teal instead of the anomaly red');
 ok(Array.from(sensorRow().querySelectorAll('.fa-point')).every(p=>p.getAttribute('fill')===chamberColor(p.dataset.chamber)),'every process uses the application chamber palette');
 ok(new Set(Array.from(sensorRow().querySelectorAll('.fa-point[data-chamber="dsv1"]')).map(p=>p.getAttribute('fill'))).size===1,'one chamber keeps one color across all processes');
 ok(Array.from(app.querySelectorAll('.fa-chamber-legend')).every(el=>el.style.color===getComputedStyle(sensorRow().querySelector('.fa-point[data-chamber="'+el.dataset.chamber+'"]')).fill),'chamber legend matches actual plotted colors');
 ok(!sensorRow().querySelector('[data-fa-wafer] title').textContent.includes('기준 평균'),'point tooltips do not show deviation metadata');
 ok(sensorRow().querySelectorAll('.fa-stage[data-phase="process"] .fa-point').length===22,'one process point per wafer even with two process steps');
 ok(Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)===13.75,'process mean uses unequal sample counts across steps');
 ok(sensorRow().querySelector('.fa-stage[data-phase="process"] .fa-step-range').textContent.includes('스텝 3–4'),'process step range displayed without individual step cells');
 ok(!sensorRow().querySelector('[data-fa-wafer] title').textContent.includes('종합 점수'),'tooltip contains phase measurements without composite score');
 var durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();await waitFor(()=>durationRow.querySelector('.fa-point[data-phase="process"]'));ok(Number(durationRow.querySelector('.fa-point[data-phase="process"]').dataset.value)===20,'process duration sums steps three and four');
 ok(app.querySelector('.fa-status').hidden&&!app.querySelector('.fa-plot-help,.fa-selection-notice'),'normal completion has no extra status, imported-range notice or plot explanation');

 // Each graph has an independent statistic, using cached summaries.
 var perStatCalls=requests.length,perStatMetadata=metadataCalls,perStatRevision=revisionCalls,perStatRaw=JSON.stringify(FullAnalysis.state.display.cache);
 async function graphStat(metric){var select=sensorRow().querySelector('.fa-row-stat-select');select.value=metric;select.dispatchEvent(new Event('change',{bubbles:true}));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));}
 await graphStat('max');
 ok(sensorRow().dataset.stat==='max'&&Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)===16,'per-graph maximum uses phase maxima');
 ok(app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.stat==='mean'&&FullAnalysis.state.stat==='mean'&&!app.querySelector('.fa-stat[aria-pressed="true"]'),'changing one graph leaves other statistics unchanged and global buttons reflect mixed modes');
 sensorRow().querySelector('.fa-row-type-toggle').click();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));
 ok(sensorRow().dataset.stat==='max'&&sensorRow().querySelector('.fa-row-stat-select').value==='max','individual box plot retains its graph statistic');
 sensorRow().querySelector('.fa-row-type-toggle').click();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 await graphStat('min');ok(Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)===11,'per-graph minimum uses phase minima');
 await graphStat('combined');ok(sensorRow().querySelector('.fa-range-mean')&&sensorRow().querySelectorAll('.fa-range-extreme').length>0,'individual combined mode shows mean and both extrema');
 sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-zoom-stat-select'));
 var zoomStat=document.querySelector('.fa-zoom-stat-select');ok(zoomStat.value==='combined','zoom starts with its graph statistic');zoomStat.value='max';zoomStat.dispatchEvent(new Event('change',{bubbles:true}));await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));
 ok(sensorRow().dataset.stat==='max'&&sensorRow().querySelector('.fa-row-stat-select').value==='max'&&document.querySelector('.fa-zoom-stat-select').value==='max'&&app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.stat==='mean','zoom statistic changes synchronize with only its base graph');
 FullAnalysis.state.zoom.close();app.querySelector('.fa-stat[data-stat="mean"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 ok(!FullAnalysis.state.rowStats.size&&Array.from(app.querySelectorAll('.fa-row')).every(row=>row.dataset.stat==='mean'),'global mean selection resets graph overrides and applies to all graphs');
 ok(Number(sensorRow().querySelector('.fa-point[data-phase="process"]').dataset.value)===13.75&&requests.length===perStatCalls&&metadataCalls===perStatMetadata&&revisionCalls===perStatRevision&&JSON.stringify(FullAnalysis.state.display.cache)===perStatRaw,'statistic switching reuses measurements and leaves raw data unchanged');
 durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();await waitFor(()=>durationRow.querySelector('.fa-svg'));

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
 await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.reference.length===0&&!app.hasAttribute('aria-busy'));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(JSON.parse(sessionStorage.getItem('semes-full-analysis-ref-v1')).groups[0].equipment==='EQ_B','single REF saved to session storage');
 ok(app.querySelector('.fa-ref-label').textContent.includes('EQ_B'),'REF provenance visible');
 ok(!FullAnalysis.state.display.reference.length,'unselected reference equipment is excluded before calculation');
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
 var hoverMarker=shown.querySelector('.fa-point'),hoverDatum=FullAnalysis.state.display.current.find(p=>p.wafer_id===JSON.parse(shown.dataset.faWafer)[1]),normalTip=hoverWafer(hoverMarker,true),expectedStamp=local(Date.parse(hoverDatum.ts));
 ok(normalTip.querySelector('.fa-tooltip-date').textContent===expectedStamp.slice(0,10)&&normalTip.querySelector('.fa-tooltip-time').textContent===expectedStamp.slice(11,19)&&normalTip.querySelector('.fa-tooltip-value strong').textContent===Number(hoverMarker.dataset.value).toLocaleString(undefined,{maximumSignificantDigits:8}),'normal graph tooltip shows the exact wafer date time and displayed statistic');
 var tipRect=normalTip.getBoundingClientRect();ok(tipRect.left>=7&&tipRect.right<=window.innerWidth-7&&tipRect.top>=7&&tipRect.bottom<=window.innerHeight-7,'tooltip stays inside viewport near its bottom right edge');
 hoverMarker.closest('.fa-chart-scroll').dispatchEvent(new Event('scroll'));ok(normalTip.hidden,'scroll dismisses an anchored tooltip');
 shown.dispatchEvent(new FocusEvent('focusin',{bubbles:true}));ok(!normalTip.hidden&&shown.getAttribute('aria-describedby')===normalTip.id,'keyboard focus exposes the same readable wafer tooltip');shown.dispatchEvent(new FocusEvent('focusout',{bubbles:true}));ok(normalTip.hidden,'keyboard blur hides tooltip');

 var search=app.querySelector('.fa-sensor-search');search.value='T_950';search.dispatchEvent(new Event('input'));ok(app.querySelector('.fa-sensors input[value="P_950"]').parentNode.hidden,'sensor search filters choices');search.value='';search.dispatchEvent(new Event('input'));
 var memoMisses=FullAnalysis.state.cacheStats.phaseMisses,memoHits=FullAnalysis.state.cacheStats.phaseHits,retainedSection=sensorRow(),retainedSVG=sensorRow().querySelector('.fa-svg');redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(FullAnalysis.state.cacheStats.phaseMisses===memoMisses&&FullAnalysis.state.cacheStats.phaseHits===memoHits&&sensorRow()===retainedSection&&sensorRow().querySelector('.fa-svg')===retainedSVG,'an unchanged chart retains its SVG without recalculating phase values');
 // Cached sensor additions/removals preserve unrelated chart DOM and handlers.
 var preservedRow=sensorRow(),preservedSvg=preservedRow.querySelector('.fa-svg'),savedSensors=FullAnalysis.state.sensors.slice();
 FullAnalysis.state.sensors.push('S_950');redrawCharts();
 ok(sensorRow()===preservedRow&&sensorRow().querySelector('.fa-svg')===preservedSvg,'adding another cached sensor preserves existing SVG');
 FullAnalysis.state.sensors=savedSensors;redrawCharts();
 ok(sensorRow()===preservedRow&&sensorRow().querySelector('.fa-svg')===preservedSvg&&!app.querySelector('.fa-row[data-sensor="S_950"]'),'removing another sensor releases only its row');
 var otherRow=app.querySelector('.fa-row[data-sensor="__duration__"]'),otherSvg=otherRow&&otherRow.querySelector('.fa-svg');
 await graphStat('min');
 ok(sensorRow()===preservedRow&&sensorRow().querySelector('.fa-svg')!==preservedSvg&&(!otherRow||otherRow.querySelector('.fa-svg')===otherSvg),'a statistic change redraws only the affected chart in its stable row');
 var reqBefore=requests.length,scopeFetch=window.fetch,scopeRequests=0,scopeCache=FullAnalysis.state.display.cache;
 window.fetch=async function(){scopeRequests++;throw Error('DSV removal must not access the server');};
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv2"]').click();
 ok(FullAnalysis.state.display.current.length===12&&!app.hasAttribute('aria-busy'),'DSV deselection removes its cohort immediately');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));await new Promise(r=>setTimeout(r,300));
 ok(scopeRequests===0&&requests.length===reqBefore&&FullAnalysis.state.display.cache===scopeCache,'DSV deselection makes zero requests and retains measured cache even with server offline');
 ok(!sensorRow().querySelector('.fa-chamber-segment[data-chamber="dsv2"]'),'deselected DSV graph disappears immediately');window.fetch=scopeFetch;
 ok(!app.querySelector('.fa-equipment')&&!app.textContent.includes('기준 설비')&&!app.textContent.includes('비교 설비'),'equipment selection has no primary or comparison roles');
 app.querySelector('.fa-equipments input[value="EQ_B"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===36);ok(app.querySelectorAll('.fa-row').length===2,'adding equipment extends existing sensor rows horizontally');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var phaseGroups=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block'));ok(phaseGroups.map(g=>g.dataset.equipment).join()==='EQ_A,EQ_B','equipment blocks share the same phase row');
 var segments=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-reference="false"]'));
 ok(segments.map(g=>g.dataset.equipment+':'+g.dataset.chamber).join()==='EQ_A:dsv1,EQ_B:dsv1,EQ_B:dsv2','equipment chambers are laid out side by side in selection order');
 ok(segments.every((g,i)=>(!i||Number(g.querySelector('rect').getAttribute('x'))>Number(segments[i-1].querySelector('rect').getAttribute('x')))&&g.querySelector('.fa-plot-bounds').getAttribute('fill')==='none'&&g.querySelector('.fa-plot-bounds').getAttribute('stroke')==='none'),'all selected equipment columns progress to the right without painted analysis frames');
 ok(segments.every(g=>Array.from(g.querySelectorAll('[data-fa-wafer] title')).every(t=>t.textContent.includes(g.dataset.equipment+' · '+g.dataset.chamber.toUpperCase()))),'equipment chamber columns contain only their own measured wafers');
 var matchingRefs=Array.from(sensorRow().querySelectorAll('.fa-chamber-segment[data-reference="true"]'));ok(matchingRefs.length===4&&matchingRefs.every(g=>g.dataset.equipment==='EQ_B'&&g.dataset.chamber==='dsv1'),'matching REF appears only in its own equipment and chamber across all phases');
 ok(matchingRefs.every(g=>Array.from(g.querySelectorAll('[data-fa-wafer] title')).every(t=>t.textContent.includes('EQ_B · DSV1'))),'REF wafer provenance matches every plotted REF column');
 ok(matchingRefs.every(g=>{var border=g.querySelector('.fa-plot-bounds');return border.getAttribute('fill')==='var(--panel-2,#eaf0ff)'&&border.getAttribute('stroke')===chamberColor(g.dataset.chamber)&&border.getAttribute('stroke-dasharray')==='4 3';}),'reference regions retain the analyzer background and chamber-colored dashed frame');
 function referencesByChamber(plot){return Array.from(plot.querySelectorAll('.fa-stage')).every(phase=>{var sets=Array.from(phase.querySelectorAll('.fa-chamber-segment'));function same(a,b){return a&&b&&a.dataset.equipment===b.dataset.equipment&&a.dataset.chamber===b.dataset.chamber;}return sets.every((set,i)=>set.dataset.reference==='true'?same(set,sets[i+1])&&sets[i+1].dataset.reference==='false':!sets.some(other=>same(set,other)&&other.dataset.reference==='true')||same(set,sets[i-1])&&sets[i-1].dataset.reference==='true')&&sets.every((set,i)=>!i||Number(set.querySelector('rect').getAttribute('x'))>Number(sets[i-1].querySelector('rect').getAttribute('x')));});}
 ok(referencesByChamber(sensorRow()),'REF from a later equipment is placed immediately before its own analysis chamber in every phase');
 var leftRefDisplay=FullAnalysis.state.display,leftRefCalls=requests.length,leftRefStat=FullAnalysis.state.stat;
 var firstPerChamber=new Map();leftRefDisplay.current.forEach(p=>{var k=JSON.stringify([p.tool,p.chamber]);if(!firstPerChamber.has(k))firstPerChamber.set(k,p);});
 FullAnalysis.state.display=Object.assign({},leftRefDisplay,{useRef:true,reference:Array.from(firstPerChamber.values())});redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(referencesByChamber(sensorRow())&&sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-reference="true"]').length===3,'each equipment and chamber keeps its reference directly beside its analysis');
 var refPrepared=FullAnalysis.utils.prepare(FullAnalysis.utils.rowsFor(FullAnalysis.state.display,['T_950'])[0],FullAnalysis.state.display,'mean',FullAnalysis.utils.phaseCatalog());
 ok(refPrepared.sets.map(set=>set.ref?'R':'A').join('')==='RARARA'&&refPrepared.sets.filter(set=>set.ref).every(set=>set.points.every(p=>(p.tool||p.equipment)===set.segment.equipment&&p.chamber===set.segment.label)),'reference ordering preserves the original equipment and chamber association');
 plotType('box');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));ok(referencesByChamber(sensorRow()),'box plots pair each chamber reference and analysis');
 app.querySelector('.fa-stat[data-stat="combined"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));ok(referencesByChamber(sensorRow()),'combined statistics preserve chamber reference pairs');
 plotType('scatter');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-range-wafer'));sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-svg'));ok(referencesByChamber(document.querySelector('.fa-zoom')),'zoom uses the same chamber reference pairs');FullAnalysis.state.zoom.close();
 FullAnalysis.state.display=leftRefDisplay;app.querySelector('.fa-stat[data-stat="'+leftRefStat+'"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(requests.length===leftRefCalls,'reference placement changes reuse measured data without additional queries');

 ok(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"]').length===1,'all equipment in a phase share one Y domain');
 var scopeRacePoint=FullAnalysis.state.display.current[0],scopeRaceKey=JSON.stringify([scopeRacePoint.ts.slice(0,10),scopeRacePoint.wafer_id]);delete FullAnalysis.state.source._stepTimingRows[scopeRaceKey];
 var scopeRaceFetch=window.fetch,releaseScopeRace,scopeRaceStarted=false,scopeRaceGate=new Promise(r=>{releaseScopeRace=r;});
 window.fetch=async function(url,opts){if(url==='/api/scatter/step-times'){scopeRaceStarted=true;await scopeRaceGate;}return scopeRaceFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>scopeRaceStarted);

 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===24);
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(Array.from(sensorRow().querySelectorAll('.fa-equipment-block[data-equipment="EQ_B"] .fa-chamber-segment[data-reference="false"]')).every(g=>g.dataset.chamber==='dsv2'),'equipment chamber selection filters only its own columns');
 releaseScopeRace();await pause();window.fetch=scopeRaceFetch;
 ok(!FullAnalysis.state.display.current.some(p=>p.tool==='EQ_B'&&p.chamber==='dsv1')&&!app.hasAttribute('aria-busy'),'in-flight response cannot resurrect a deselected DSV');

 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===36);
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 ok(FullAnalysis.state.equipmentChambers.EQ_B.join()==='dsv1,dsv2','reselecting a chamber sorts selection rather than appending click order');
 ok(Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block[data-equipment="EQ_B"] .fa-chamber-segment[data-reference="false"]')).map(g=>g.dataset.chamber).join()==='dsv1,dsv2','rendered chambers remain sorted after reverse selection');
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===24);
 var bulkScopeCalls=revisionCalls;app.querySelectorAll('.fa-equipment-chambers[data-equipment="EQ_B"] button')[1].click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===12);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(!sensorRow().querySelector('.fa-equipment-block[data-equipment="EQ_B"]'),'clearing equipment chambers removes its horizontal block');ok(revisionCalls===bulkScopeCalls,'clearing all DSV selections skips the revision query too');
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_B"] input[value="dsv1"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===24);ok(app.querySelectorAll('.fa-row').length===2,'reselecting equipment chamber restores columns without adding rows');
 app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));ok(FullAnalysis.state.equipmentChambers.EQ_B.join()==='dsv1','refresh preserves per-equipment chamber selection');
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
 app.querySelector('.fa-use-ref').click();await waitFor(()=>FullAnalysis.state.display&&!FullAnalysis.state.display.useRef);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(!app.querySelector('.fa-point[data-reference="true"]'),'REF comparison toggle hides reference');app.querySelector('.fa-use-ref').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.useRef);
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
 app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(Array.from(app.querySelector('.fa-recipe').options).map(o=>o.value).join()===',A,B','recipe list comes from loaded metadata');
 var scopeBefore=JSON.stringify([FullAnalysis.state.equipmentChambers,FullAnalysis.state.equipments,FullAnalysis.state.sensors]);
 app.querySelector('.fa-recipe').value='B';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.current.length===12);
 ok(FullAnalysis.state.display.current.every(p=>p.recipe==='B'),'selected recipe filters primary and comparison equipment');
 ok(JSON.stringify([FullAnalysis.state.equipmentChambers,FullAnalysis.state.equipments,FullAnalysis.state.sensors])===scopeBefore,'recipe change preserves sensors equipment and chambers');
 sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(sensorRow().querySelector('.fa-row-head').textContent.includes('레시피 B'),'displayed graph labels selected recipe');
 var beforeRecipeSwitch=requests.length;app.querySelector('.fa-recipe').value='A';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.recipe==='A');ok(requests.length===beforeRecipeSwitch&&FullAnalysis.state.display.current.length===24,'recipe switch reuses measured cache');
 var bRef=recipePoints.filter(p=>p.tool==='EQ_A'&&p.chamber==='dsv1');FullAnalysis.saveRef({from:bRef[0].ts,to:bRef[5].ts,points:bRef},'fixture');await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.ref&&FullAnalysis.state.display.ref.recipes[0]==='B');
 ok(FullAnalysis.state.display.reference.length===0&&FullAnalysis.getRef().recipes[0]==='B','recipe filter intersects saved REF scope without rewriting it');
 app.querySelector('.fa-recipe').value='B';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.reference.length===6);
 ok(FullAnalysis.state.display.reference.every(p=>p.recipe==='B'),'REF and current cohorts use selected recipe');
 app.querySelector('.fa-ref-edit').click();var recipeEditor=app.querySelector('.fa-ref-editor');recipeEditor.querySelector('.fa-r-from').value=local(Date.parse(bRef[0].ts)-1000);recipeEditor.querySelector('.fa-r-to').value=local(Date.parse(bRef[5].ts)+1000);recipeEditor.querySelector('.fa-r-save').click();await waitFor(()=>recipeEditor.hidden&&!app.hasAttribute('aria-busy'));ok(FullAnalysis.getRef().recipes.join()==='B','manual REF captures active recipe');
 var withRecipes=waferHistory.slice();waferHistory=waferHistory.filter(p=>p.recipe!=='B');app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.recipe==='B'&&FullAnalysis.state.display.current.length===0&&app.querySelector('.fa-recipe option:checked').textContent.includes('자료 없음'),'vanished recipe never silently widens query to all');
 waferHistory=withRecipes;app.querySelector('.fa-recipe').value='';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.recipe==='');ok(FullAnalysis.state.display.current.length===36,'all recipes restores all matching equipment chamber data');
 FullAnalysis.clearRef();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.reference.length===0);
 var thirdChamber=waferHistory.filter(p=>p.recipe==='A'&&p.chamber==='dsv1').map(function(p){var third=Object.assign({},p,{wafer_id:p.wafer_id+'_third',chamber:'dsv3'});rows[third.wafer_id]=Object.assign({},rows[p.wafer_id],{wid:third.wafer_id});return third;});waferHistory.push(...thirdChamber);app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ['EQ_A','EQ_B'].forEach(e=>app.querySelectorAll('.fa-equipment-chambers[data-equipment="'+e+'"] button')[0].click());await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.groups.every(g=>g.chambers.length===6));sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var six=Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-chamber-segment[data-reference="false"]'));ok(six.map(g=>g.dataset.equipment+':'+g.dataset.chamber).join()==='EQ_A:dsv1,EQ_A:dsv2,EQ_A:dsv3,EQ_A:dsv4,EQ_A:dsv5,EQ_A:dsv6,EQ_B:dsv1,EQ_B:dsv2,EQ_B:dsv3,EQ_B:dsv4,EQ_B:dsv5,EQ_B:dsv6','all six selected chambers per equipment appear in one horizontal comparison, including empty chambers');
 app.querySelectorAll('.fa-equipments button')[1].click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.current.length===0&&app.querySelectorAll('.fa-row').length===0);app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));ok(FullAnalysis.state.equipments.length===0&&!app.querySelector('.fa-row'),'clear all equipment remains empty after refresh');
 app.querySelector('.fa-equipments input[value="EQ_B"]').click();app.querySelector('.fa-equipments input[value="EQ_A"]').click();await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.groups.length===2&&FullAnalysis.state.display.groups[0].equipment==='EQ_B');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));ok(Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-equipment-block')).map(g=>g.dataset.equipment).join()==='EQ_B,EQ_A','equipment click order controls horizontal order');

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
 await waitFor(()=>FullAnalysis.state.display&&FullAnalysis.state.display.reference.length===6);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point[data-reference="true"]'));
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
 ok(FullAnalysis.state.chartLayout==='overview'&&app.querySelector('.fa-chart-overview').getAttribute('aria-pressed')==='true','a fresh app load also defaults to overview');app.querySelector('.fa-chart-overview').click();
 ok(FullAnalysis.state.customPhases.length===1&&FullAnalysis.state.customPhases[0].from===4&&FullAnalysis.state.customPhases[0].to===5,'saved ranges survive module reload and reinitialization');
 ok(!!app.querySelector('.fa-phases input[value="'+customId+'"]'),'restored range is available to select after reopening');

 var nativeStorageSet=Storage.prototype.setItem;Storage.prototype.setItem=function(k,v){if(k===FullAnalysis.state.customStorageKey)throw Error('storage blocked');return nativeStorageSet.call(this,k,v);};
 app.querySelector('.fa-custom-new').click();fillCustom('저장 실패',1,2);ok(FullAnalysis.state.customPhases.length===1&&app.querySelector('.fa-custom-status').textContent.includes('저장하지 못'),'blocked persistence does not report success or add an unsaved phase');Storage.prototype.setItem=nativeStorageSet;
 app.querySelector('.fa-custom-delete').click();ok(!FullAnalysis.state.customPhases.length&&!app.querySelector('.fa-phases input[value="'+customId+'"]')&&JSON.parse(localStorage.getItem(FullAnalysis.state.customStorageKey)).length===0,'deleting phase removes stored definition and its selection');

 // Every graph and an open zoom follow the same option selection.
 app.querySelectorAll('.fa-sensors button')[1].click();app.querySelector('.fa-sensors input[value="T_950"]').click();app.querySelector('.fa-sensors input[value="__duration__"]').click();
 await waitFor(()=>!app.hasAttribute('aria-busy')&&app.querySelectorAll('.fa-row').length===2);sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));
 var optionsCalls=requests.length;sensorRow().querySelector('.fa-row-head button').click();
 var zoomTrendOption=app.querySelector('.fa-show-trend');zoomTrendOption.checked=false;zoomTrendOption.dispatchEvent(new Event('change'));
 ok(!app.querySelector('.fa-scatter-trend')&&!document.querySelector('.fa-zoom .fa-scatter-trend'),'trend option change also clears guides from an open zoom');
 zoomTrendOption.checked=true;zoomTrendOption.dispatchEvent(new Event('change'));await waitFor(()=>document.querySelector('.fa-zoom .fa-scatter-trend'));
 ok(requests.length===optionsCalls,'zoom trend toggle does not fetch measurements');

 app.querySelector('.fa-stat[data-stat="max"]').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point[data-phase="supply"]'));
 ok(Number(document.querySelector('.fa-zoom .fa-point[data-phase="supply"]').dataset.value)===Number(sensorRow().querySelector('.fa-point[data-phase="supply"]').dataset.value),'open zoom and base graph share current statistic');
 ok(document.querySelector('.fa-zoom [data-fa-wafer] title').textContent.includes('최대'),'zoom tooltip reflects changed statistic');
 ok(document.querySelector('.fa-zoom-heading').firstElementChild.textContent==='T_950','zoom heading also leads with the sensor name');
 var zoomMarker=document.querySelector('.fa-zoom .fa-point'),zoomTip=hoverWafer(zoomMarker);ok(!zoomTip.hidden&&zoomTip.querySelector('.fa-tooltip-value').textContent.includes('최대값')&&zoomTip.querySelector('.fa-tooltip-value strong').textContent===Number(zoomMarker.dataset.value).toLocaleString(undefined,{maximumSignificantDigits:8}),'zoom uses the rich tooltip with its current statistic');
 document.querySelector('.fa-zoom-scroll').dispatchEvent(new Event('mouseleave'));

 // Combined view is a single scatter with wafer min/max stems and mean dots.
 var combinedCalls=requests.length;app.querySelector('.fa-stat[data-stat="combined"]').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-range-wafer'));
 ok(sensorRow().querySelectorAll('.fa-svg').length===1&&!sensorRow().querySelector('.fa-stat-panel')&&Number(sensorRow().querySelector('.fa-svg').getAttribute('height'))===400,'combined statistics use one compact scatter rather than three rows');
 var combinedGroup=sensorRow().querySelector('.fa-range-wafer'),combinedKey=combinedGroup.dataset.faWafer,combinedRaw=FullAnalysis.state.display.cache[combinedKey],meanMarker=combinedGroup.querySelector('.fa-range-mean'),combinedPhase=FullAnalysis.utils.phaseCatalog().find(p=>p[0]===meanMarker.dataset.phase);
 function combinedGroupForKey(){return Array.from(sensorRow().querySelectorAll('.fa-stage[data-phase="supply"] .fa-range-wafer')).find(g=>g.dataset.faWafer===combinedKey);}
 var combinedMarkers=[meanMarker,...combinedGroup.querySelectorAll('.fa-range-extreme')],stem=combinedGroup.querySelector('.fa-range-stem');
 ok(meanMarker.tagName==='circle'&&Number(meanMarker.getAttribute('r'))===3.5&&combinedMarkers.length===3,'mean circle and two filled extreme shapes share one wafer glyph');
 combinedMarkers.forEach(m=>ok(Number(m.dataset.value)===FullAnalysis.utils.phaseValue(combinedRaw,'T_950',combinedPhase,m.dataset.stat),'combined '+m.dataset.stat+' uses measured phase aggregation'));
 ok(combinedMarkers.every(m=>m.tagName==='circle'?m.getAttribute('cx')===meanMarker.getAttribute('cx'):m.tagName==='polygon'&&Math.abs(m.points.getItem(0).x-Number(meanMarker.getAttribute('cx')))<.001),'circle and triangles align on the same wafer X position');
 ok(combinedMarkers.every(m=>m.getAttribute('stroke')==='none'&&m.getAttribute('fill')===meanMarker.getAttribute('fill')&&m.getAttribute('fill-opacity')===(meanMarker.dataset.reference==='true'?'0.45':'0.7')),'all combined markers are filled in chamber color without borders');var maxShape=combinedGroup.querySelector('[data-stat="max"]'),minShape=combinedGroup.querySelector('[data-stat="min"]');ok(maxShape.tagName==='polygon'&&minShape.tagName==='polygon'&&maxShape.points.getItem(0).y<maxShape.points.getItem(1).y&&minShape.points.getItem(0).y>minShape.points.getItem(1).y,'maximum points up and minimum points down');
 ok(stem.getAttribute('stroke-opacity')==='0'&&stem.getAttribute('pointer-events')==='none','combined stems stay hidden until hover or focus instead of forming a translucent band');
 ok(stem.getAttribute('x1')===meanMarker.getAttribute('cx')&&stem.getAttribute('x2')===meanMarker.getAttribute('cx')&&Number(stem.getAttribute('y1'))<Number(meanMarker.getAttribute('cy'))&&Number(stem.getAttribute('y2'))>Number(meanMarker.getAttribute('cy')),'minimum and maximum stay on a centered stem at true Y positions');
 var legend=sensorRow().querySelector('.fa-range-legend');ok(legend&&['평균','최대','최소'].every(t=>legend.textContent.includes(t))&&legend.querySelectorAll('circle').length===1&&legend.querySelectorAll('polygon').length===2&&Array.from(legend.querySelectorAll('[data-stat]')).every(m=>m.getAttribute('stroke')==='none'),'legend labels the filled mean circle and filled triangles');
 var combinedTip=hoverWafer(combinedGroup.querySelector('[data-stat="max"]'));ok(combinedTip.querySelectorAll('.fa-tooltip-value strong').length===3&&Array.from(combinedTip.querySelectorAll('.fa-tooltip-value span'),e=>e.textContent).join()==='최대,평균,최소','hovering an extreme dot shows maximum, mean and minimum in that order');
 ok(combinedTip.querySelector('[data-stat="max"]').style.fontWeight==='700','hover emphasizes the selected maximum');
 ok(document.querySelector('.fa-zoom .fa-range-stem')&&document.querySelectorAll('.fa-zoom .fa-svg').length===1,'zoom preserves the single combined scatter');
 ok(sensorRow().querySelector('.fa-range-extreme[data-reference="true"][data-stat="max"]')&&sensorRow().querySelector('.fa-range-mean[data-reference="true"]'),'reference wafers share the same combined glyph');
 var durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();await waitFor(()=>{durationRow=app.querySelector('.fa-row[data-sensor="__duration__"]');durationRow.scrollIntoView();return durationRow.querySelector('.fa-point');});ok(!durationRow.querySelector('.fa-range-wafer')&&Number(durationRow.querySelector('.fa-point[data-phase="supply"]').dataset.value)===5,'duration retains one actual time total');
 sensorRow().scrollIntoView();
 var equalMean=combinedRaw.sensor_metrics.mean.T_950[1],oldMin=combinedRaw.sensor_metrics.min.T_950[1],oldMax=combinedRaw.peaks.T_950[1];combinedRaw.sensor_metrics.min.T_950=Object.assign({},combinedRaw.sensor_metrics.min.T_950,{1:equalMean});combinedRaw.peaks.T_950=Object.assign({},combinedRaw.peaks.T_950,{1:equalMean});FullAnalysis.state.phaseCache.clear();app.querySelector('.fa-stat[data-stat="combined"]').click();await waitFor(()=>sensorRow().querySelector('.fa-range-wafer'));
 ok(new Set(Array.from(sensorRow().querySelectorAll('.fa-scatter-trend'),line=>line.dataset.stat)).size===3&&Array.from(sensorRow().querySelectorAll('.fa-scatter-trend')).every(line=>!line.hasAttribute('stroke-dasharray')),'combined scatter draws solid mean, maximum and minimum guides');
 var equalGroup=combinedGroupForKey(),equalStem=equalGroup.querySelector('.fa-range-stem'),equalDot=equalGroup.querySelector('.fa-range-mean');
 ok(equalStem.getAttribute('y1')===equalStem.getAttribute('y2')&&equalStem.getAttribute('y1')===equalDot.getAttribute('cy')&&!equalGroup.outerHTML.includes('NaN'),'identical values retain a visible mean dot at the exact unshifted value');
 var equalTip=hoverWafer(equalDot);ok(equalTip.querySelectorAll('.fa-tooltip-value strong').length===3&&new Set(Array.from(equalTip.querySelectorAll('.fa-tooltip-value strong'),e=>e.textContent)).size===1,'identical statistics remain explicit in the tooltip');
 var openedBefore=opened.length;equalDot.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened.length===openedBefore+1&&opened[opened.length-1].id===JSON.parse(combinedKey)[1],'combined glyph opens its exact wafer detail once');
 combinedRaw.sensor_metrics.min.T_950=Object.assign({},combinedRaw.sensor_metrics.min.T_950,{1:oldMin});combinedRaw.peaks.T_950=Object.assign({},combinedRaw.peaks.T_950,{1:oldMax});FullAnalysis.state.phaseCache.clear();
 axisApply(sensorRow(),'-10','300');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-range-wafer'));
 ok(Array.from(sensorRow().querySelectorAll('.fa-stage')).every(stage=>stage.dataset.yMin==='-10'&&stage.dataset.yMax==='300'),'one manual Y range applies to mean and both extrema');
 sensorRow().querySelector('.fa-y-reset').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-range-wafer'));
 plotType('box');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));
 ok(sensorRow().querySelectorAll('.fa-svg').length===1&&new Set(Array.from(sensorRow().querySelectorAll('.fa-boxplot'),b=>b.dataset.stat)).size===3,'combined boxplot groups all three distributions on one graph');
 ok(['평균','최대','최소'].every(t=>Array.from(sensorRow().querySelectorAll('.fa-combined-box-label')).some(label=>label.textContent.includes(t))),'combined boxplots have plain statistic names');
 ok(requests.length===combinedCalls,'combined view, axes, zoom and boxplot reuse already loaded data');
 ok(!app.querySelector('.fa-boxplot')||!app.querySelector('.fa-scatter-trend'),'boxplots do not draw scatter trend guides');

 plotType('scatter');app.querySelector('.fa-stat[data-stat="max"]').click();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 ok(!sensorRow().querySelector('.fa-range-wafer')&&sensorRow().querySelectorAll('.fa-svg').length===1,'individual statistic mode still shows the original scatter');

 var syncedPhase=app.querySelector('.fa-phases input[value="wait"]');syncedPhase.click();
 ok(!app.querySelector('.fa-stage[data-phase="wait"]')&&!document.querySelector('.fa-zoom .fa-stage[data-phase="wait"]')&&!app.querySelector('.fa-legend').textContent.includes('대기'),'phase option updates all graphs, zoom and legend together');
 syncedPhase.click();app.querySelector('.fa-stat[data-stat="mean"]').click();
 ok(requests.length===optionsCalls,'statistic and phase synchronization do not refetch measurements');
 var zoomScroll=document.querySelector('.fa-zoom-scroll');zoomScroll.scrollLeft=zoomScroll.scrollWidth*.4;zoomScroll.dispatchEvent(new Event('scroll'));await pause();
 var zoomFraction=zoomScroll.scrollLeft/(zoomScroll.scrollWidth-zoomScroll.clientWidth);ok(Array.from(app.querySelectorAll('.fa-chart-scroll')).every(el=>Math.abs(el.scrollLeft/Math.max(1,el.scrollWidth-el.clientWidth)-zoomFraction)<.01),'zoom scrolling synchronizes every base graph '+JSON.stringify({zoom:zoomFraction,ratio:FullAnalysis.state.scrollRatio,rows:Array.from(app.querySelectorAll('.fa-chart-scroll')).map(el=>({left:el.scrollLeft,range:el.scrollWidth-el.clientWidth,drawn:el._faRow.drawn,visible:el._faRow.visible}))}));
 var previousCount=FullAnalysis.state.display.current.length,newFrom=local(fixtureNow-25*60000);app.querySelector('.fa-from').value=newFrom;newFrom=app.querySelector('.fa-from').value;app.querySelector('.fa-from').dispatchEvent(new Event('change'));
 var appliedFrom=FullAnalysis.state.display.from,periodCalls=metadataCalls,periodRequests=requests.length;await new Promise(r=>setTimeout(r,300));
 ok(FullAnalysis.state.display.from===appliedFrom&&metadataCalls===periodCalls&&requests.length===periodRequests&&!app.hasAttribute('aria-busy'),'editing dates does not query or replace displayed results');
 app.querySelector('.fa-sensors input[value="P_950"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(FullAnalysis.state.display.from===appliedFrom&&app.querySelector('.fa-from').value===newFrom,'sensor changes reuse applied period and preserve pending dates');
 app.querySelector('.fa-sensors input[value="P_950"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 app.querySelector('.fa-query').click();
 await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display.from===newFrom);
 ok(FullAnalysis.state.display.current.length<previousCount&&FullAnalysis.state.display.current.every(p=>Date.parse(p.ts)>=Date.parse(newFrom)),'query button applies edited dates to all cohorts');
 ok(!document.querySelector('.fa-zoom .fa-svg'),'changing periods releases the previous zoom graph');
 var quickFrom=FullAnalysis.state.display.from,quickTo=FullAnalysis.state.display.to,quickCalls=metadataCalls,quickRequests=requests.length;
 app.querySelector('.fa-quick[data-range="7d"]').click();await new Promise(r=>setTimeout(r,300));
 ok(FullAnalysis.state.display.from===quickFrom&&FullAnalysis.state.display.to===quickTo&&metadataCalls===quickCalls&&requests.length===quickRequests,'quick date buttons also wait for the query button');
 await FullAnalysis.init();ok(Date.parse(FullAnalysis.state.display.from)===Date.parse(quickFrom)&&Date.parse(FullAnalysis.state.display.to)===Date.parse(quickTo),'reopening the tab keeps the applied period while dates are pending');
 app.querySelector('.fa-from').value=quickFrom;app.querySelector('.fa-to').value=quickTo;

 var beforeRemovalFetch=window.fetch,removalCalls=0,remainingDuration=app.querySelector('.fa-row[data-sensor="__duration__"]');
 window.fetch=async function(){removalCalls++;throw Error('removal must not query');};
 app.querySelector('.fa-sensors input[value="T_950"]').click();
 ok(!sensorRow()&&!document.querySelector('.fa-zoom')&&!app.hasAttribute('aria-busy'),'sensor and its zoom disappear synchronously without waiting for a query');
 ok(app.querySelector('.fa-row[data-sensor="__duration__"]')===remainingDuration,'sensor deletion does not rebuild the remaining graph');
 await new Promise(r=>setTimeout(r,250));
 ok(removalCalls===0,'sensor removal makes no requests even after debounce and resize');window.fetch=beforeRemovalFetch;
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
 ok(fittedPlot.scrollWidth-fittedPlot.clientWidth<=2||Math.abs(fittedPlot.scrollLeft-(fittedPlot.scrollWidth-fittedPlot.clientWidth)*initialRatio)<=1.5,'collapse preserves horizontal scroll position when content still overflows, otherwise all columns fit '+JSON.stringify({left:fittedPlot.scrollLeft,range:fittedPlot.scrollWidth-fittedPlot.clientWidth,before:initialRatio,after:FullAnalysis.state.scrollRatio}));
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
 ok(fitsScreen(),'overview recomputes layout when the available width narrows');ok(graphActions.scrollWidth<=graphActions.clientWidth+1&&viewButtons.every(b=>b.getBoundingClientRect().right<=graphActions.getBoundingClientRect().right+1&&b.getBoundingClientRect().left>=graphActions.getBoundingClientRect().left-1),'larger view buttons wrap within the narrow graph area');app.style.width=priorWidth;await pause();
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
 var densePoints=Array.from({length:4000},(_,i)=>Object.assign({},seed,{wafer_id:'size-'+i,ts:new Date(Date.parse(seed.ts)+i*1000).toISOString()}));
 densePoints.forEach(p=>{denseCache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]=seedSummary;});
 var sampledIds=new Set(FullAnalysis.utils.thin(densePoints,320).points.map(p=>p.wafer_id)),unsampled=densePoints.find(p=>!sampledIds.has(p.wafer_id)),extreme=JSON.parse(JSON.stringify(seedSummary));Object.keys(extreme.sensor_metrics.mean.T_950).forEach(step=>{extreme.sensor_metrics.mean.T_950[step]+=1000;});denseCache[JSON.stringify([unsampled.ts.slice(0,10),unsampled.wafer_id])]=extreme;
 var unsampledLow=densePoints.find(p=>!sampledIds.has(p.wafer_id)&&p!==unsampled),lowExtreme=JSON.parse(JSON.stringify(seedSummary));Object.keys(lowExtreme.sensor_metrics.mean.T_950).forEach(step=>{lowExtreme.sensor_metrics.mean.T_950[step]-=1000;});denseCache[JSON.stringify([unsampledLow.ts.slice(0,10),unsampledLow.wafer_id])]=lowExtreme;
 FullAnalysis.state.display=Object.assign({},savedDisplay,{current:densePoints,reference:[],useRef:false,groups:[{equipment:seed.tool||seed.equipment,chambers:[seed.chamber]}],cache:denseCache,selectionRanges:[],rangeByWafer:{}});
 var envelopeStarted=performance.now();redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelectorAll('.fa-stage[data-phase="process"] .fa-point').length===320);
 var envelopePlot=sensorRow().querySelector('.fa-stage[data-phase="process"]'),envelopeBoxes=Array.from(envelopePlot.querySelectorAll('.fa-range-envelope'));
 var envelopeBenchmark={wafers:4000,points:envelopePlot.querySelectorAll('.fa-point').length,boxes:envelopeBoxes.length,elapsedMs:Math.round(performance.now()-envelopeStarted)};
 ok(!FullAnalysis.utils.thin(densePoints.slice(0,320),320).thinned&&FullAnalysis.utils.thin(densePoints.slice(0,321),320).points.length===320,'up to 320 wafers show all points and sampling starts at 321');
 ok(FullAnalysis.utils.scatterSampleLimit===320&&envelopeBenchmark.points===320,'scatter point limit increases to 320');
 ok(envelopeBoxes.length===0&&!sensorRow().querySelector('.fa-row-note').textContent.includes('반투명 박스'),'scatter removes translucent range boxes and their explanation while keeping extrema sampling');
 var extremeMarkers=Array.from(envelopePlot.querySelectorAll('[data-fa-wafer]')),extremeIds=extremeMarkers.map(b=>JSON.parse(b.dataset.faWafer)[1]);
 ok(extremeIds.includes(unsampled.wafer_id)&&extremeIds.includes(unsampledLow.wafer_id)&&extremeIds.length===320,'both omitted positive and negative extremes replace uniform samples within the 320-wafer cap');
 ok(extremeIds.includes(densePoints[0].wafer_id)&&extremeIds.includes(densePoints[3999].wafer_id),'first and last wafers retain their chronological positions');
 ok(sensorRow().querySelector('.fa-row-note').textContent.includes('극값 보존'),'sampling note describes extreme preservation');
 var extremeTarget=extremeMarkers.find(b=>JSON.parse(b.dataset.faWafer)[1]===unsampled.wafer_id);extremeTarget.dispatchEvent(new MouseEvent('click',{bubbles:true}));
 ok(opened[opened.length-1].id===unsampled.wafer_id,'preserved extreme opens the exact wafer detail');
 var smallEnvelope=FullAnalysis.utils.rangeEnvelope([{v:0},{v:null},{v:-7},{v:NaN}],p=>p.v,2);
 ok(smallEnvelope.length===2&&smallEnvelope[0].min===0&&smallEnvelope[1].min===-7&&smallEnvelope.every(b=>b.valid===1),'envelopes preserve zero and negative values and exclude null/NaN rather than replacing them with zero');
 var combinedEnvelope=FullAnalysis.utils.rangeEnvelope([{v:[-20,5,30]},{v:[null,8,60]}],p=>p.v,1);
 ok(combinedEnvelope[0].min===-20&&combinedEnvelope[0].max===60&&combinedEnvelope[0].count===2,'combined envelopes cover all mean, maximum and minimum values');
 var sampler=FullAnalysis.utils.sampleEnvelope,budgeter=FullAnalysis.utils.sampleBudgets;
 var extremaFixture=densePoints.map((p,i)=>Object.assign({},p,{v:i%19}));extremaFixture[123].v=9999;extremaFixture[3789].v=-9999;
 var reads=0,extremaBuckets=FullAnalysis.utils.rangeEnvelope(extremaFixture,p=>{reads++;return p.v;},320),sampleStarted=performance.now();
 var preserved=sampler(extremaFixture,extremaBuckets,320,extremaFixture);
 envelopeBenchmark.sampleReuseMs=+(performance.now()-sampleStarted).toFixed(3);
 ok(reads===4000&&preserved.length===320&&preserved.includes(extremaFixture[123])&&preserved.includes(extremaFixture[3789]),'reuse existing envelope, bound dense anchors and preserve both global extrema');
 ok(new Set(preserved).size===320&&preserved.every((p,i)=>!i||Date.parse(p.ts)>Date.parse(preserved[i-1].ts)),'sample has unique wafers sorted at actual timestamps');
 ok(sampler(extremaFixture.slice(0,320),[],320,[]).length===320&&sampler(extremaFixture.slice(0,1),[],320,[])[0]===extremaFixture[0],'320 or fewer wafers are never reduced');
 ok(sampler(extremaFixture.slice(0,321),FullAnalysis.utils.rangeEnvelope(extremaFixture.slice(0,321),p=>p.v,320),320,[]).length===320,'321 wafers obey strict 320 cap');
 var allocated=budgeter([2000,1500,500],320);
 ok(allocated.reduce((a,b)=>a+b,0)===320&&allocated.every(n=>n>=2),'multiple selection regions share one chamber-stage budget');
 ok(budgeter([1,2,3],320).join()==='1,2,3'&&budgeter([0,4000],320).join()==='0,320','sparse and empty regions keep exact budgets');
 var combinedFixture=extremaFixture.map((p,i)=>Object.assign({},p,{v:[0,i===123?777:1,i===3789?-888:-1]}));
 var combinedBuckets=FullAnalysis.utils.rangeEnvelope(combinedFixture,p=>p.v,320),combinedSample=sampler(combinedFixture,combinedBuckets,320,[]);
 ok(combinedSample.length===320&&combinedSample.includes(combinedFixture[123])&&combinedSample.includes(combinedFixture[3789]),'combined mode retains max and min excursions even when means are identical');
 var nullSample=sampler(extremaFixture,[],320,[]);ok(nullSample.length===320&&nullSample.includes(extremaFixture[0])&&nullSample.includes(extremaFixture[3999]),'missing finite metrics fall back to bounded time coverage');


 var denseDisplay=FullAnalysis.state.display,firstTime=Date.parse(densePoints[0].ts);
 FullAnalysis.state.display=Object.assign({},denseDisplay,{selectionRanges:[[firstTime,firstTime+2300*1000],[firstTime+1700*1000,firstTime+3999*1000]],independentRanges:true,useRef:true,reference:densePoints});
 var requestsBeforeSampling=requests.length;redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelectorAll('.fa-stage[data-phase="process"] .fa-point[data-reference="false"]').length===320);
 var multiPlot=sensorRow().querySelector('.fa-stage[data-phase="process"]'),multiIds=Array.from(multiPlot.querySelectorAll('[data-fa-wafer]')).map(el=>JSON.parse(el.dataset.faWafer)[1]);
 ok(multiPlot.querySelectorAll('.fa-point[data-reference="false"]').length===320&&multiPlot.querySelectorAll('.fa-point[data-reference="true"]').length===320,'overlapping selected periods together obey 320 analysis wafers and reference independently obeys 320');
 ok(multiPlot.querySelectorAll('.fa-point[data-selection-range="1"]').length>0&&multiPlot.querySelectorAll('.fa-point[data-selection-range="2"]').length>0&&multiIds.includes(unsampled.wafer_id)&&multiIds.includes(unsampledLow.wafer_id),'both selected regions retain points and extreme wafers');
 ok(requests.length===requestsBeforeSampling,'extreme selection and reference rendering do not fetch or infer again');
 FullAnalysis.state.display=denseDisplay;redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelectorAll('.fa-stage[data-phase="process"] .fa-point').length===320);
 function markerGeometry(){var svg=sensorRow().querySelector('.fa-svg');return [svg.getAttribute('width'),svg.getAttribute('height'),sensorRow().querySelector('.fa-point').getAttribute('r')];}
 var denseGeometry=markerGeometry();ok(Number(denseGeometry[2])===3.5,'dense cohort uses a readable fixed marker radius');
 var requestsBeforeBox=requests.length,cohortBeforeBox=FullAnalysis.state.display.current.map(p=>p.wafer_id).join();
 plotType('box');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));
 ok(app.querySelector('.fa-chart-type[data-chart-type="box"]').getAttribute('aria-pressed')==='true'&&!sensorRow().querySelector('.fa-point'),'box plot button switches the rendering mode');
 ok(Array.from(sensorRow().querySelectorAll('.fa-boxplot')).every(el=>Number(el.dataset.count)===4000),'box plots use all 4000 observations instead of the 320 scatter sample');
 ok(Number(sensorRow().querySelector('.fa-boxplot').dataset.max)>1000&&sensorRow().querySelector('.fa-box-outside'),'box statistics include the extreme wafer omitted by scatter sampling');
 var outsideTip=hoverWafer(sensorRow().querySelector('.fa-box-outside'));ok(!outsideTip.hidden&&outsideTip.querySelector('.fa-tooltip-value strong').textContent===Number(sensorRow().querySelector('.fa-box-outside').dataset.value).toLocaleString(undefined,{maximumSignificantDigits:8}),'individual boxplot outliers use the same readable wafer tooltip');sensorRow().querySelector('.fa-chart-scroll').dispatchEvent(new Event('mouseleave'));
 ok(sensorRow().querySelector('.fa-box-body').getAttribute('fill')===chamberColor(seed.chamber),'box colors match chamber colors');
 sensorRow().querySelector('.fa-box-outside').parentElement.dispatchEvent(new MouseEvent('click',{bubbles:true}));ok(opened[opened.length-1].id===unsampled.wafer_id,'whisker-external point opens its exact wafer detail');
 axisApply(sensorRow(),'-20','2000');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-boxplot'));ok(sameDomain(sensorRow(),-20,2000),'manual Y range works in box mode');
 plotType('scatter');sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));ok(sameDomain(sensorRow(),-20,2000),'switching chart type preserves manual Y settings');sensorRow().querySelector('.fa-y-reset').click();
 ok(requests.length===requestsBeforeBox&&FullAnalysis.state.display.current.map(p=>p.wafer_id).join()===cohortBeforeBox,'chart type switches reuse cached measurements and preserve exact cohort');

 FullAnalysis.state.display.current=densePoints.slice(0,1);redrawCharts();sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-point'));
 ok(JSON.stringify(markerGeometry())===JSON.stringify(denseGeometry),'one wafer retains the same chart dimensions and marker radius as 4000 wafers');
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
 ok(!app.querySelector('.fa-selection-notice')&&FullAnalysis.state.selection.waferKeys.length===4,'imported selection keeps exact membership without a notice line');
 async function drawImported(){sensorRow().scrollIntoView();await waitFor(()=>sensorRow().querySelector('.fa-svg'));}
 await drawImported();
 ok(!app.querySelector('.fa-range-section')&&app.querySelectorAll('.fa-row').length===2,'multiple selections stay in the same sensor graph instead of separate stacked sections');
 var phaseCount=sensorRow().querySelectorAll('.fa-stage').length;
 function firstAnalysis(){return sensorRow().querySelector('.fa-stage .fa-chamber-segment[data-reference="false"]');}
 function rangeKeys(n){return Array.from(sensorRow().querySelectorAll('.fa-point[data-reference="false"][data-selection-range="'+n+'"]')).map(p=>p.parentElement.dataset.faWafer).filter((v,i,a)=>a.indexOf(v)===i).sort().join();}
 var firstKeys=importAnalysis.slice(0,2).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])).sort().join(),secondKeys=importAnalysis.slice(2).map(p=>JSON.stringify([p.ts.slice(0,10),p.wafer_id])).sort().join();
 ok(rangeKeys(1)===firstKeys&&rangeKeys(2)===secondKeys,'each same-graph region contains its exact selected wafers and excludes gap wafers');
 ok(sensorRow().querySelectorAll('.fa-selection-region').length===phaseCount*2&&sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'every process has two regions separated by a dashed line');
 var regionRects=firstAnalysis().querySelectorAll('.fa-selection-region'),regionBoundary=firstAnalysis().querySelector('.fa-selection-range-break');
 ok(regionBoundary.getAttribute('stroke-dasharray')==='4 4'&&Math.abs(Number(regionBoundary.getAttribute('x1'))-Number(regionRects[1].getAttribute('x')))<.001,'dashed line marks the exact region edge');
 ok(Number(regionRects[0].getAttribute('width'))===Number(regionRects[1].getAttribute('width'))&&Array.from(regionRects).every(r=>r.getAttribute('fill')==='none'&&r.getAttribute('stroke')==='none'),'range regions have aligned widths without translucent background boxes');
 function equalReferenceWidth(host){return Array.from((host||sensorRow()).querySelectorAll('.fa-stage')).every(stage=>{var selected=stage.querySelector('.fa-selection-region'),ref=stage.querySelector('.fa-chamber-segment[data-reference="true"]>rect');return selected&&ref&&Math.abs(Number(selected.getAttribute('width'))-Number(ref.getAttribute('width')))<.001;});}
 ok(equalReferenceWidth(),'automatic width renders each analysis interval and REF at equal widths');ok(referencesByChamber(sensorRow()),'main analysis pairs reference with each chamber analysis interval');

 ok(Array.from(firstAnalysis().querySelectorAll('.fa-point[data-selection-range="1"]')).every(p=>Number(p.getAttribute('cx'))<Number(regionBoundary.getAttribute('x1')))&&Array.from(firstAnalysis().querySelectorAll('.fa-point[data-selection-range="2"]')).every(p=>Number(p.getAttribute('cx'))>Number(regionBoundary.getAttribute('x1'))),'points stay on their own side of the range boundary');
 var regionLabel=firstAnalysis().querySelector('.fa-selection-range-label[data-selection-range="2"]');ok(regionLabel.textContent.includes('구간 2')&&regionLabel.textContent.includes('2매')&&regionLabel.querySelector('title').textContent.includes(local(importSegments[1][0]).replace('T',' ')),'region labels show number, count and period tooltip');
 ok(!sensorRow().querySelector('.fa-chamber-segment[data-reference="true"] .fa-selection-region,.fa-chamber-segment[data-reference="true"] .fa-selection-range-break')&&sensorRow().querySelectorAll('.fa-point[data-reference="true"]').length===phaseCount*6,'common reference is displayed once beside the combined analysis graph');
 var periodSVG=sensorRow().querySelector('.fa-svg');ok(periodSVG.querySelectorAll('.fa-period-summary[data-selection-range]').length===2&&periodSVG.querySelectorAll('.fa-period-summary[data-reference="true"]').length===1,'Overview imports list both selected periods and the common reference in the graph footer');
 ok(Array.from(periodSVG.querySelectorAll('.fa-period-summary text')).every(text=>Number(text.getAttribute('y'))<Number(periodSVG.getAttribute('height'))),'all period labels fit inside the exported SVG height');

 ok(Array.from(sensorRow().querySelectorAll('.fa-point')).every(el=>el.getAttribute('fill')===chamberColor(el.dataset.chamber)),'same-graph regions retain chamber colors');
 axisApply(sensorRow(),'-10','300');await drawImported();ok(sameDomain(sensorRow(),-10,300)&&sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'manual Y axes preserve combined range boundaries');
 app.querySelector('.fa-chart-overview').click();await drawImported();ok(fitsScreen()&&sensorRow().querySelectorAll('.fa-selection-region').length===phaseCount*2,'overview fits all same-graph regions without horizontal scroll');ok(equalReferenceWidth(),'overview REF width equals each single selected interval');
 sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-selection-region'));ok(document.querySelectorAll('.fa-zoom .fa-selection-range-break').length===phaseCount,'zoom retains same-graph boundaries');ok(document.querySelectorAll('.fa-zoom .fa-period-summary[data-selection-range]').length===2&&document.querySelectorAll('.fa-zoom .fa-period-summary[data-reference="true"]').length===1,'zoom and image source retain every selected period and reference label');ok(equalReferenceWidth(document.querySelector('.fa-zoom')),'zoom overview keeps REF equal to a single selected interval');
 app.querySelector('.fa-stat[data-stat="min"]').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));
 ok(new Set(Array.from(document.querySelectorAll('.fa-zoom .fa-point[data-reference="false"]')).map(el=>el.dataset.selectionRange)).size===2,'zoom and statistic updates retain every selected region');
 document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));app.querySelector('.fa-chart-overview').click();sensorRow().querySelector('.fa-y-reset').click();
 app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();ok(FullAnalysis.state.display.current.length===4&&rangeKeys(1)===firstKeys&&rangeKeys(2)===secondKeys,'refresh preserves exact multi-range membership in one graph');
 var rangeBoxCalls=requests.length;plotType('box');await drawImported();
 ok(!app.querySelector('.fa-range-section')&&sensorRow().querySelectorAll('.fa-boxplot[data-reference="false"]').length===phaseCount*2,'box mode draws separate range distributions inside the same graph');
 ok(Array.from(sensorRow().querySelectorAll('.fa-boxplot[data-reference="false"]')).every(el=>Number(el.dataset.count)===2&&['1','2'].includes(el.dataset.selectionRange)),'each range box uses only its own exact observations');
 ok(equalReferenceWidth(),'box plots also keep REF and selected intervals at equal widths');
 ok(sensorRow().querySelectorAll('.fa-boxplot[data-reference="true"]').length===phaseCount&&Array.from(sensorRow().querySelectorAll('.fa-boxplot[data-reference="true"]')).every(el=>Number(el.dataset.count)===6),'reference box is not repeated for every selected range');
 ok(sensorRow().querySelectorAll('.fa-selection-range-break').length===phaseCount,'box plots keep the same dashed region boundaries');
 var beforeIndividual=JSON.stringify([FullAnalysis.state.display.current.map(p=>p.wafer_id),FullAnalysis.state.display.reference.map(p=>p.wafer_id)]);sensorRow().querySelector('.fa-row-type-toggle').click();await drawImported();
 ok(sensorRow().dataset.chartType==='scatter'&&sensorRow().querySelector('.fa-point')&&app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.chartType==='box','individual type switch affects only its sensor graph and retains all ranges');
 ok(!app.querySelector('.fa-chart-type-status').hidden&&JSON.stringify([FullAnalysis.state.display.current.map(p=>p.wafer_id),FullAnalysis.state.display.reference.map(p=>p.wafer_id)])===beforeIndividual,'mixed chart types preserve exact analysis and reference cohorts');
 app.querySelector('.fa-stat[data-stat="max"]').click();app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();ok(sensorRow().dataset.chartType==='scatter'&&app.querySelector('.fa-row[data-sensor="__duration__"]').dataset.chartType==='box','refresh and statistic changes preserve individual sensor display settings');
 plotType('box');await drawImported();ok(!FullAnalysis.state.chartTypes.size&&Array.from(app.querySelectorAll('.fa-row')).every(el=>el.dataset.chartType==='box'),'all-box option still resets individual settings');
 app.querySelector('.fa-chart-overview').click();await drawImported();ok(fitsScreen(),'multiple range boxes also support overview layout');ok(equalReferenceWidth(),'box overview REF equals each selected interval');sensorRow().querySelector('.fa-row-head button').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-boxplot'));
 document.querySelector('.fa-zoom-type-toggle').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));ok(new Set(Array.from(document.querySelectorAll('.fa-zoom .fa-point[data-reference="false"]')).map(el=>el.dataset.selectionRange)).size===2,'zoom type switch retains all regions on the same graph');
 document.querySelector('.fa-zoom-type-toggle').click();await waitFor(()=>document.querySelector('.fa-zoom .fa-boxplot'));ok(document.querySelectorAll('.fa-zoom .fa-boxplot[data-reference="false"]').length===phaseCount*2,'zoom can restore separate range boxes in one graph');
 plotType('scatter');await waitFor(()=>document.querySelector('.fa-zoom .fa-point'));document.querySelector('.fa-zoom').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));app.querySelector('.fa-chart-overview').click();ok(requests.length===rangeBoxCalls,'range rendering and chart type changes reuse measured cache');
 var keptSelection=FullAnalysis.state.selection,keptRanges=JSON.stringify(keptSelection.ranges),keptKeys=JSON.stringify(keptSelection.waferKeys);
 function staysInImportedRanges(){return FullAnalysis.state.display.current.every(p=>keptSelection.ranges.some(r=>Date.parse(p.ts)>=r[0]&&Date.parse(p.ts)<=r[1]));}
 app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv2"]').click();await waitFor(()=>!app.hasAttribute('aria-busy'));await drawImported();
 ok(FullAnalysis.state.selection===keptSelection&&!app.querySelector('.fa-selection-notice')&&JSON.stringify(FullAnalysis.state.display.selectionRanges)===keptRanges,'adding a chamber keeps imported multi-range state and boundaries');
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
 ok(!FullAnalysis.state.selection&&!app.querySelector('.fa-selection-notice')&&FullAnalysis.state.display.current.some(p=>p.wafer_id===importSource[4].wafer_id),'explicit query with a changed period releases imported selection');
 ok(!app.querySelector('.fa-selection-range-break,.fa-selection-range-label'),'manual period query removes imported range boundaries');
 FullAnalysis.setSelection({analysis:{points:importAnalysis},reference:{points:importReference}},'previous-model');await FullAnalysis.init();ok(app.querySelector('.fa-status').textContent.includes('모델이 변경'),'imported model mismatch is explicit rather than silently showing another cohort');
 FullAnalysis.clearSelection(false);FullAnalysis.clearRef();app.querySelector('.fa-from').value=local(fixtureNow-3600000);app.querySelector('.fa-to').value=local(fixtureNow);app.querySelector('.fa-recipe').value='';app.querySelector('.fa-recipe').dispatchEvent(new Event('change'));app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 var beforeInvalid=metadataCalls;app.querySelector('.fa-from').value=local(fixtureNow+86400000);app.querySelector('.fa-query').click();await pause();ok(metadataCalls===beforeInvalid&&app.querySelector('.fa-status').textContent.includes('올바르게'),'invalid period rejected before API work');
 app.querySelector('.fa-from').value=local(fixtureNow-3600000);app.querySelector('.fa-to').value=local(fixtureNow);
 var reinspected=FullAnalysis.state.display.current.find(p=>p.chamber==='dsv1'&&rows[p.wafer_id].valve_phases.status==='ok'),reinspectionCount=waferHistory.length,reinspectionMeta=metadataCalls,reinspectionBatches=requests.length;
 rows[reinspected.wafer_id]=JSON.parse(JSON.stringify(rows[reinspected.wafer_id]));rows[reinspected.wafer_id].sensor_metrics.mean.T_950[1]=987;fixtureRevision++;
 app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));
 ok(metadataCalls===reinspectionMeta+1&&requests.length>reinspectionBatches&&waferHistory.length===reinspectionCount,'same-count reinspection invalidates metadata and measurement cache');
 ok(FullAnalysis.state.display.cache[JSON.stringify([reinspected.ts.slice(0,10),reinspected.wafer_id])].sensor_metrics.mean.T_950[1]===987,'refreshed measurements replace old cached values after reinspection');
 var refreshedMeta=metadataCalls,refreshedBatches=requests.length;app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy'));ok(metadataCalls===refreshedMeta&&requests.length===refreshedBatches,'next unchanged query immediately reuses refreshed cache');
 var detailPreview=document.createElement('section');document.body.appendChild(detailPreview);await FullAnalysis.renderOverviewPreview(detailPreview,previewTransfer,previewSource);
 var expectedDetail=Array.from(detailPreview.querySelectorAll('.phase-preview-card')).map(c=>({sensor:c.dataset.sensor,phase:c.dataset.phase,equipment:c.dataset.equipment,chamber:c.dataset.chamber,values:Array.from(c.querySelectorAll('.fa-point')).map(p=>[p.dataset.reference,p.dataset.value]).sort().join('|')}));
 var detailViews=[],savedSwitch=window.switchView;window.switchView=function(view){detailViews.push(view);};FullAnalysis.state.chartType='box';FullAnalysis.state.stat='max';detailPreview.querySelector('.phase-preview-detail').click();
 ok(detailViews.join()==='full-analysis'&&FullAnalysis.state.selection.waferKeys.length===previewPoints.length&&FullAnalysis.getRef().waferKeys.length===previewReference.length,'detail button transfers exact analysis and reference wafers then opens the full tab');window.switchView=savedSwitch;
 await FullAnalysis.init();
 var importedRows=Array.from(app.querySelectorAll('.fa-row'));for(var row of importedRows){row.scrollIntoView();await waitFor(()=>row.querySelector('.fa-svg'));}
 ok(importedRows.length===expectedDetail.length&&importedRows.every((r,i)=>r.dataset.sensor===expectedDetail[i].sensor&&r.dataset.phase===expectedDetail[i].phase&&r.dataset.equipment===expectedDetail[i].equipment&&r.dataset.chamber===expectedDetail[i].chamber),'detail preserves the exact ranked sensor phase equipment and chamber tuples without cross products');
 ok(importedRows.every((r,i)=>Array.from(r.querySelectorAll('.fa-point')).map(p=>[p.dataset.reference,p.dataset.value]).sort().join('|')===expectedDetail[i].values),'detail uses exactly the same measured points as the preview');
 ok(FullAnalysis.state.stat==='mean'&&FullAnalysis.state.chartType==='scatter'&&FullAnalysis.state.chartLayout==='overview','detail replaces previous statistics and plot settings with the preview scatter settings');
 plotType('box');ok(app.querySelectorAll('.fa-row').length===expectedDetail.length&&FullAnalysis.state.detailTargets.length===expectedDetail.length,'plot type changes preserve the selected ranked tuples');
 app.querySelector('.fa-stat[data-stat="std"]').click();ok(FullAnalysis.state.detailTargets.length===expectedDetail.length,'statistics changes keep the transferred targets');
 app.querySelector('.fa-phases input').click();ok(!FullAnalysis.state.detailTargets,'explicit phase selection releases the ranked tuple filter');
 FullAnalysis.cancelOverviewPreview(detailPreview);detailPreview.remove();
 // Raw paired differences join the same phase, reference and sensor chart pipeline.
 // Use the unchanged process steps; the earlier reinspection intentionally changed supply step 1.
 app.querySelectorAll('.fa-phases input').forEach(c=>{if(c.checked!==(c.value==='process'))c.click();});
 var diffPair=['T_950','P_950'],diffId=FullAnalysis.utils.differenceKey(diffPair),diffForm=app.querySelector('.fa-difference-form');
 function submitDifference(a,b){app.querySelector('.fa-difference-left').value=a;app.querySelector('.fa-difference-right').value=b;diffForm.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));}
 function differenceRow(){return Array.from(app.querySelectorAll('.fa-row')).find(r=>r.dataset.sensor===diffId);}
 ok(sidebar.contains(diffForm)&&app.querySelector('.fa-difference-left').options.length>2,'difference comparison selectors appear in the phase analysis sidebar');
 submitDifference('T_950','T_950');ok(!FullAnalysis.state.differencePairs.length&&app.querySelector('.fa-difference-status').textContent.includes('서로 다른'),'same-sensor comparisons are rejected');
 if(FullAnalysis.state.zoom)FullAnalysis.state.zoom.close();app.querySelector('.fa-stat[data-stat="mean"]').click();submitDifference(...diffPair);await waitFor(()=>differenceRow());differenceRow().scrollIntoView();await waitFor(()=>differenceRow().querySelector('.fa-point'));
 ok(differenceRequests.length>0&&differenceRow().querySelector('.fa-row-sensor').textContent==='T_950 − P_950','chosen pair loads raw paired measurements and shows a readable difference heading');
 ok(Array.from(differenceRow().querySelectorAll('.fa-point')).every(p=>Number(p.dataset.value)===-1),'difference phase means use paired sample statistics');
 ok(differenceRequests.every(r=>r.wafers.length<=64&&r.pairs.some(p=>p.join()==='T_950,P_950')),'difference lookup batches actual analysis and reference wafers with the exact pair');
 var diffCalls=differenceRequests.length;submitDifference(...diffPair);ok(FullAnalysis.state.differencePairs.length===1&&app.querySelector('.fa-difference-status').textContent.includes('이미'),'duplicate pair rejected without extra rows');
 app.querySelector('.fa-stat[data-stat="std"]').click();differenceRow().scrollIntoView();await waitFor(()=>differenceRow().querySelector('.fa-point'));ok(Array.from(differenceRow().querySelectorAll('.fa-point')).every(p=>Number(p.dataset.value)===.5),'difference standard deviation comes from raw differences, never subtraction of individual standard deviations');
 var savedSensors=FullAnalysis.state.sensors.slice();FullAnalysis.state.sensors=[];app.querySelector('.fa-stat[data-stat="mean"]').click();differenceRow().scrollIntoView();await waitFor(()=>differenceRow().querySelector('.fa-point'));ok(app.querySelectorAll('.fa-row').length===1,'difference scatter can be used without selecting ordinary sensor graphs');
 var physicalBefore=JSON.stringify(FullAnalysis.state.display.cache[JSON.stringify([previewPoints[0].ts.slice(0,10),previewPoints[0].wafer_id])].sensor_metrics.mean.T_950);
 app.querySelector('.fa-difference-remove').click();await waitFor(()=>!differenceRow()&&!FullAnalysis.state.pendingQuery);submitDifference(...diffPair);await waitFor(()=>differenceRow());differenceRow().scrollIntoView();await waitFor(()=>differenceRow().querySelector('.fa-point'));ok(differenceRequests.length===diffCalls,'removing and readding a pair reuses cached paired statistics');
 ok(JSON.stringify(FullAnalysis.state.display.cache[JSON.stringify([previewPoints[0].ts.slice(0,10),previewPoints[0].wafer_id])].sensor_metrics.mean.T_950)===physicalBefore&&!FullAnalysis.state.availableSensors.includes(diffId),'adding differences preserves original metrics and keeps virtual pairs out of physical sensor choices');
 var smallBase={valve_phases:{version:2,status:'ok',steps:{process:[1,2]}},sensor_metrics:{mean:{},min:{},std:{},count:{}},peaks:{}},pairedStats={series:[{left:'A',right:'B',step_stats:{1:{mean:3,min:-2,max:4,std:1,count:1},2:{mean:9,min:8,max:10,std:2,count:3}}}]};
 var measuredDiff=FullAnalysis.utils.differenceMetricRow(smallBase,pairedStats,['A','B']),reverseDiff=FullAnalysis.utils.differenceMetricRow(smallBase,pairedStats,['B','A']),dk=FullAnalysis.utils.differenceKey;
 ok(FullAnalysis.utils.phaseValue(measuredDiff,dk(['A','B']),['process'],'mean')===7.5&&Math.abs(FullAnalysis.utils.phaseValue(measuredDiff,dk(['A','B']),['process'],'std')-Math.sqrt(10))<1e-12,'phase differences pool means and variances with actual valid sample counts');
 ok(FullAnalysis.utils.phaseValue(reverseDiff,dk(['B','A']),['process'],'mean')===-7.5&&FullAnalysis.utils.phaseValue(reverseDiff,dk(['B','A']),['process'],'max')===2&&FullAnalysis.utils.phaseValue(reverseDiff,dk(['B','A']),['process'],'min')===-10,'reverse comparison flips sign and swaps extrema without changing variance');
 var missingDiff=FullAnalysis.utils.differenceMetricRow(smallBase,{series:[]},['A','B']);ok(FullAnalysis.utils.phaseValue(missingDiff,dk(['A','B']),['process'],'mean')===null,'missing pair data never turns into zero differences');
 var differenceRemoveFetch=window.fetch,differenceRemoveCalls=0;window.fetch=async function(){differenceRemoveCalls++;throw Error('difference removal must not query');};
 app.querySelector('.fa-difference-remove').click();
 ok(!differenceRow()&&!FullAnalysis.state.differencePairs.length&&!app.hasAttribute('aria-busy'),'difference chart is removed synchronously');
 await new Promise(r=>setTimeout(r,250));ok(differenceRemoveCalls===0,'difference deletion does not requery');window.fetch=differenceRemoveFetch;FullAnalysis.state.sensors=savedSensors;
 // Exercise actual row scheduling with deterministic browser frame/visibility callbacks.
 if(FullAnalysis.state.zoom)FullAnalysis.state.zoom.close();
 var nativeRAF=window.requestAnimationFrame,nativeCAF=window.cancelAnimationFrame,nativeIO=window.IntersectionObserver,frameCallbacks=new Map(),frameId=100000,visibility;
 window.requestAnimationFrame=function(fn){var id=++frameId;frameCallbacks.set(id,fn);return id;};
 window.cancelAnimationFrame=function(id){frameCallbacks.delete(id);};
 window.IntersectionObserver=function(callback){visibility=callback;this.observe=function(){};this.unobserve=function(){};this.disconnect=function(){};};
 app.querySelector('.fa-rows').replaceWith(app.querySelector('.fa-rows').cloneNode(false));FullAnalysis.state.detailTargets=null;FullAnalysis.state.sensors=['T_950','P_950','__duration__'];redrawCharts();
 var pendingPlots=Array.from(app.querySelectorAll('.fa-rows .fa-chart-scroll'));
 ok(pendingPlots.length===3&&pendingPlots.every(p=>parseFloat(p.style.minHeight)>=408&&!p.querySelector('svg')),'offscreen charts reserve their final height without eager SVG rendering');
 visibility(pendingPlots.map(p=>({target:p,isIntersecting:true})));
 ok(frameCallbacks.size===1,'many visible rows share a single pending animation frame');
 function runRenderFrame(){var pair=frameCallbacks.entries().next().value;frameCallbacks.delete(pair[0]);pair[1]();}
 runRenderFrame();ok(pendingPlots.filter(p=>p.querySelector('svg')).length===1&&frameCallbacks.size===1,'one SVG is drawn per frame while remaining rows yield to user input');
 visibility([{target:pendingPlots[1],isIntersecting:false}]);runRenderFrame();
 ok(!pendingPlots[1].querySelector('svg')&&!!pendingPlots[2].querySelector('svg'),'rows leaving the viewport are removed from pending rendering');
 visibility([{target:pendingPlots[1],isIntersecting:true}]);ok(frameCallbacks.size===1,'scrolling a deferred chart back into view schedules it');
 redrawCharts();ok(frameCallbacks.size===1&&pendingPlots.every(p=>p.isConnected),'unchanged graphs retain their DOM and pending rendering work');
 visibility(Array.from(app.querySelectorAll('.fa-rows .fa-chart-scroll')).map(p=>({target:p,isIntersecting:true})));
 while(frameCallbacks.size)runRenderFrame();
 ok(app.querySelectorAll('.fa-rows .fa-svg').length===3,'all newly visible graphs eventually render after cancellation');
 // The no-IntersectionObserver fallback must still yield and draw all graphs.
 window.IntersectionObserver=undefined;app.querySelector('.fa-rows').replaceWith(app.querySelector('.fa-rows').cloneNode(false));redrawCharts();ok(frameCallbacks.size===1,'legacy observer fallback schedules rather than blocking on every chart');
 while(frameCallbacks.size)runRenderFrame();ok(app.querySelectorAll('.fa-rows .fa-svg').length===3,'legacy observer fallback renders every chart');
 window.requestAnimationFrame=nativeRAF;window.cancelAnimationFrame=nativeCAF;window.IntersectionObserver=nativeIO;app.querySelector('.fa-rows').replaceWith(app.querySelector('.fa-rows').cloneNode(false));redrawCharts();
 // A new uncached wafer plus a mismatched response must never be silently shown.
 var extra=Object.assign({},own[0],{wafer_id:'EQ_A_new',ts:new Date(fixtureNow-1000).toISOString()});waferHistory.push(extra);rows[extra.wafer_id]=Object.assign({},rows[own[0].wafer_id],{wid:extra.wafer_id,date:extra.ts.slice(0,10)});badModel=true;app.querySelector('.fa-query').click();await waitFor(()=>app.querySelector('.fa-status').textContent.includes('모델이 변경'));ok(!app.querySelector('.fa-query').disabled&&app.querySelector('.fa-progress').hidden&&!app.querySelector('.fa-status').hidden,'model mismatch unlocks query and shows an error instead of a false complete progress bar');
 var priorMemorySource=FullAnalysis.state.source,priorMemoryDisplay=FullAnalysis.state.display,priorMemoryMarkup=app.querySelector('.fa-rows').innerHTML;
 window.dispatchEvent(new Event('semes-memory-pressure'));
 ok(typeof window.SemesRenderGuard==='undefined'&&!document.getElementById('render-memory-warning'),'OOM guard and warning UI are not loaded');
 ok(FullAnalysis.state.source===priorMemorySource&&FullAnalysis.state.display===priorMemoryDisplay&&app.querySelector('.fa-rows').innerHTML===priorMemoryMarkup,'memory-pressure events no longer clear graphs, data or cached results');
 FullAnalysis.state.source={model_id:'old',_stepTimingRows:{old:{}}};FullAnalysis.state.loaded=true;FullAnalysis.state.phaseCache.set('old',42);
 FullAnalysis.invalidateModel();
 ok(FullAnalysis.state.renderedRows.size===0&&FullAnalysis.state.rowsHost===null&&FullAnalysis.state.observer===null,'model invalidation releases detached graph and observer references');
 ok(!FullAnalysis.state.source&&!FullAnalysis.state.display&&!FullAnalysis.state.loaded&&!FullAnalysis.state.phaseCache.size&&app.querySelector('.fa-status').textContent.includes('모델이 변경'),'applying another model invalidates the old sensor cache and requires fresh data');

 // Incoming detail scopes must survive an empty or stale equipment catalog.
 badModel=false;
 async function incomingPreview(equipment){
   var host=document.createElement('section');document.body.appendChild(host);
   var points=waferHistory.filter(p=>p.tool===equipment&&p.chamber==='dsv1'),transfer={analysis:{points:points},reference:{points:points.slice(2,8)}};
   await FullAnalysis.renderOverviewPreview(host,transfer,{model_id:'fixture'});
   ok(host.querySelectorAll('.phase-preview-card').length>0,'incoming overview preview has real ranked sensor targets: '+host.querySelector('.phase-preview-status').textContent);return host;
 }
 var stalePreview=await incomingPreview('EQ_A'),staleFetch=window.fetch,releaseOld,oldWaiting=false;
 FullAnalysis.state.history=waferHistory.filter(p=>p.tool==='EQ_B');FullAnalysis.state.model='fixture';FullAnalysis.state.loaded=true;
 fixtureRevision++;
 window.fetch=async function(url,opts){if(url==='/api/full-analysis/revision'&&!oldWaiting){oldWaiting=true;return await new Promise(resolve=>{releaseOld=resolve;});}return staleFetch(url,opts);};
 app.querySelector('.fa-query').click();await waitFor(()=>releaseOld);var outdated=FullAnalysis.state.pendingQuery,outdatedController=FullAnalysis.state.controller;
 var restoreSwitch=window.switchView;window.switchView=function(){};
 stalePreview.querySelector('.phase-preview-detail').click();
 ok(outdatedController.signal.aborted&&!FullAnalysis.state.pendingQuery,'overview detail immediately cancels a running older phase query');
 ok(FullAnalysis.state.equipments.join()==='EQ_A'&&app.querySelector('.fa-equipments input[value="EQ_A"]').checked&&app.querySelector('.fa-equipment-chambers[data-equipment="EQ_A"] input[value="dsv1"]').checked,'incoming equipment and chamber stay checked despite an older history containing only another equipment');
 releaseOld(await staleFetch('/api/full-analysis/revision'));await outdated;window.fetch=staleFetch;
 ok(FullAnalysis.state.equipments.join()==='EQ_A','late canceled response cannot clear the incoming scope');
 await FullAnalysis.init({entry:true});
 ok(FullAnalysis.state.display.groups.length===1&&FullAnalysis.state.display.groups[0].equipment==='EQ_A'&&FullAnalysis.state.display.current.length>0&&FullAnalysis.state.display.current.every(p=>p.tool==='EQ_A'&&p.chamber==='dsv1'),'refreshed detail query uses the incoming scope and actual wafers');
 FullAnalysis.cancelOverviewPreview(stalePreview);stalePreview.remove();
 // A first-ever tab entry prepares the sensor catalog before loading history.
 if(FullAnalysis.state.controller)FullAnalysis.state.controller.abort();
 if(FullAnalysis.state.backgroundQuery&&FullAnalysis.state.backgroundQuery.controller)FullAnalysis.state.backgroundQuery.controller.abort();
 if(FullAnalysis.state.layoutObserver)FullAnalysis.state.layoutObserver.disconnect();if(FullAnalysis.state.observer)FullAnalysis.state.observer.disconnect();
 app.innerHTML='';await new Promise((resolve,reject)=>{var script=document.createElement('script');script.src='/static/full_analysis.js';script.onload=resolve;script.onerror=reject;document.body.appendChild(script);});
 var freshPreview=await incomingPreview('EQ_B'),incomingSensors=Array.from(freshPreview.querySelectorAll('.phase-preview-card')).map(c=>c.dataset.sensor).sort();
 ok(!FullAnalysis.state.host&&!FullAnalysis.state.history.length,'fresh detail transfer starts before phase tab or history initialization');
 freshPreview.querySelector('.phase-preview-detail').click();await FullAnalysis.init({entry:true});
 ok(FullAnalysis.state.equipments.join()==='EQ_B'&&app.querySelector('.fa-equipments input[value="EQ_B"]').checked&&!app.querySelector('.fa-equipments input[value="EQ_A"]').checked,'first tab entry preserves the transferred equipment instead of clearing it or selecting the default equipment');
 ok(FullAnalysis.state.equipmentChambers.EQ_B.join()==='dsv1'&&FullAnalysis.state.display.current.length>0&&FullAnalysis.state.display.current.every(p=>p.tool==='EQ_B'&&p.chamber==='dsv1'),'first entry keeps the transferred chamber through catalog and metadata preparation');
 ok(FullAnalysis.state.sensors.slice().sort().join()===Array.from(new Set(incomingSensors)).sort().join()&&app.querySelectorAll('.fa-row').length===incomingSensors.length,'first sensor catalog load preserves the exact sensors ranked by the overview');
 window.switchView=restoreSwitch;FullAnalysis.cancelOverviewPreview(freshPreview);freshPreview.remove();

 var periodMemory=[];FullAnalysis.clearSelection(false);FullAnalysis.state.calendarRanges=[];FullAnalysis.state.calendarDirty=true;
 for(var turn=0;turn<10;turn++){
   var previousCache=FullAnalysis.state.source._stepTimingRows,previousJob=FullAnalysis.state.backgroundQuery,previousRows=Array.from(FullAnalysis.state.renderedRows.values());
   app.querySelector('.fa-from').value=local(fixtureNow-(turn%2?30:7)*86400000);app.querySelector('.fa-to').value=local(fixtureNow+86400000);
   app.querySelector('.fa-query').click();await waitFor(()=>!app.hasAttribute('aria-busy')&&FullAnalysis.state.display);
   var usage=FullAnalysis.utils.analysisMemory();periodMemory.push(usage.summaryBytes);
   ok(Object.keys(previousCache).length===0&&previousRows.every(row=>row.display===null&&row.pointMap.size===0),'new month releases old measurement and graph owners');
   ok(!previousJob||(previousJob.source===null&&previousJob.points.length===0),'superseded month cannot retain its background cohort');
   ok(usage.summaryBytes<=usage.summaryBudget&&!usage.activeOverBudget,'repeated month fixture stays within the resident summary budget');
 }
 ok(Math.max.apply(null,periodMemory)-Math.min.apply(null,periodMemory)<1024*1024,'ten alternating period queries reach a stable cache plateau');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks,requests:requests.length,envelopeBenchmark:envelopeBenchmark,periodMemory:periodMemory})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,status:document.querySelector('.fa-status')?.textContent})}));
'''
page = '<!doctype html><meta charset="utf-8"><style>.view{display:none}.view.active{display:block}:root{--panel:#fff;--line:#dbe2ec;--txt:#172033;--txt-dim:#64748b}body{font-family:sans-serif}button,input,select{font:inherit}.btn{padding:4px 8px}</style><nav class="gnb"><button data-view="full-analysis"></button><button data-view="settings"></button></nav><div id="view-settings" class="view"></div><div id="view-overview" class="view" style="min-height:2400px"><input id="overviewKeepDate" type="date"><input id="overviewKeepChoice" type="checkbox"><details id="overviewKeepPanel" open><summary>graph</summary><div id="drillTrendChart"><div class="sc-scroll" style="width:300px;overflow:auto"><div style="width:2000px;height:30px">saved overview graph</div></div></div></details></div><div id="view-full-analysis" class="view active"><div id="fullAnalysisApp"></div></div><script>'+helpers+setup+'</script><script src="/static/full_analysis.js"></script><script>'+checks+'</script>'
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
