/* Stage-by-step measured trends and session REF comparison. No simulated values. */
(function(w){
'use strict';
var PHASES=[['supply','가압','#2563eb'],['wait','대기','#8b5cf6'],['process','공정','#059669'],['discharge','배출','#d97706']];
var STATS=[['mean','평균'],['max','최대'],['min','최소'],['std','표준편차']],DURATION='__duration__',REF_KEY='semes-full-analysis-ref-v1';
var state={host:null,history:[],catalog:{},model:null,source:null,recipe:'',equipments:[],equipmentInitialized:false,equipmentChambers:{},sensors:[],sensorInitialized:false,phases:PHASES.map(function(p){return p[0];}),stat:'mean',useRef:true,loaded:false,controller:null,timer:null,observer:null,scrollRatio:0,ref:null,display:null};
var CUSTOM_PHASE_KEY='';
state.customPhases=[];state.customEditing=null;state.chartLayout='fit';state.chartType='scatter';state.chartTypes=new Map();state.sidebarCollapsed=false;state.selection=null;state.yAxes=new Map();state.clipSeq=0;
var cacheIds=new WeakMap(),cacheSequence=0;
state.phaseCache=new Map();state.queryCache=new Map();state.rowRetryAt=new Map();state.cacheStats={phaseHits:0,phaseMisses:0,metadataHits:0,queryHits:0};
function cacheId(value){if(!value||typeof value!=='object')return 0;if(!cacheIds.has(value))cacheIds.set(value,++cacheSequence);return cacheIds.get(value);}
function clearAnalysisCache(){state.phaseCache.clear();state.queryCache.clear();state.rowRetryAt.clear();}
function memoPhaseValue(row,sensor,phase,stat,signature){
  if(!row)return null;var k=cacheId(row)+'|'+signature,cache=state.phaseCache;
  if(cache.has(k)){var value=cache.get(k);cache.delete(k);cache.set(k,value);state.cacheStats.phaseHits++;return value;}
  var value=phaseValue(row,sensor,phase,stat);state.cacheStats.phaseMisses++;cache.set(k,value);if(cache.size>100000)cache.delete(cache.keys().next().value);return value;
}
function completeSummary(row){return !!(row&&!row.missing&&row.sensor_metrics&&row.sensor_metrics.count&&row.peaks&&row.step_timing&&row.valve_phases&&row.valve_phases.version===2);}
function validCustomPhase(p){return !!p&&typeof p.id==='string'&&/^custom_[a-z0-9_]+$/.test(p.id)&&typeof p.name==='string'&&p.name.trim().length>0&&p.name.length<=40&&Number.isSafeInteger(p.from)&&Number.isSafeInteger(p.to)&&p.from>=1&&p.to>=p.from&&p.to-p.from<10000;}
function restoreCustomPhases(scope){
  CUSTOM_PHASE_KEY='semes-full-analysis-custom-phases-v2:'+scope;state.customStorageKey=CUSTOM_PHASE_KEY;
  state.customPhases=[];state.customEditing=null;state.phases=state.phases.filter(function(id){return !id.startsWith('custom_');});
  try{var savedPhases=JSON.parse(localStorage.getItem(CUSTOM_PHASE_KEY)||'[]');if(Array.isArray(savedPhases)){var phaseIds=new Set();state.customPhases=savedPhases.filter(function(p){if(!validCustomPhase(p)||phaseIds.has(p.id))return false;phaseIds.add(p.id);return true;}).slice(0,20);state.phases=state.phases.concat(state.customPhases.map(function(p){return p.id;}));}}catch(e){}
}
async function prepareCustomPhases(){
  if(state.customStorageKey)return;
  if(state.customStoragePending)return state.customStoragePending;
  state.customStoragePending=(async function(){
    var scope=w.SEMES_CUSTOM_PHASE_SCOPE;
    if(!scope){
      var controller=typeof AbortController!=='undefined'?new AbortController():null,timer=controller?setTimeout(function(){controller.abort();},5000):null;
      try{var response=await fetch('/api/ping-app',controller?{signal:controller.signal,cache:'no-store'}:{cache:'no-store'});if(response.ok){var identity=await response.json();if(identity.build_id)scope=(identity.install_id||'app')+':'+identity.build_id;}}catch(e){}finally{if(timer)clearTimeout(timer);}
    }
    if(!scope&&typeof location!=='undefined'){var build=new URLSearchParams(location.search).get('build');if(build)scope='app:'+build;}
    restoreCustomPhases(scope||'unversioned');
  })();
  return state.customStoragePending;
}
function phaseCatalog(){return PHASES.concat(state.customPhases.map(function(p,i){return [p.id,p.name,['#db2777','#0891b2','#4f46e5','#65a30d'][i%4],{from:p.from,to:p.to}];}));}
function phaseId(phase){return Array.isArray(phase)?phase[0]:phase;}
function esc(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function stamp(p){return String(p.ts||'').replace(' ','T');}
function time(p){return Date.parse(stamp(p));}
function eq(p){return sensorTrendEquipment(p);}
function key(p){return JSON.stringify([p.date||stamp(p).slice(0,10),p.wafer_id]);}
function number(v){return v==null?'자료 없음':Number(v.toPrecision(6)).toString();}
function unique(a){return Array.from(new Set(a));}
function sortedChambers(values){return unique(values||[]).sort(function(a,b){return String(a).localeCompare(String(b),undefined,{numeric:true,sensitivity:'base'})||String(a).localeCompare(String(b));});}
var FAVORITES_KEY='semes-full-analysis-sensor-favorites-v1:';
function restoreFavorites(model){
  state.favoriteModel=model;state.favoriteOverrides={};
  try{var saved=JSON.parse(localStorage.getItem(FAVORITES_KEY+JSON.stringify(model||''))||'{}');if(saved&&typeof saved==='object'&&!Array.isArray(saved))Object.keys(saved).forEach(function(name){if(typeof saved[name]==='boolean')Object.defineProperty(state.favoriteOverrides,name,{value:saved[name],writable:true,enumerable:true,configurable:true});});}catch(e){}
}
function isFavorite(name){
  return Object.prototype.hasOwnProperty.call(state.favoriteOverrides||{},name)?state.favoriteOverrides[name]:name===DURATION||["d_001_PV", "d_004_PV"].indexOf(name)>=0||(state.catalog.recon_sensors||[]).indexOf(name)>=0;
}
function toggleFavorite(name){
  var next=Object.assign({},state.favoriteOverrides);Object.defineProperty(next,name,{value:!isFavorite(name),enumerable:true,configurable:true,writable:true});
  try{localStorage.setItem(FAVORITES_KEY+JSON.stringify(state.model||''),JSON.stringify(next));}catch(e){status('즐겨찾기를 저장하지 못했습니다. 브라우저의 저장 권한을 확인하세요.');return;}
  state.favoriteOverrides=next;updateChoices();
}
function sortPoints(a){return a.slice().sort(function(a,b){return time(a)-time(b)||String(a.wafer_id).localeCompare(String(b.wafer_id));});}
function local(t){var d=new Date(t),pad=function(n){return String(n).padStart(2,'0');};return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+'T'+pad(d.getHours())+':'+pad(d.getMinutes())+':'+pad(d.getSeconds());}
function get(id){return state.host.querySelector('.fa-'+id);}
function status(text){if(state.host)get('status').textContent=text;}
function positiveSteps(row,phase){
  var id=phaseId(phase),custom=Array.isArray(phase)?phase[3]:state.customPhases.find(function(p){return p.id===id;});
  if(custom)return row?Array.from({length:custom.to-custom.from+1},function(_,i){return custom.from+i;}):[];
  var v=row&&row.valve_phases;return v&&v.version===2&&v.status==='ok'?unique(((v.steps||{})[id]||[]).map(Number).filter(function(n){return Number.isInteger(n)&&n>0;})).sort(function(a,b){return a-b;}):[];
}
function value(row,sensor,step,stat){
  if(!row)return null;
  var v=sensor===DURATION?((((row.step_timing||{}).steps||{})[step]||{}).seconds):stat==='max'?(((row.peaks||{})[sensor]||{})[step]):(((((row.sensor_metrics||{})[stat]||{})[sensor])||{})[step]);
  return typeof v==='number'&&isFinite(v)?v:null;
}
function phaseValue(row,sensor,phase,stat){
  var steps=positiveSteps(row,phase);if(!steps.length)return null;
  var values=steps.map(function(n){return value(row,sensor,n,stat);});if(values.some(function(v){return v===null;}))return null;
  if(sensor===DURATION)return values.reduce(function(a,b){return a+b;},0);
  if(stat==='max')return Math.max.apply(null,values);if(stat==='min')return Math.min.apply(null,values);
  if(steps.length===1)return values[0];
  var means=steps.map(function(n){return value(row,sensor,n,'mean');}),counts=steps.map(function(n){return value(row,sensor,n,'count');});
  if(means.some(function(v){return v===null;})||counts.some(function(n){return n===null||n<=0;}))return null;
  var count=counts.reduce(function(a,b){return a+b;},0),mean=means.reduce(function(sum,v,i){return sum+v*counts[i];},0)/count;
  if(stat==='mean')return mean;
  return Math.sqrt(Math.max(0,values.reduce(function(sum,sd,i){return sum+counts[i]*(sd*sd+Math.pow(means[i]-mean,2));},0)/count));
}
function stepRange(steps){
  var ranges=[],start=null,end=null;steps.forEach(function(n){if(start===null){start=end=n;}else if(n===end+1){end=n;}else{ranges.push(start===end?String(start):start+'–'+end);start=end=n;}});if(start!==null)ranges.push(start===end?String(start):start+'–'+end);return ranges.length?'스텝 '+ranges.join(', '):'스텝 구간 없음';
}
function thin(points,limit){
  var ordered=sortPoints(points);if(ordered.length<=limit)return {points:ordered,thinned:false};
  var pick=[];for(var i=0;i<limit;i++)pick.push(ordered[Math.floor(i*(ordered.length-1)/Math.max(1,limit-1))]);return {points:pick,thinned:true};
}
function validRef(r){return r&&isFinite(Date.parse(r.from))&&isFinite(Date.parse(r.to))&&Date.parse(r.from)<=Date.parse(r.to)&&Array.isArray(r.groups)&&r.groups.length&&r.groups.every(function(g){return typeof g.equipment==='string'&&Array.isArray(g.chambers)&&g.chambers.length;});}
function selectionKey(p){return JSON.stringify([eq(p),p.chamber,p.recipe,time(p),p.wafer_id]);}
// Original scopes retain exact wafer membership; added scopes use the same time intervals.
function selectionFilter(selection){
  var keys=new Set(selection.waferKeys),scopes=new Set(selection.waferKeys.map(function(k){return JSON.stringify(JSON.parse(k).slice(0,3));}));
  return function(p){if(scopes.has(JSON.stringify([eq(p),p.chamber,p.recipe])))return keys.has(selectionKey(p));var t=time(p);return selection.ranges.some(function(r){return t>=r[0]&&t<=r[1];});};
}
function normalizeSelectionRanges(segments,points){
  if(segments==null||(Array.isArray(segments)&&!segments.length))return [[time(points[0]),time(points[points.length-1])]];
  if(!Array.isArray(segments)||segments.some(function(r){return !Array.isArray(r)||r.length!==2||!r.every(Number.isFinite);}))return null;
  var ranges=segments.map(function(r){return [Math.min(r[0],r[1]),Math.max(r[0],r[1])];}).sort(function(a,b){return a[0]-b[0]||a[1]-b[1];}).reduce(function(all,r){var last=all[all.length-1];if(last&&r[0]<=last[1])last[1]=Math.max(last[1],r[1]);else all.push(r);return all;},[]);
  return points.every(function(p){return ranges.some(function(r){return time(p)>=r[0]&&time(p)<=r[1];});})?ranges:null;
}
function selectionRangeRuns(points,membership){
  var runs=[];points.forEach(function(p,i){var number=(membership||{})[selectionKey(p)];if(!number)return;var last=runs[runs.length-1];if(last&&last.number===number&&last.last===i-1)last.last=i;else runs.push({number:number,first:i,last:i});});return runs;
}
function selectionNotice(){if(!state.host)return;var node=get('selection-notice');node.hidden=!state.selection;node.textContent=state.selection?'선택구간에서 가져온 분석 대상 '+state.selection.waferKeys.length+'매 · '+state.selection.ranges.length+'개 구간 · 선택하지 않은 중간 구간 제외 · 옵션을 변경해도 다중구간 유지 · 조회 기간을 변경한 뒤 조회하면 연결을 해제합니다.':'';}
function clearSelection(refresh){state.selection=null;selectionNotice();if(refresh!==false&&state.host&&state.loaded&&document.getElementById('view-full-analysis').classList.contains('active'))queueQuery();}
function scopeChanged(allowLocal){
  var display=state.display,groups=selectedGroups(state),previous=display?selectedGroups(display):[];
  if(allowLocal===true&&display&&display.recipe===state.recipe&&groups.every(function(g){return g.chambers.every(function(ch){return previous.some(function(old){return old.equipment===g.equipment&&old.chambers.indexOf(ch)>=0;});});})){
    clearTimeout(state.timer);if(state.controller)state.controller.abort();state.controller=null;get('query').disabled=false;state.host.removeAttribute('aria-busy');
    function included(p){return groups.some(function(g){return g.equipment===eq(p)&&g.chambers.indexOf(p.chamber)>=0;});}
    var current=display.current.filter(included);
    state.display=Object.assign({},display,{current:current,reference:display.reference.filter(included),equipments:state.equipments.slice(),groups:groups});
    renderRows();status('선택 해제를 바로 반영했습니다. 선택기간 '+current.length+'매 · 자료 재조회 없음');return;
  }
  queueQuery();
}
function setSelection(selection,model){
  var points=selection&&selection.analysis&&selection.analysis.points,reference=selection&&selection.reference;
  if(!Array.isArray(points)||!points.length||(reference&&(!Array.isArray(reference.points)||!reference.points.length)))return false;
  if(points.concat(reference?reference.points:[]).some(function(p){return !p.wafer_id||!eq(p)||!p.chamber||!isFinite(time(p));}))return false;
  var ordered=sortPoints(points),by=new Map();ordered.forEach(function(p){if(!by.has(eq(p)))by.set(eq(p),[]);if(by.get(eq(p)).indexOf(p.chamber)<0)by.get(eq(p)).push(p.chamber);});
  var ranges=normalizeSelectionRanges(selection.analysis.timeSegments,ordered);if(!ranges)return false;
  var membership={};ordered.forEach(function(p){membership[selectionKey(p)]=ranges.findIndex(function(r){return time(p)>=r[0]&&time(p)<=r[1];})+1;});
  var scopes=new Set(ordered.map(function(p){return JSON.stringify([eq(p),p.chamber,p.recipe]);})),refSelected=sortPoints((reference?reference.points:[]).filter(function(p){return scopes.has(JSON.stringify([eq(p),p.chamber,p.recipe]));}));if(reference&&!refSelected.length)return false;
  if(reference){var ref=Object.assign({},reference,{points:refSelected,groups:null,recipes:unique(refSelected.map(function(p){return p.recipe;})),from:isFinite(Date.parse(reference.from))?reference.from:refSelected[0].ts,to:isFinite(Date.parse(reference.to))?reference.to:refSelected[refSelected.length-1].ts});
  if(!saveRef(ref,model,true))return false;}else clearRef(true);
  state.selection={from:ordered[0].ts,to:ordered[ordered.length-1].ts,waferKeys:unique(ordered.map(selectionKey)),ranges:ranges,rangeByWafer:membership,model_id:model||state.model};
  state.equipments=Array.from(by.keys());state.equipmentChambers={};by.forEach(function(chambers,e){state.equipmentChambers[e]=sortedChambers(chambers);});state.equipmentInitialized=true;
  state.from=local(Date.parse(state.selection.from));state.to=local(Date.parse(state.selection.to));
  var recipes=unique(ordered.map(function(p){return p.recipe;}).filter(Boolean));state.recipe=recipes.length===1?recipes[0]:'';
  if(state.host){get('from').value=local(Date.parse(state.selection.from));get('to').value=local(Date.parse(state.selection.to));if(state.model)updateChoices();selectionNotice();}
  return true;
}
try{var saved=JSON.parse(sessionStorage.getItem(REF_KEY)||'null');if(validRef(saved))state.ref=saved;}catch(e){}
function refPoints(history,r){if(!validRef(r))return [];var a=Date.parse(r.from),b=Date.parse(r.to),keys=Array.isArray(r.waferKeys)?new Set(r.waferKeys):null;return history.filter(function(p){return (keys?keys.has(selectionKey(p)):time(p)>=a&&time(p)<=b)&&(!r.recipes||!r.recipes.length||r.recipes.indexOf(p.recipe)>=0)&&r.groups.some(function(g){return g.equipment===eq(p)&&g.chambers.indexOf(p.chamber)>=0;});});}
function saveRef(selection,model,quiet){
  if(!selection){clearRef();return;}
  var groups=selection.groups;
  if(!groups){var by=new Map();(selection.points||[]).forEach(function(p){if(!by.has(eq(p)))by.set(eq(p),[]);by.get(eq(p)).push(p.chamber);});groups=Array.from(by).map(function(e){return {equipment:e[0],chambers:unique(e[1])};});}
  var r={from:selection.from,to:selection.to,groups:groups,recipes:selection.recipes||unique((selection.points||[]).map(function(p){return p.recipe;}).filter(Boolean)),model_id:model||state.model};
  if(Array.isArray(selection.points))r.waferKeys=unique(selection.points.map(selectionKey));
  if(!validRef(r))return false;state.ref=r;state.useRef=true;try{sessionStorage.setItem(REF_KEY,JSON.stringify(r));}catch(e){}
  refreshRef();if(!quiet&&state.host&&document.getElementById('view-full-analysis').classList.contains('active')&&state.loaded)runQuery(false);return true;
}
function clearRef(quiet){
  state.ref=null;try{sessionStorage.removeItem(REF_KEY);}catch(e){}refreshRef();
  if(quiet!==true&&state.host&&state.display){
    state.display=Object.assign({},state.display,{ref:null,reference:[]});renderRows();
    if(!state.host.hasAttribute('aria-busy'))status('REF를 해제했습니다. 분석구간은 그대로 표시합니다.');
  }
}
function refLabel(r){return r.groups.map(function(g){return g.equipment+' · '+g.chambers.join(', ');}).join(' / ')+' · 레시피 '+(r.recipes&&r.recipes.length?r.recipes.join(', '):'전체')+' · '+r.from.replace('T',' ')+' ~ '+r.to.replace('T',' ');}
function refreshRef(){if(!state.host)return;get('ref-label').textContent=state.ref?refLabel(state.ref):'REF 미선택 · 선택 분석구간의 실측 추이를 표시합니다.';get('use-ref').checked=state.useRef;get('ref-clear').disabled=!state.ref;}
function css(){if(document.getElementById('full-analysis-style'))return;var s=document.createElement('style');s.id='full-analysis-style';s.textContent='.fa-main{background:var(--panel,#fff);color:var(--txt);border:1px solid var(--line);border-radius:16px;padding:20px}.fa-controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0;font-size:12px}.fa-choices{display:flex;gap:8px;flex-wrap:wrap;padding:8px 0;max-height:240px;overflow:auto}.fa-choices label{display:inline-flex;gap:4px;align-items:center}.fa-group{width:100%;border-top:1px solid var(--line);padding-top:8px}.fa-equipment-group{border:1px solid var(--line);border-radius:12px;padding:12px;margin:18px 0}.fa-equipment-title{margin:0 0 8px;font-size:16px}.fa-equipment-chambers{width:100%;padding:8px;border:1px solid var(--line);border-radius:8px}.fa-equipment-chambers> b{display:block;margin-bottom:6px}.fa-row{border:1px solid var(--line);border-radius:10px;margin:12px 0;padding:10px;min-width:0}.fa-row-head{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px}.fa-chart-scroll{overflow-x:auto;overflow-y:hidden;max-width:100%;box-sizing:border-box;min-height:282px;margin-top:8px;padding-bottom:8px}.fa-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin:12px 0}.fa-refbar{padding:10px;border:1px dashed var(--accent,#2563eb);border-radius:8px;font-size:12px;margin:12px 0}.fa-ref-editor{margin:10px 0;border:1px solid var(--line);padding:12px;border-radius:8px}.fa-ref-editor[hidden]{display:none!important}.fa-panel-controls{justify-content:flex-end;margin:0 0 10px}.fa-layout{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:20px;align-items:start}.fa-layout.fa-sidebar-collapsed{grid-template-columns:minmax(0,1fr)}.fa-sidebar[hidden]{display:none!important}.fa-workspace{min-width:0}.fa-phases{display:flex;gap:8px;flex-wrap:wrap}.fa-custom-phase-form{display:flex;flex-wrap:wrap;gap:8px}.fa-custom-phase-form label{display:flex;gap:4px;align-items:center;flex-wrap:wrap;width:100%;font-size:12px}.fa-custom-phase-form input{box-sizing:border-box;min-width:0;width:100%;font-size:12px;padding:4px 7px}.fa-custom-item{padding:8px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.fa-custom-item .btn{margin:4px 4px 0 0;font-size:11px;padding:4px 8px}.fa-sidebar{position:sticky;top:12px;max-height:calc(100vh - 32px);overflow:auto;min-width:0;padding:12px;border:1px solid var(--line);border-radius:10px;background:var(--panel,#fff)}.fa-selection-section+.fa-selection-section{margin-top:16px;padding-top:12px;border-top:1px solid var(--line)}.fa-sidebar .fa-choices{max-height:none}.fa-sidebar .fa-sensor-search{width:100%;box-sizing:border-box}.fa-sidebar .fa-equipment-chambers{box-sizing:border-box}.fa-sidebar .fa-equipment-chamber-choices{display:block}.fa-sidebar .fa-equipment-chambers+.fa-equipment-chambers{margin-top:8px}@media(max-width:900px){.fa-layout{grid-template-columns:minmax(0,1fr)}.fa-sidebar{position:static;max-height:420px;grid-row:1}}.fa-selected{background:var(--accent,#2563eb)!important;color:white!important}.fa-empty{padding:24px;color:var(--txt-dim)}.fa-ref-chambers{display:flex;gap:12px;flex-wrap:wrap}#fullAnalysisApp .fa-workspace>.fa-controls,#fullAnalysisApp .fa-selection-section,#fullAnalysisApp .fa-refbar,#fullAnalysisApp .fa-ref-editor{font-size:12px;line-height:1.45}.fa-selection-title{font-size:12px;font-weight:600;margin:0 0 8px}#fullAnalysisApp .fa-choices,#fullAnalysisApp .fa-choices label,#fullAnalysisApp .fa-ref-chambers label,#fullAnalysisApp .fa-controls label,#fullAnalysisApp .fa-controls b{font-size:12px}#fullAnalysisApp .fa-controls .btn,#fullAnalysisApp .fa-choices .btn,#fullAnalysisApp .fa-ref-chambers .btn{font-size:11px;padding:4px 8px;line-height:1.4}#fullAnalysisApp .fa-controls input:not([type=checkbox]),#fullAnalysisApp .fa-controls select,#fullAnalysisApp .fa-sensor-search{font-size:12px;padding:4px 7px}#fullAnalysisApp .fa-equipment-chambers>b,#fullAnalysisApp .fa-group{font-size:11px}';document.head.appendChild(s);}
function mount(){
  css();state.host=document.getElementById('fullAnalysisApp');
  var overview=document.getElementById('drillTrendChart'),opts=overview&&overview._opts||{},now=Date.now();state.from=opts.axisStart||local(now-86400000);state.to=opts.axisEnd||local(now);if(state.selection){state.from=state.selection.from;state.to=state.selection.to;}
  state.host.innerHTML='<div class="fa-controls"><b>선택기간</b>'+[['24h','최근 24시간'],['3d','최근 3일'],['7d','최근 7일']].map(function(x){return '<button class="btn soft fa-quick" data-range="'+x[0]+'">'+x[1]+'</button>';}).join('')+'<label>시작 <input class="fa-from" type="datetime-local" step="1" required></label><label>종료 <input class="fa-to" type="datetime-local" step="1" required></label><button class="btn primary fa-query">조회</button></div><div class="fa-controls"><label>레시피 <select class="fa-recipe" aria-label="전체분석 레시피 선택"></select></label></div><section class="fa-selection-section"><h3 class="fa-selection-title">설비 선택</h3><div class="fa-equipments fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-selection-title">챔버 선택</h3><div class="fa-equipment-chamber-choices fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-sensor-summary fa-selection-title">센서 · 공정 소요시간 선택</h3><input class="fa-sensor-search" type="search" placeholder="센서 검색" aria-label="전체분석 센서 검색"><div class="fa-sensors fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-selection-title">사용자 단계 저장</h3><form class="fa-custom-phase-form"><label>단계 이름 <input class="fa-custom-name" maxlength="40" required placeholder="예: 초기 안정화"></label><label>시작 스텝 <input class="fa-custom-from" type="number" min="1" step="1" required></label><label>끝 스텝 <input class="fa-custom-to" type="number" min="1" step="1" required></label><button class="btn primary fa-custom-save" type="submit">단계 저장</button><button class="btn soft fa-custom-new" type="button">새 단계</button></form><div class="fa-custom-status muted" role="status"></div><div class="fa-custom-list"></div><p class="muted">저장한 단계는 위의 단계 체크박스에서 선택할 수 있습니다. 같은 빌드에서 유지되며 새 빌드에서는 초기화됩니다.</p></section><div class="fa-selection-notice muted" hidden></div><div class="fa-controls"><b>단계</b><span class="fa-phases"></span><b>공정 통계값</b><span class="fa-statistics"></span></div><div class="fa-refbar"><b>REF</b> <span class="fa-ref-label"></span><div class="fa-controls"><label><input class="fa-use-ref" type="checkbox"> REF와 비교 (단계마다 옆에 표시)</label><button class="btn soft fa-ref-edit">REF 직접 설정</button><button class="btn soft fa-ref-clear">REF 해제</button><button class="btn soft fa-overview">Overview에서 선택</button></div></div><div class="fa-ref-editor" hidden></div><div class="fa-status muted" role="status"></div><div class="fa-legend">'+PHASES.map(function(p){return '<span style="color:'+p[2]+'">● '+p[1]+'</span>';}).join('')+'<span>REF: 옅은 배경</span></div><p class="fa-plot-help muted" style="font-size:12px">점 하나는 웨이퍼 한 장의 공정 통계값입니다. 공정에 포함된 스텝 전체의 센서 측정값으로 계산하며, 평균은 스텝별 유효 샘플 수로 가중합니다. 최대·최소·표준편차도 공정 전체 기준입니다. 공정 소요시간은 해당 스텝 소요시간의 합계입니다. 스텝 구간은 각 챔버 아래에 표시하고, 점은 종료시간 순서로 배치합니다. 같은 공정 안에서 설비는 선택 순서, 각 챔버는 번호순으로 좌우로 이어 표시하며, 모든 설비·챔버·REF가 Y축을 공유합니다.</p><div class="fa-rows"></div>';
  var layout=document.createElement('div'),workspace=document.createElement('div'),sidebar=document.createElement('aside');
  layout.className='fa-layout';workspace.className='fa-workspace';sidebar.className='fa-sidebar';sidebar.setAttribute('aria-label','전체분석 설비·챔버·센서 선택');
  Array.from(state.host.children).forEach(function(node){(node.classList.contains('fa-selection-section')?sidebar:workspace).appendChild(node);});
  layout.appendChild(workspace);layout.appendChild(sidebar);state.host.appendChild(layout);
  sidebar.id='full-analysis-option-panel';
  var panelControls=document.createElement('div');panelControls.className='fa-controls fa-panel-controls';panelControls.innerHTML='<button class="btn soft fa-sidebar-toggle" type="button" aria-controls="full-analysis-option-panel"></button>';state.host.prepend(panelControls);
  function togglePanel(){layout.classList.toggle('fa-sidebar-collapsed',state.sidebarCollapsed);sidebar.hidden=state.sidebarCollapsed;var button=get('sidebar-toggle');button.setAttribute('aria-expanded',String(!state.sidebarCollapsed));button.textContent=state.sidebarCollapsed?'옵션 패널 펼치기':'옵션 패널 접기';}
  get('sidebar-toggle').onclick=function(){state.sidebarCollapsed=!state.sidebarCollapsed;togglePanel();if(state.display&&!state.layoutObserver)renderRows();};togglePanel();
  var chartStatus=document.createElement('span');chartStatus.className='fa-chart-width-status muted';chartStatus.textContent='자동 너비';get('statistics').parentElement.appendChild(chartStatus);
  var overviewButton=document.createElement('button');overviewButton.className='btn soft fa-chart-overview';overviewButton.type='button';overviewButton.textContent='한눈에 보기';overviewButton.setAttribute('aria-pressed','false');chartStatus.after(overviewButton);
  overviewButton.onclick=function(){var overview=state.chartLayout!=='overview';state.chartLayout=overview?'overview':'fit';chartStatus.textContent=overview?'한눈에 보기':'자동 너비';overviewButton.setAttribute('aria-pressed',String(overview));overviewButton.textContent=overview?'자동 너비로 보기':'한눈에 보기';if(state.display)renderRows();};
  var chartTypes=document.createElement('span');chartTypes.className='fa-chart-types';chartTypes.setAttribute('role','group');chartTypes.setAttribute('aria-label','전체분석 그래프 형태');chartTypes.style.cssText='display:inline-flex;gap:6px';
  [['scatter','전체 산점도'],['box','전체 박스플롯']].forEach(function(item){var button=document.createElement('button');button.type='button';button.className='btn soft fa-chart-type';button.dataset.chartType=item[0];button.textContent=item[1];button.onclick=function(){state.chartType=item[0];state.chartTypes.clear();if(state.display)renderRows();else updateChartTypes();};chartTypes.appendChild(button);});overviewButton.after(chartTypes);var typeStatus=document.createElement('span');typeStatus.className='fa-chart-type-status muted';typeStatus.setAttribute('role','status');chartTypes.after(typeStatus);updateChartTypes();
  if(window.ResizeObserver){var lastWidth=workspace.clientWidth,frame=null;state.layoutObserver=new ResizeObserver(function(entries){if(!workspace.isConnected){state.layoutObserver.disconnect();return;}var width=entries[0].contentRect.width;if(Math.abs(width-lastWidth)<1)return;lastWidth=width;if(frame!==null)cancelAnimationFrame(frame);frame=requestAnimationFrame(function(){frame=null;if(state.display&&workspace.isConnected&&!state.host.hasAttribute('aria-busy'))renderRows();});});state.layoutObserver.observe(workspace);}

  get('from').value=local(Date.parse(state.from));get('to').value=local(Date.parse(state.to));
  get('query').onclick=function(){runQuery(true,true);};function periodEdited(){status('기간을 변경했습니다. 조회 버튼을 누르면 반영됩니다.');}get('from').onchange=periodEdited;get('to').onchange=periodEdited;get('recipe').onchange=function(){state.recipe=this.value;get('ref-editor').hidden=true;scopeChanged();};
  state.host.querySelectorAll('.fa-quick').forEach(function(b){b.onclick=function(){var days={"24h":1,"3d":3,"7d":7}[b.dataset.range],end=Date.now();get('from').value=local(end-days*86400000);get('to').value=local(end);periodEdited();};});
  renderPhaseChoices();setupCustomPhases();
  STATS.forEach(function(pair){var b=document.createElement('button');b.className='btn soft fa-stat';b.dataset.stat=pair[0];b.textContent=pair[1];b.onclick=function(){state.stat=pair[0];if(state.display)renderRows();updateStats();};get('statistics').appendChild(b);});
  get('sensor-search').oninput=filterSensors;get('use-ref').onchange=function(){state.useRef=this.checked;queueQuery();};get('ref-edit').onclick=editRef;get('ref-clear').onclick=clearRef;get('overview').onclick=function(){switchView('overview');};updateStats();refreshRef();selectionNotice();
}
function visibleChartTypes(){var types=unique(Array.from(state.host.querySelectorAll('.fa-row')).map(function(row){return row.dataset.chartType;}));return types.length?types:[state.chartType];}
function updateChartTypes(){var types=visibleChartTypes();state.host.querySelectorAll('.fa-chart-type').forEach(function(button){var selected=types.length===1&&button.dataset.chartType===types[0];button.classList.toggle('fa-selected',selected);button.setAttribute('aria-pressed',String(selected));});var message=get('chart-type-status');if(message){message.textContent=types.length>1?'개별 그래프 설정 적용 중':'';message.hidden=types.length<2;}}
function chartTypeKey(display,sensor,rangeNumber){return JSON.stringify([display.model||state.model||'',sensor,rangeNumber||0,rangeNumber?(display.selectionRanges||[])[rangeNumber-1]:null]);}
function rowChartType(display,sensor,rangeNumber){return state.chartTypes.get(chartTypeKey(display,sensor,rangeNumber))||state.chartType;}
function chartTypeToggle(row,className){
  var button=document.createElement('button');button.type='button';button.className='btn soft '+className;var boxed=row.display.chartType==='box';button.textContent=boxed?'산점도':'박스플롯';button.setAttribute('aria-pressed',String(boxed));button.setAttribute('aria-label',row.title+' · '+row.sensor+' · '+button.textContent);
  button.onclick=function(){var zoom=!!button.closest('.fa-zoom'),type=boxed?'scatter':'box';if(type===state.chartType)state.chartTypes.delete(row.chartTypeKey);else state.chartTypes.set(row.chartTypeKey,type);renderRows();if(zoom&&state.zoom)state.zoom.typeHost.querySelector('button').focus();else{var next=Array.from(get('rows').querySelectorAll('.fa-row')).find(function(section){return section.dataset.rowId===row.id;});if(next)next.querySelector('.fa-row-type-toggle').focus({preventScroll:true});}};
  return button;
}

function boxSummary(values){
  var sorted=values.filter(function(value){return typeof value==='number'&&isFinite(value);}).slice().sort(function(a,b){return a-b;});
  if(!sorted.length)return null;
  function quantile(p){var position=(sorted.length-1)*p,index=Math.floor(position),fraction=position-index;return fraction?sorted[index]*(1-fraction)+sorted[index+1]*fraction:sorted[index];}
  var q1=quantile(.25),median=quantile(.5),q3=quantile(.75),iqr=q3-q1,low=q1-1.5*iqr,high=q3+1.5*iqr;
  var lower=sorted.find(function(value){return value>=low;}),upper=sorted.slice().reverse().find(function(value){return value<=high;});
  return {count:sorted.length,min:sorted[0],max:sorted[sorted.length-1],q1:q1,median:median,q3:q3,lower:lower,upper:upper,outsideCount:sorted.filter(function(value){return value<lower||value>upper;}).length};
}
function renderPhaseChoices(){
  var node=get('phases');node.innerHTML='';
  phaseCatalog().forEach(function(p){var label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=p[0];check.checked=state.phases.indexOf(p[0])>=0;
    check.onchange=function(){state.phases=Array.from(node.querySelectorAll('input:checked')).map(function(c){return c.value;});if(state.display)renderRows();};
    label.style.color=p[2];label.appendChild(check);label.appendChild(document.createTextNode(p[1]+(p[3]?' (스텝 '+p[3].from+'–'+p[3].to+')':'')));node.appendChild(label);
  });
  renderPhaseLegend();
}
function renderPhaseLegend(){
  var help=get('plot-help');if(help){if(!state.scatterHelp)state.scatterHelp=help.textContent;help.textContent=visibleChartTypes().length>1?'산점도와 박스플롯을 그래프별로 함께 표시합니다. 각 그래프의 전환 버튼으로 변경할 수 있습니다. 박스: 25~75% · 가운데 선: 중앙값 · 수염: 1.5 IQR 범위 안의 실제 최솟값·최댓값.':visibleChartTypes()[0]==='box'?'박스플롯은 선택한 공정 통계값의 전체 유효 웨이퍼 분포입니다. 박스: 25~75% · 가운데 선: 중앙값 · 수염: 1.5 IQR 범위 안의 실제 최솟값·최댓값 · 수염 밖 점: 개별 웨이퍼 (모델 불량 판정과 별개).':state.scatterHelp;}
  var legend=state.host.querySelector('.fa-legend'),display=state.display||{},chambers=sortedChambers(selectedGroups(display).flatMap(function(g){return g.chambers;}));
  legend.innerHTML=chambers.map(function(ch){return '<span class="fa-chamber-legend" data-chamber="'+esc(ch)+'" style="color:'+chamberColor(ch)+'">● '+esc(String(ch).toUpperCase())+'</span>';}).join('')+'<span>공정: '+phaseCatalog().filter(function(p){return state.phases.indexOf(p[0])>=0;}).map(function(p){return '<span class="fa-phase-legend" style="color:'+p[2]+'">'+esc(p[1])+'</span>';}).join(' · ')+'</span><span>REF: 옅은 배경·점선 테두리</span>'+((display.selectionRanges||[]).length>1?'<span>세로 점선·옅은 배경: 선택구간 경계 · 구간별 공통 Y축</span>':'');
}
function setupCustomPhases(){
  var form=get('custom-phase-form'),message=get('custom-status');
  function reset(){state.customEditing=null;form.reset();get('custom-save').textContent='단계 저장';}
  function persist(next,selected){
    try{localStorage.setItem(CUSTOM_PHASE_KEY,JSON.stringify(next));}catch(e){message.textContent='단계를 저장하지 못했습니다. 브라우저의 저장 권한을 확인하세요.';return false;}
    state.customPhases=next;state.phases=selected;renderPhaseChoices();renderList();if(state.display)renderRows();return true;
  }
  function renderList(){
    var list=get('custom-list');list.innerHTML='';
    if(!state.customPhases.length){list.textContent='저장한 사용자 단계가 없습니다.';return;}
    state.customPhases.forEach(function(p){var item=document.createElement('div');item.className='fa-custom-item';item.dataset.phase=p.id;
      var name=document.createElement('div');name.textContent=p.name+' · 스텝 '+p.from+'–'+p.to;item.appendChild(name);
      var edit=document.createElement('button');edit.type='button';edit.className='btn soft fa-custom-edit';edit.textContent='수정';edit.setAttribute('aria-label',p.name+' 단계 수정');edit.onclick=function(){state.customEditing=p.id;get('custom-name').value=p.name;get('custom-from').value=p.from;get('custom-to').value=p.to;get('custom-save').textContent='변경 저장';message.textContent='단계의 이름과 스텝 범위를 수정하세요.';get('custom-name').focus();};item.appendChild(edit);
      var remove=document.createElement('button');remove.type='button';remove.className='btn soft fa-custom-delete';remove.textContent='삭제';remove.setAttribute('aria-label',p.name+' 단계 삭제');remove.onclick=function(){if(persist(state.customPhases.filter(function(v){return v.id!==p.id;}),state.phases.filter(function(id){return id!==p.id;}))){if(state.customEditing===p.id)reset();message.textContent='단계를 삭제했습니다.';}};item.appendChild(remove);list.appendChild(item);
    });
  }
  get('custom-new').onclick=function(){reset();message.textContent='새 단계의 이름과 스텝 범위를 입력하세요.';};
  form.onsubmit=function(e){e.preventDefault();
    var id=state.customEditing||'custom_'+Date.now().toString(36)+'_'+Math.random().toString(36).slice(2,10),p={id:id,name:get('custom-name').value.trim(),from:Number(get('custom-from').value),to:Number(get('custom-to').value)};
    if(!form.checkValidity()||!validCustomPhase(p)){message.textContent='이름(1~40자)과 양의 정수 스텝 범위를 확인하세요. 시작 ≤ 끝, 최대 10,000개 스텝입니다.';return;}
    if(state.customPhases.some(function(v){return v.id!==id&&v.name===p.name;})){message.textContent='같은 이름의 단계가 있습니다. 다른 이름을 입력하세요.';return;}
    if(!state.customEditing&&state.customPhases.length>=20){message.textContent='사용자 단계는 최대 20개까지 저장할 수 있습니다.';return;}
    var next=state.customEditing?state.customPhases.map(function(v){return v.id===id?p:v;}):state.customPhases.concat([p]),selected=state.customEditing?state.phases.slice():state.phases.concat([id]);
    if(persist(next,selected)){reset();message.textContent='저장했습니다. 단계 선택과 그래프에 반영했습니다.';}
  };
  renderList();
}
function updateStats(){state.host.querySelectorAll('.fa-stat').forEach(function(b){b.classList.toggle('fa-selected',b.dataset.stat===state.stat);b.setAttribute('aria-pressed',String(b.dataset.stat===state.stat));});}
function choices(node,items,selected,change,max,grouped){
  node.innerHTML='';var commands=document.createElement('span');commands.style.width='100%';
  [['전체 선택'+(max?' (최대 '+max+'개)':''),true],['전체 해제',false]].forEach(function(pair){var b=document.createElement('button');b.type='button';b.className='btn soft';b.textContent=pair[0];b.onclick=function(){change(pair[1]?items.slice(0,max||items.length).map(function(x){return x.value;}):[]);};commands.appendChild(b);});node.appendChild(commands);
  var last=null,lastSection=null;items.forEach(function(item){
    if(item.section&&item.section!==lastSection){var heading=document.createElement('b');heading.className='fa-group fa-sensor-section';heading.dataset.section=item.section;heading.textContent=item.section==='favorites'?'★ 즐겨찾기':'나머지 센서 · 공정 소요시간';node.appendChild(heading);lastSection=item.section;last=null;}
    if(grouped&&item.section!=='favorites'&&item.value!==DURATION){var area=typeof trendSensorArea==='function'?trendSensorArea(item.value):6;if(area!==last){var title=document.createElement('b');title.className='fa-group';title.textContent=typeof TREND_AREAS!=='undefined'?TREND_AREAS[area]:'센서';node.appendChild(title);last=area;}}
    var label=document.createElement('label'),check=document.createElement('input');label.dataset.name=item.label.toLowerCase();if(item.section)label.dataset.sensorSection=item.section;check.type='checkbox';check.value=item.value;check.checked=selected.indexOf(item.value)>=0;check.onchange=function(){var checked=Array.from(node.querySelectorAll('input:checked')).map(function(c){return c.value;}),next=selected.filter(function(v){return checked.indexOf(v)>=0;}).concat(checked.filter(function(v){return selected.indexOf(v)<0;}));if(max&&next.length>max){check.checked=false;status('한 번에 최대 '+max+'개까지 선택하세요.');return;}change(next);};label.appendChild(check);label.appendChild(document.createTextNode(item.label));if(item.favorite!==undefined){var star=document.createElement('button');star.type='button';star.className='btn soft fa-sensor-favorite';star.dataset.sensor=item.value;star.textContent=item.favorite?'★':'☆';star.setAttribute('aria-pressed',String(item.favorite));star.setAttribute('aria-label',item.label+(item.favorite?' 즐겨찾기 해제':' 즐겨찾기 추가'));star.title=star.getAttribute('aria-label');star.onclick=function(e){e.preventDefault();e.stopPropagation();toggleFavorite(item.value);};label.appendChild(star);}node.appendChild(label);
  });
}
function updateChoices(){
  var equipments=unique(state.history.map(eq)).sort();if(!state.equipmentInitialized&&equipments.length){state.equipments=[equipments[0]];state.equipmentInitialized=true;}state.equipments=state.equipments.filter(function(e){return equipments.indexOf(e)>=0;});
  var recipes=unique(state.history.map(function(p){return p.recipe;}).filter(Boolean)).sort(),recipeSelect=get('recipe');recipeSelect.innerHTML='';
  var allRecipes=document.createElement('option');allRecipes.value='';allRecipes.textContent='전체 레시피';recipeSelect.appendChild(allRecipes);
  recipes.concat(state.recipe&&recipes.indexOf(state.recipe)<0?[state.recipe]:[]).forEach(function(name){var option=document.createElement('option');option.value=name;option.textContent=name+(recipes.indexOf(name)<0?' (자료 없음)':'');recipeSelect.appendChild(option);});recipeSelect.value=state.recipe;
  choices(get('equipments'),equipments.map(function(e){return {value:e,label:e};}),state.equipments,function(v){state.equipments=v;state.equipmentInitialized=true;updateChoices();scopeChanged(true);},20);
  var chamberChoices=get('equipment-chamber-choices');chamberChoices.innerHTML='';
  state.equipments.forEach(function(e){
    var available=sortedChambers(state.history.filter(function(p){return eq(p)===e;}).map(function(p){return p.chamber;}).filter(Boolean));
    var selected=state.equipmentChambers[e];state.equipmentChambers[e]=sortedChambers(Array.isArray(selected)?selected.filter(function(c){return available.indexOf(c)>=0;}):available);
    var group=document.createElement('div');group.className='fa-equipment-chambers';group.dataset.equipment=e;var title=document.createElement('b');title.textContent=e+' · 챔버 선택';group.appendChild(title);var options=document.createElement('div');options.className='fa-choices';group.appendChild(options);chamberChoices.appendChild(group);
    choices(options,available.map(function(c){return {value:c,label:c};}),state.equipmentChambers[e],function(v){state.equipmentChambers[e]=sortedChambers(v);updateChoices();scopeChanged(true);});
  });
  var io=new Set(state.catalog.io||[]),sensorNames=new Set((state.catalog.recon_sensors||[]).concat(state.catalog.input_sensors||[]));
  if(state.source)Object.keys(state.source._stepTimingRows).forEach(function(k){Object.keys((((state.source._stepTimingRows[k]||{}).sensor_metrics||{}).mean)||{}).forEach(function(name){sensorNames.add(name);});});
  if(state.favoriteModel!==state.model)restoreFavorites(state.model);
  var names=Array.from(sensorNames).filter(function(n){return !io.has(n)&&!/^\d+$/.test(n);});if(typeof trendSensorCompare==='function')names.sort(trendSensorCompare);else names.sort();
  state.availableSensors=names;if(!state.sensorInitialized){state.sensors=names.length?[names[0]]:[DURATION];state.sensorInitialized=true;}
  state.sensors=state.sensors.filter(function(s){return s===DURATION||names.indexOf(s)>=0;});
  var selectable=names.concat([DURATION]),favorites=selectable.filter(isFavorite),otherNames=selectable.filter(function(n){return !isFavorite(n);});
  function sensorItem(n,section){return {value:n,label:n===DURATION?'공정 소요시간 (초)':n,favorite:isFavorite(n),section:section};}
  var sensorItems=favorites.map(function(n){return sensorItem(n,'favorites');}).concat(otherNames.map(function(n){return sensorItem(n,'other');}));
  choices(get('sensors'),sensorItems,state.sensors,function(v){state.sensors=v;updateChoices();queueQuery();},20,true);
  if(!favorites.length){var empty=document.createElement('div');empty.className='fa-favorites-empty muted';empty.style.width='100%';empty.textContent='즐겨찾기 없음 · 센서 옆 별표로 추가하세요.';get('sensors').insertBefore(empty,get('sensors').children[1]);}
  get('sensors').querySelector('button').onclick=function(){state.sensors=Array.from(get('sensors').querySelectorAll('label[data-name]')).filter(function(label){return !label.hidden;}).map(function(label){return label.querySelector('input').value;}).slice(0,20);updateChoices();queueQuery();};
  var favoritesButton=document.createElement('button');favoritesButton.type='button';favoritesButton.className='btn soft fa-favorites-select';favoritesButton.textContent='즐겨찾기 선택';favoritesButton.onclick=function(){var favorites=selectable.filter(isFavorite);state.sensors=favorites.slice(0,20);updateChoices();queueQuery();if(favorites.length>20)status('즐겨찾기 중 앞의 20개 센서를 선택했습니다.');};get('sensors').firstChild.appendChild(favoritesButton);
  get('sensor-summary').textContent='센서 · 공정 소요시간 선택 ('+state.sensors.length+'개 / 최대 20개)';filterSensors();
}
function filterSensors(){
  var query=get('sensor-search').value.trim().toLowerCase(),node=get('sensors');node.querySelectorAll('label[data-name]').forEach(function(label){label.hidden=!!query&&label.dataset.name.indexOf(query)<0;label.style.display=label.hidden?'none':'inline-flex';});
  node.querySelectorAll('.fa-group').forEach(function(heading){var visible=false;for(var next=heading.nextElementSibling;next;next=next.nextElementSibling){if(next.classList.contains(heading.classList.contains('fa-sensor-section')?'fa-sensor-section':'fa-group'))break;if(next.matches('label[data-name]')&&!next.hidden){visible=true;break;}}heading.hidden=!visible;});
}

function queueQuery(){
  clearTimeout(state.timer);if(state.controller)state.controller.abort();get('query').disabled=false;state.host.setAttribute('aria-busy','true');status('선택한 옵션을 모든 분석 그래프에 반영 중…');state.timer=setTimeout(function(){runQuery(false);},180);
}
async function runQuery(refresh,applyPeriod){
  clearTimeout(state.timer);var from=get('from'),to=get('to'),useInputs=applyPeriod||!state.loaded,queryFrom=useInputs?from.value:local(Date.parse(state.from)),queryTo=useInputs?to.value:local(Date.parse(state.to)),a=Date.parse(queryFrom),b=Date.parse(queryTo);
  if((useInputs&&(!from.validity.valid||!to.validity.valid))||!isFinite(a)||!isFinite(b)||a>b){state.host.removeAttribute('aria-busy');status('시작·종료 일시를 올바르게 입력하세요.');return;}
  if(state.controller)state.controller.abort();var controller=new AbortController();state.controller=controller;var signal=controller.signal;get('query').disabled=true;state.host.setAttribute('aria-busy','true');status('실측 자료 조회 중…');
  function live(){return state.controller===controller&&!signal.aborted;}
  try{
    var revision=null,reusedMetadata=false;
    try{var check=await fetch('/api/full-analysis/revision',{signal:signal,cache:'no-store'});if(check.ok){var info=await check.json();if(info&&typeof info.revision==='string'&&typeof info.model_id==='string'&&info.sensors)revision=info;}}catch(error){if(signal.aborted)throw error;}
    if(!live())return;
    if(!state.source||(revision?(revision.revision!==state.dataRevision||revision.model_id!==state.model):refresh)){
      var responses=await Promise.all([fetch('/api/scatter?limit=1000000&chamber=all&recipe=all',{signal:signal}),revision?Promise.resolve({ok:true,json:async function(){return revision.sensors;}}):fetch('/api/sensors',{signal:signal})]);
      if(!responses[0].ok||!responses[1].ok)throw Error('조회 조건 또는 센서 목록을 불러오지 못했습니다.');
      var data=await responses[0].json(),catalog=await responses[1].json();if(!live())return;
      if(revision&&revision.model_id!==data.model_id)throw Error('조회 중 모델이 변경되었습니다. 조회를 다시 눌러주세요.');
      state.history=sortPoints((data.points||[]).filter(function(p){return p.wafer_id&&isFinite(time(p));}));state.catalog=catalog;
      state.model=data.model_id;state.source={model_id:state.model,_stepTimingRows:{}};state.dataRevision=revision?revision.revision:null;clearAnalysisCache();
      state.rule=data.rule||null;updateChoices();
    }else{reusedMetadata=true;state.cacheStats.metadataHits++;}
    if(state.selection&&state.selection.model_id&&state.selection.model_id!==state.model)throw Error('선택구간의 모델이 변경되었습니다. 종합 산점도에서 구간을 다시 선택하세요.');
    if(state.selection&&applyPeriod&&(a!==Date.parse(local(Date.parse(state.selection.from)))||b!==Date.parse(local(Date.parse(state.selection.to)))))clearSelection(false);
    var selectedFilter=state.selection?selectionFilter(state.selection):null;
    var query={recipe:state.recipe,equipments:state.equipments.slice(),useRef:state.useRef,ref:state.ref,equipmentChambers:JSON.parse(JSON.stringify(state.equipmentChambers)),selectionRanges:state.selection?state.selection.ranges.map(function(r){return r.slice();}):[],rangeByWafer:state.selection?Object.assign({},state.selection.rangeByWafer):{}};
    var groups=selectedGroups(query),queryKey=JSON.stringify([cacheId(state.source),a,b,query.recipe,groups,query.useRef,cacheId(query.ref),cacheId(state.selection)]),cohort=state.queryCache.get(queryKey);
    if(cohort){state.queryCache.delete(queryKey);state.queryCache.set(queryKey,cohort);state.cacheStats.queryHits++;}else{
      cohort={current:state.history.filter(function(p){return (selectedFilter?selectedFilter(p):time(p)>=a&&time(p)<=b)&&(!query.recipe||p.recipe===query.recipe)&&groups.some(function(g){return eq(p)===g.equipment&&g.chambers.indexOf(p.chamber)>=0;});}),reference:query.useRef?refPoints(state.history,query.ref).filter(function(p){return !query.recipe||p.recipe===query.recipe;}):[]};
      if(cohort.current.length+cohort.reference.length<=300000){state.queryCache.set(queryKey,cohort);var size=0;state.queryCache.forEach(function(c){size+=c.current.length+c.reference.length;});while(state.queryCache.size>8||size>300000){var oldest=state.queryCache.keys().next().value,old=state.queryCache.get(oldest);size-=old.current.length+old.reference.length;state.queryCache.delete(oldest);}}
    }
    var current=cohort.current,reference=cohort.reference,all=new Map();current.concat(reference).forEach(function(p){all.set(key(p),p);});var cache=state.source._stepTimingRows;
    var needed=Array.from(all.values()),pending=needed.filter(function(p){var k=key(p),row=cache[k];return !row||!completeSummary(row)&&Date.now()>=(state.rowRetryAt.get(k)||0);});
    for(var i=0;i<pending.length;i+=64){
      status('실측 자료 조회 중 '+Math.min(i+64,pending.length)+' / '+pending.length+'매');
      var batch=pending.slice(i,i+64).map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};}),result=await fetchTrendBatch(state.source,state.model,'step-times',batch,signal);
      if(!live())return;if(result.model_id!==state.model)throw Error('모델이 변경되었습니다. 조회를 다시 눌러주세요.');
      (result.wafers||[]).forEach(function(row){var k=JSON.stringify([row.date,row.wid]);cache[k]=row;if(!completeSummary(row))state.rowRetryAt.set(k,Date.now()+10000);else state.rowRetryAt.delete(k);if(state.rowRetryAt.size>1000)state.rowRetryAt.delete(state.rowRetryAt.keys().next().value);});
      if(batch.some(function(p){return !cache[JSON.stringify([p.date,p.wid])];}))throw Error('일부 웨이퍼 응답이 누락되었습니다. 다시 조회하세요.');
    }
    if(!live())return;
    // A request started before REF was cleared must not restore its old comparison.
    if(query.ref&&!state.ref){query.ref=null;reference=[];needed=current;}
    state.from=queryFrom;state.to=queryTo;state.loaded=true;state.display={model:state.model,current:current,reference:reference,from:state.from,to:state.to,recipe:query.recipe,equipments:query.equipments,groups:groups,cache:cache,ref:query.ref,useRef:query.useRef,selectionRanges:query.selectionRanges,rangeByWafer:query.rangeByWafer};
    updateChoices();renderRows();refreshRef();
    var missing=needed.filter(function(p){var r=cache[key(p)];return !r||r.missing;}).length,phasesMissing=needed.filter(function(p){var r=cache[key(p)],v=r&&r.valve_phases;return !v||v.version!==2||v.status!=='ok';}).length;
    status((reusedMetadata?'캐시 재사용 · ':'')+'레시피 '+(query.recipe||'전체')+' · 선택기간 '+current.length+'매 · REF '+reference.length+'매 · 보관 실측 요약 없음 '+missing+'매 · 공정 구간 미확인 '+phasesMissing+'매'+(state.useRef&&state.ref&&!reference.length?' · 선택 레시피와 REF 조건의 현재 모델 자료가 없습니다.':''));
  }catch(e){if(live())status('조회 실패: '+e.message);}finally{if(live()){get('query').disabled=false;state.host.removeAttribute('aria-busy');}}
}
function selectedGroups(display){
  if(display.groups)return display.groups.map(function(g){return Object.assign({},g,{chambers:sortedChambers(g.chambers)});}).filter(function(g){return g.chambers.length;});
  return unique(display.equipments||[]).map(function(e){return {equipment:e,chambers:sortedChambers((display.equipmentChambers||{})[e])};}).filter(function(g){return g.chambers.length;});
}
function rowsFor(display,sensors){
  var groups=selectedGroups(display);if(!groups.length)return [];
  return sensors.map(function(sensor){return {title:groups.map(function(g){return g.equipment+' ('+g.chambers.join(', ')+')';}).join(' → ')+(display.recipe?' · 레시피 '+display.recipe:''),sensor:sensor,segments:groups.flatMap(function(group){return group.chambers.map(function(ch){var refs=display.reference.filter(function(p){return eq(p)===group.equipment&&p.chamber===ch;});return {equipment:group.equipment,label:ch,points:display.current.filter(function(p){return eq(p)===group.equipment&&p.chamber===ch;}),ref:refs,refMissing:display.reference.length>0&&!refs.length};});})};});
}
function prepare(row,display,stat,phases){
  var sets=[];
  row.segments.forEach(function(sg){sets.push({segment:sg,ref:false,points:sg.points});if(display.useRef&&sg.ref.length)sets.push({segment:sg,ref:true,points:sg.ref});});
  var signatures=phases.map(function(phase){var definition=Array.isArray(phase)?phase:state.customPhases.find(function(p){return p.id===phase;})||phase;return JSON.stringify([row.sensor,stat,definition]);});
  sets.forEach(function(set){set.values=new Map();set.points.forEach(function(p){var values={};phases.forEach(function(phase,i){values[phaseId(phase)]=memoPhaseValue(display.cache[key(p)],row.sensor,phase,stat,signatures[i]);});set.values.set(key(p),values);});var sampled=thin(set.points,160),anchors=[];if(!set.ref&&(display.selectionRanges||[]).length>1){var ordered=sortPoints(set.points);selectionRangeRuns(ordered,display.rangeByWafer).forEach(function(run){anchors.push(ordered[run.first],ordered[run.last]);});}set.sample=sortPoints(unique(sampled.points.concat(anchors)));set.thinned=set.sample.length<set.points.length;});
  sets.forEach(function(set){
    if(!set.ref&&(display.selectionRanges||[]).length>1){var samples={};set.sample.forEach(function(p){var n=selectionNumber(p,display);if(!samples[n])samples[n]=[];samples[n].push(p);});set.rangeGroups=rangeSections(Object.assign({},display,{current:set.points})).map(function(part){return {number:part.number,points:part.display.current,sample:samples[part.number]||[]};});}
    else set.rangeGroups=[{number:0,points:set.points,sample:set.sample}];
  });
  return {sets:sets};
}
function yAxisKey(display,sensor,stat){return JSON.stringify([display.model||state.model||'',sensor,stat]);}
function parseYAxisRange(minimum,maximum){
  var a=String(minimum).trim(),b=String(maximum).trim();if(!a&&!b)return null;
  if(!a||!b)throw Error('Y축 최소·최대를 모두 입력하거나 둘 다 비워 주세요.');
  var lo=Number(a),hi=Number(b);if(!isFinite(lo)||!isFinite(hi)||!isFinite(hi-lo)||hi<=lo)throw Error('Y축 최솟값은 최댓값보다 작아야 합니다. 유한한 숫자를 입력해 주세요.');
  return {min:lo,max:hi};
}
function yAxisControls(row){
  var axisKey=yAxisKey(row.display,row.sensor,row.display.stat),range=state.yAxes.get(axisKey),form=document.createElement('form');form.className='fa-controls fa-y-controls';
  form.setAttribute('aria-label',row.sensor+' Y축 범위');
  form.innerHTML='<label>Y축 최소 <input class="fa-y-min" type="number" step="any" placeholder="자동" style="width:100px"></label><label>최대 <input class="fa-y-max" type="number" step="any" placeholder="자동" style="width:100px"></label><button class="btn soft fa-y-apply" type="submit">축 적용</button><button class="btn soft fa-y-reset" type="button">Y축 자동</button><span class="fa-y-status muted" role="status"></span>';
  var a=form.querySelector('.fa-y-min'),b=form.querySelector('.fa-y-max'),message=form.querySelector('.fa-y-status');a.setAttribute('aria-label',row.sensor+' Y축 최솟값');b.setAttribute('aria-label',row.sensor+' Y축 최댓값');
  a.value=range?range.min:'';b.value=range?range.max:'';message.textContent=range?'수동 범위 · 모든 단계·설비·챔버·REF에 공통 적용':'자동 범위 · 센서·통계값별 설정';
  function refresh(){var zoom=!!form.closest('.fa-zoom');renderRows();if(zoom&&state.zoom)state.zoom.axis.querySelector('.fa-y-apply').focus();}
  form.onsubmit=function(event){event.preventDefault();try{if(!a.validity.valid||!b.validity.valid)throw Error('Y축 입력값을 확인해 주세요.');var next=parseYAxisRange(a.value,b.value);if(next)state.yAxes.set(axisKey,next);else state.yAxes.delete(axisKey);refresh();}catch(error){message.textContent=error.message;}};
  form.querySelector('.fa-y-reset').onclick=function(){state.yAxes.delete(axisKey);refresh();};return form;
}
function scrollSync(el){
  function apply(other){var left=state.scrollRatio*Math.max(0,other.scrollWidth-other.clientWidth);if(Math.abs(other.scrollLeft-left)>1)other.scrollLeft=left;other._faSyncLeft=other.scrollLeft;}
  el.addEventListener('scroll',function(){if(!el.isConnected||!el.clientWidth)return;if(el._faSyncLeft!=null&&Math.abs(el.scrollLeft-el._faSyncLeft)<=1)return;var range=el.scrollWidth-el.clientWidth;if(range<=0)return;state.scrollRatio=el.scrollLeft/range;var targets=Array.from(get('rows').querySelectorAll('.fa-chart-scroll'));if(state.zoom)targets.push(state.zoom.scroll);targets.forEach(function(other){if(other!==el)apply(other);});},{passive:true});apply(el);
}
function selectionNumber(p,display){var ranges=display.selectionRanges||[],number=(display.rangeByWafer||{})[selectionKey(p)];if(Number.isInteger(number)&&number>0&&number<=ranges.length)return number;var t=time(p);return ranges.findIndex(function(range){return t>=range[0]&&t<=range[1];})+1;}
function plotRegions(set,left,width){return set.rangeGroups.map(function(group,i,groups){return {number:group.number,points:group.points,sample:group.sample,left:left+i*width/groups.length,width:width/groups.length};});}
function rangeSections(display){
  var ranges=display.selectionRanges||[];
  if(ranges.length<2)return [{number:0,display:display}];
  var buckets=ranges.map(function(){return [];});
  display.current.forEach(function(p){var number=selectionNumber(p,display);if(number>0)buckets[number-1].push(p);});
  return ranges.map(function(range,i){return {number:i+1,display:Object.assign({},display,{current:buckets[i],from:local(range[0]),to:local(range[1])})};});
}
function phaseLimits(prepared,phases){
  var limits={};phases.forEach(function(phase){var lo=Infinity,hi=-Infinity;prepared.sets.forEach(function(set){set.points.forEach(function(p){var value=set.values.get(key(p))[phaseId(phase)];if(value!==null){lo=Math.min(lo,value);hi=Math.max(hi,value);}});});limits[phaseId(phase)]=[lo,hi];});return limits;
}
function renderRows(){
  if(!state.display)return;renderPhaseLegend();if(state.observer)state.observer.disconnect();state.observer=null;
  var host=get('rows');host.innerHTML='';var phases=phaseCatalog().filter(function(p){return state.phases.indexOf(p[0])>=0;}),rows=rowsFor(state.display,state.sensors);
  if(!state.sensors.length||!phases.length||!rows.length){if(state.zoom)state.zoom.close();host.innerHTML='<div class="fa-empty">센서, 단계, 챔버 또는 설비를 하나 이상 선택하세요.</div>';updateChartTypes();renderPhaseLegend();return;}
  var snapshot=Object.assign({},state.display,{stat:state.stat,phases:phases,chartLayout:state.chartLayout,chartType:state.chartType}),active=new Set();
  rows.forEach(function(row){
    row.id=JSON.stringify([row.sensor,0]);active.add(row.id);row.chartTypeKey=chartTypeKey(snapshot,row.sensor,0);row.display=Object.assign({},snapshot,{chartType:rowChartType(snapshot,row.sensor,0)});
    var section=document.createElement('section');section.className='fa-row';section.dataset.sensor=row.sensor;section.dataset.rowId=row.id;section.dataset.chartType=row.display.chartType;var head=document.createElement('div');head.className='fa-row-head';
      var title=document.createElement('b');title.textContent=row.title+' · '+(row.sensor===DURATION?'공정 소요시간 (초)':row.sensor+' (원본 단위)');head.appendChild(title);
      row.note=document.createElement('span');row.note.className='muted';row.note.textContent=row.segments.map(function(sg){return sg.equipment+' · '+sg.label+' '+sg.points.length+'매'+(snapshot.useRef?' / REF '+sg.ref.length+'매':'')+(snapshot.useRef&&sg.refMissing?' (동일 설비·챔버 REF 없음)':'');}).join(' · ');head.appendChild(row.note);
      var zoom=document.createElement('button');zoom.className='btn soft';zoom.textContent='크게 보기 · 이미지 저장';zoom.style.marginLeft='auto';zoom.onclick=function(){drawRow(row);zoomRow(row);};head.appendChild(zoom);head.appendChild(chartTypeToggle(row,'fa-row-type-toggle'));section.appendChild(head);section.appendChild(yAxisControls(row));
      var plot=document.createElement('div');plot.className='fa-chart-scroll';plot.textContent='실측 통계 준비 중…';section.appendChild(plot);row.plot=plot;plot._faRow=row;host.appendChild(section);
      if(!state.observer&&window.IntersectionObserver)state.observer=new IntersectionObserver(function(entries){entries.forEach(function(entry){if(entry.isIntersecting)drawRow(entry.target._faRow);});},{rootMargin:'300px'});
      if(state.observer)state.observer.observe(plot);else drawRow(row);
      if(state.zoom&&state.zoom.rowId===row.id){drawRow(row);state.zoom.update(row);}
  });
  if(state.zoom&&!active.has(state.zoom.rowId))state.zoom.close();updateChartTypes();renderPhaseLegend();
}
// Allocate the full selected phase/chamber/REF layout inside the viewport.
function chartGeometry(available,phaseCount,sets,mode){
  var g={axis:58,chamber:300,phaseGap:26,setGap:18,refGap:12,equipmentGap:26,end:12};
  var weights=sets.map(function(set){var source=set.ref?sets.find(function(other){return !other.ref&&other.segment===set.segment;}):null;return 1/Math.max(1,source&&source.rangeGroups?source.rangeGroups.length:1);}),columns=weights.reduce(function(total,weight){return total+weight;},0);
  function spacing(){var n=g.axis;sets.forEach(function(set,i){if(i)n+=set.ref?g.refGap:g.setGap;if(i&&set.segment.equipment!==sets[i-1].segment.equipment)n+=g.equipmentGap;});return n;}
  function overhead(){return phaseCount*spacing()+(phaseCount-1)*g.phaseGap+g.end;}
  if(mode==='overview'){
    var scale=Math.min(1,available*.4/Math.max(1,overhead()));['axis','phaseGap','setGap','refGap','equipmentGap','end'].forEach(function(k){g[k]*=scale;});
    g.chamber=(available-overhead())/Math.max(1,phaseCount*columns);
  }else if(mode!=='detail')g.chamber=Math.max(300,(available-overhead())/Math.max(1,phaseCount*sets.length));
  // REF occupies one selected interval in every layout, including overview and zoom.
  g.widths=weights.map(function(weight){return g.chamber*weight;});
  g.width=overhead()+phaseCount*g.widths.reduce(function(total,width){return total+width;},0);return g;
}
function compactText(text,width){var count=Math.max(1,Math.floor(width/6));return text.length>count?text.slice(0,Math.max(0,count-1))+'…':text;}
function drawRow(row){
  if(row.drawn||!row.plot.isConnected)return;row.drawn=true;
  var d=row.display,prepared=prepare(row,d,d.stat,d.phases),cache=d.cache,H=400,T=68,B=60,svg='',x=0,points=new Map(),boxThinned=false;row.pointMap=points;
  var available=row.plot.clientWidth||Math.max(320,state.host.querySelector('.fa-workspace').clientWidth-22),geometry=chartGeometry(available,d.phases.length,prepared.sets,d.chartLayout),AX=geometry.axis,GAP=geometry.phaseGap;
  var overview=d.chartLayout==='overview',setGap=geometry.setGap,refGap=geometry.refGap,equipmentGap=geometry.equipmentGap;
  var limits=phaseLimits(prepared,d.phases);
  d.phases.forEach(function(phase,pi){
    var phaseKey=phase[0],lo=limits[phaseKey][0],hi=limits[phaseKey][1];
    if(!isFinite(lo)){lo=0;hi=1;}var padding=(hi-lo)*.08||Math.max(Math.abs(lo)*.05,1);lo-=padding;hi+=padding;
    var manual=state.yAxes.get(yAxisKey(d,row.sensor,d.stat));if(manual){lo=manual.min;hi=manual.max;}
    function y(v){return T+(1-(v-lo)/(hi-lo))*(H-T-B);}
    if(pi){svg+='<line x1="'+(x+GAP/2)+'" x2="'+(x+GAP/2)+'" y1="4" y2="'+(H-8)+'" stroke="var(--line,#ccc)"/>';x+=GAP;}
    svg+='<g class="fa-stage" data-phase="'+phaseKey+'" data-y-min="'+lo+'" data-y-max="'+hi+'">';
    var axis=x;for(var tick=0;tick<=4;tick++){var v=lo+(hi-lo)*tick/4,label=number(v);svg+='<text x="'+(axis+AX-5)+'" y="'+(y(v)+4)+'" font-size="11" text-anchor="end"'+(overview&&label.length*6>AX-6?' textLength="'+Math.max(1,AX-6)+'" lengthAdjust="spacingAndGlyphs"':'')+' fill="var(--txt-dim,#64748b)"><title>'+esc(label)+'</title>'+esc(label)+'</text>'; }
    x+=AX;var phaseStart=x,lastEquipment=null;
    prepared.sets.forEach(function(set,si){
      if(si)x+=set.ref?refGap:setGap;var left=x,width=geometry.widths[si],patterns=unique(set.points.map(function(p){return stepRange(positiveSteps(cache[key(p)],phase));})),rangeText=patterns.join(' / ')||'스텝 구간 없음',rangeLabel=rangeText;
      if(set.segment.equipment!==lastEquipment){
        if(lastEquipment!==null){svg+='</g>';left+=equipmentGap;x=left;svg+='<line class="fa-equipment-break" x1="'+(left-equipmentGap/2)+'" x2="'+(left-equipmentGap/2)+'" y1="25" y2="'+(H-B)+'" stroke="var(--txt-dim,#94a3b8)" stroke-dasharray="5 4"/>';}
        lastEquipment=set.segment.equipment;
        var equipmentWidth=width;for(var ei=si+1;ei<prepared.sets.length&&prepared.sets[ei].segment.equipment===lastEquipment;ei++)equipmentWidth+=geometry.widths[ei]+(prepared.sets[ei].ref?refGap:setGap);
        var nameWidth=Math.max(1,equipmentWidth-8),fitName=overview&&lastEquipment.length*8>nameWidth;
        svg+='<g class="fa-equipment-block" data-equipment="'+esc(lastEquipment)+'"><text class="fa-equipment-label" x="'+(left+4)+'" y="34" font-size="12" font-weight="700"'+(fitName?' textLength="'+nameWidth+'" lengthAdjust="spacingAndGlyphs"':'')+' fill="var(--txt-dim,#64748b)"><title>'+esc(lastEquipment)+'</title>'+esc(lastEquipment)+'</text>';
      }
      svg+='<g class="fa-chamber-segment" data-equipment="'+esc(set.segment.equipment)+'" data-chamber="'+esc(set.segment.label)+'" data-reference="'+set.ref+'">';
      svg+='<rect x="'+left+'" y="'+T+'" width="'+width+'" height="'+(H-T-B)+'" fill="'+(set.ref?'var(--panel-2,#eaf0ff)':'transparent')+'"'+(set.ref?' stroke="'+chamberColor(set.segment.label)+'" stroke-dasharray="4 3"':'')+'/>';
      svg+='<text x="'+(left+4)+'" y="55" font-size="11" font-weight="600" fill="'+chamberColor(set.segment.label)+'">'+(overview?'<title>'+esc(set.segment.label+(set.ref?' REF':''))+'</title>':'')+esc(overview?compactText(set.segment.label+(set.ref?' REF':''),width-8):set.segment.label+(set.ref?' REF':''))+'</text>';
      svg+='<text class="fa-step-range" x="'+(left+width/2)+'" y="'+(H-B+17)+'" font-size="11" text-anchor="middle" fill="var(--txt-dim,#64748b)"><title>'+esc(rangeText)+'</title>'+esc(overview?compactText(rangeLabel,width-8):rangeLabel.length>37?rangeLabel.slice(0,34)+'…':rangeLabel)+'</text>';
      if(d.chartType!=='box'&&!overview&&(set.ref||(d.selectionRanges||[]).length<=1))svg+='<text x="'+(left+width/2)+'" y="'+(H-B+33)+'" font-size="10" text-anchor="middle" fill="var(--txt-dim,#64748b)">종료시간 순 →</text>';
      for(var t=0;t<=4;t++){var val=lo+(hi-lo)*t/4;svg+='<line x1="'+left+'" x2="'+(left+width)+'" y1="'+y(val)+'" y2="'+y(val)+'" stroke="var(--line,#e2e8f0)"/>';}
      var clip='faYClip'+(++state.clipSeq);svg+='<defs><clipPath id="'+clip+'" clipPathUnits="userSpaceOnUse"><rect x="'+left+'" y="'+T+'" width="'+width+'" height="'+(H-T-B)+'"/></clipPath></defs><g class="fa-plot-points" clip-path="url(#'+clip+')">';
      var pointPad=Math.min(6,width*.1),radius=3.5;
      if(overview)radius=Math.min(radius,width*.35);
      pointPad=overview?Math.min(width*.45,Math.max(pointPad,radius+2)):Math.max(pointPad,radius+2);
      var regions=plotRegions(set,left,width),positions=new Map();
      regions.forEach(function(region,i){var padding=Math.min(region.width*.45,Math.max(pointPad,Math.min(radius,region.width*.35)));region.sample.forEach(function(p,j){positions.set(key(p),region.left+padding+(region.sample.length>1?j/(region.sample.length-1):.5)*(region.width-2*padding));});
        if(region.number){svg+='<rect class="fa-selection-region" data-selection-range="'+region.number+'" data-count="'+region.points.length+'" x="'+region.left+'" y="'+T+'" width="'+region.width+'" height="'+(H-T-B)+'" fill="#64748b" fill-opacity="'+(i%2?0.11:0.04)+'" pointer-events="none"/>';}
      });
      function pointX(i){return positions.get(key(set.sample[i]));}
      var drawn=0;
      if(d.chartType==='box'){
        regions.forEach(function(region){
        var summary=boxSummary(region.points.map(function(p){return set.values.get(key(p))[phaseKey];}));
        if(summary){
          drawn+=summary.count;var center=region.left+region.width/2,boxWidth=Math.min(68,region.width*.45),cap=boxWidth*.65,color=chamberColor(set.segment.label),opacity=set.ref?0.35:0.65;
          var description=(region.number?'선택 구간 '+region.number+' · ':'')+(set.ref?'REF · ':'')+set.segment.equipment+' · '+set.segment.label+' · '+phase[1]+' · '+summary.count+'매\n25% '+number(summary.q1)+' · 중앙값 '+number(summary.median)+' · 75% '+number(summary.q3)+'\n수염 '+number(summary.lower)+' ~ '+number(summary.upper)+' · 전체 값 '+number(summary.min)+' ~ '+number(summary.max)+' · 수염 밖 '+summary.outsideCount+'매';
          svg+='<g class="fa-boxplot" data-chamber="'+esc(set.segment.label)+'" data-reference="'+set.ref+'" '+(region.number?'data-selection-range="'+region.number+'" ':'')+'data-count="'+summary.count+'" data-q1="'+summary.q1+'" data-median="'+summary.median+'" data-q3="'+summary.q3+'" data-min="'+summary.min+'" data-max="'+summary.max+'" data-lower="'+summary.lower+'" data-upper="'+summary.upper+'" data-outside-count="'+summary.outsideCount+'"><title>'+esc(description)+'</title>';
          svg+='<line class="fa-box-whisker" x1="'+center+'" x2="'+center+'" y1="'+y(summary.lower)+'" y2="'+y(summary.upper)+'" stroke="'+color+'" stroke-width="2"/>';
          [summary.lower,summary.upper].forEach(function(value){svg+='<line class="fa-box-cap" x1="'+(center-cap/2)+'" x2="'+(center+cap/2)+'" y1="'+y(value)+'" y2="'+y(value)+'" stroke="'+color+'" stroke-width="2"/>';});
          svg+='<rect class="fa-box-body" x="'+(center-boxWidth/2)+'" y="'+y(summary.q3)+'" width="'+boxWidth+'" height="'+Math.max(0,y(summary.q1)-y(summary.q3))+'" fill="'+color+'" fill-opacity="'+opacity+'" stroke="'+color+'" stroke-width="2"/><line class="fa-box-median" x1="'+(center-boxWidth/2)+'" x2="'+(center+boxWidth/2)+'" y1="'+y(summary.median)+'" y2="'+y(summary.median)+'" stroke="var(--txt,#0f172a)" stroke-width="2.5"/></g>';
          var outside=region.points.filter(function(p){var value=set.values.get(key(p))[phaseKey];return value!==null&&(value<summary.lower||value>summary.upper);}),displayOutside=thin(outside,160);boxThinned=boxThinned||displayOutside.thinned;
          displayOutside.points.forEach(function(p,i){var k=key(p),value=set.values.get(k)[phaseKey],xx=center+((i%7)-3)*Math.min(3,region.width*.025);points.set(k,p);var tip=(region.number?'선택 구간 '+region.number+' · ':'')+(set.ref?'REF · ':'')+eq(p)+' · '+p.chamber+' · '+p.wafer_id+'\n'+phase[1]+' · '+number(value)+' · 수염 밖 개별값 · 클릭하면 이상 분석';svg+='<g data-fa-wafer="'+esc(k)+'" tabindex="0" role="button" aria-label="'+esc(tip)+'" style="cursor:pointer"><circle class="fa-box-outside" data-chamber="'+esc(p.chamber||'미상')+'" data-reference="'+set.ref+'" '+(region.number?'data-selection-range="'+region.number+'" ':'')+'data-value="'+value+'" cx="'+xx+'" cy="'+y(value)+'" r="'+Math.min(3.5,region.width*.15)+'" fill="'+chamberColor(p.chamber)+'" fill-opacity="'+(set.ref?0.45:0.8)+'"/><title>'+esc(tip)+'</title></g>';});
        }
        });
      }else set.sample.forEach(function(p,i){
        var v=set.values.get(key(p))[phaseKey];if(v===null)return;drawn++;
        var cx=pointX(i),cy=y(v),k=key(p);points.set(k,p);
        var selectedRange=!set.ref&&selectionNumber(p,d);
        var tip=(selectedRange?'선택 구간 '+selectedRange+' · ':'')+(set.ref?'REF · ':'')+eq(p)+' · '+p.chamber+' · '+p.wafer_id+'\n종료 '+stamp(p)+' · 레시피 '+(p.recipe||'')+'\n'+phase[1]+' · '+stepRange(positiveSteps(cache[key(p)],phase))+'\n'+(row.sensor===DURATION?'공정 소요시간 합계(초)':row.sensor+' 공정 '+STATS.find(function(s){return s[0]===d.stat;})[1])+': '+number(v)+' · 클릭하면 이상 분석';
        svg+='<g data-fa-wafer="'+esc(k)+'" tabindex="0" role="button" aria-label="'+esc(tip)+'" style="cursor:pointer"><circle class="fa-point" data-chamber="'+esc(p.chamber||'미상')+'" data-reference="'+set.ref+'"'+(selectedRange?' data-selection-range="'+selectedRange+'"':'')+' data-phase="'+phaseKey+'" data-value="'+v+'" cx="'+cx+'" cy="'+cy+'" r="'+Math.min(radius,width/regions.length*.35)+'" fill="'+chamberColor(p.chamber)+'" fill-opacity="'+(set.ref?0.45:0.7)+'"/><title>'+esc(tip)+'</title></g>';
      });
      svg+='</g>';
      if(!set.ref&&regions.length>1){
        regions.forEach(function(region,i){var number=region.number,range=d.selectionRanges[number-1],label='구간 '+number+' · '+region.points.length+'매',tip='선택 구간 '+number+' · '+local(range[0]).replace('T',' ')+' ~ '+local(range[1]).replace('T',' ')+' · '+region.points.length+'매';
          if(i)svg+='<line class="fa-selection-range-break" data-from-range="'+regions[i-1].number+'" data-to-range="'+number+'" x1="'+region.left+'" x2="'+region.left+'" y1="'+T+'" y2="'+(H-B)+'" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 4" vector-effect="non-scaling-stroke" pointer-events="none"/>';
          svg+='<text class="fa-selection-range-label" data-selection-range="'+number+'" x="'+(region.left+region.width/2)+'" y="'+(H-B+33)+'" text-anchor="middle" font-size="10" fill="var(--txt-dim,#64748b)"><title>'+esc(tip)+'</title>'+esc(region.width<65?String(number):label)+'</text>';
          if(!overview&&!region.points.some(function(p){return set.values.get(key(p))[phaseKey]!==null;}))svg+='<text class="fa-region-empty" data-selection-range="'+number+'" x="'+(region.left+region.width/2)+'" y="140" text-anchor="middle" font-size="11" fill="var(--txt-dim,#64748b)">실측 자료 없음</text>';
        });
      }else if(!overview&&!drawn)svg+='<text x="'+(left+width/2)+'" y="140" text-anchor="middle" font-size="12" fill="var(--txt-dim,#64748b)">공정 실측 자료 없음</text>';
      svg+='</g>';x=left+width;
    });
    if(lastEquipment!==null)svg+='</g>';
    svg+='<text class="fa-phase-label" data-phase="'+esc(phaseKey)+'" x="'+phaseStart+'" y="15" font-size="13" font-weight="700" fill="'+phase[2]+'">'+(overview?'<title>'+esc(phase[1])+' · 공정 공통 Y축</title>':'')+esc(overview?compactText(phase[1],available/d.phases.length-AX-8):phase[1]+' · 공정 공통 Y축')+'</text></g>';
  });
  var width=x+geometry.end;svg+='<text x="4" y="'+(H-5)+'" font-size="11" fill="var(--txt-dim,#64748b)">선택기간 '+esc(d.from.replace('T',' ')+' ~ '+d.to.replace('T',' '))+(d.useRef&&d.ref?' · REF '+esc(d.ref.from.replace('T',' ')+' ~ '+d.ref.to.replace('T',' ')):'')+'</text>';
  row.plot.style.overflowX=overview?'hidden':'auto';
  row.plot.innerHTML='<svg xmlns="http://www.w3.org/2000/svg" class="fa-svg" role="img" aria-label="'+esc(row.title+' '+row.sensor+(d.chartType==='box'?' 공정별 박스플롯':' 공정별 산점도'))+'" width="'+width+'" height="'+H+'" viewBox="0 0 '+width+' '+H+'" style="display:block;max-width:none">'+svg+'</svg>';
  if(d.chartType==='box'){row.note.textContent+=' · 전체 유효 웨이퍼로 분포 계산'+(boxThinned?' · 수염 밖 점 160매 균등 표시':'');}
  else if(prepared.sets.some(function(set){return set.thinned;}))row.note.textContent+=' · 160매 균등 표시'+((d.selectionRanges||[]).length>1?' + 선택구간 경계 웨이퍼':'');
  function open(event){var point=event.target.closest('[data-fa-wafer]');if(!point)return;var p=row.pointMap.get(point.getAttribute('data-fa-wafer'));if(p)openWaferInDetail(encodeURIComponent(p.wafer_id),p.date||stamp(p).slice(0,10),false);}
  row.plot.addEventListener('click',open);row.plot.addEventListener('keydown',function(event){if(event.key==='Enter'||event.key===' '){event.preventDefault();open(event);}});scrollSync(row.plot);
}
function imageSVG(svg){
  var clone=svg.cloneNode(true),src=svg.querySelectorAll('*'),dst=clone.querySelectorAll('*');
  src.forEach(function(node,i){var style=getComputedStyle(node),copy=dst[i];['fill','stroke','opacity','fill-opacity','stroke-width','font-size','font-weight','font-family'].forEach(function(k){var v=style.getPropertyValue(k);if(v)copy.setAttribute(k,v);});copy.removeAttribute('style');copy.removeAttribute('class');copy.removeAttribute('tabindex');copy.removeAttribute('role');});
  var rect=document.createElementNS('http://www.w3.org/2000/svg','rect');rect.setAttribute('width',svg.getAttribute('width'));rect.setAttribute('height',svg.getAttribute('height'));rect.setAttribute('fill',getComputedStyle(state.host).getPropertyValue('--panel').trim()||'#fff');clone.insertBefore(rect,clone.firstChild);clone.setAttribute('xmlns','http://www.w3.org/2000/svg');return new XMLSerializer().serializeToString(clone);
}
function download(row){
  var svg=row.plot.querySelector('svg'),W=Number(svg.getAttribute('width')),H=Number(svg.getAttribute('height')),source=imageSVG(svg),url=URL.createObjectURL(new Blob([source],{type:'image/svg+xml;charset=utf-8'})),img=new Image();
  function save(href,ext){var link=document.createElement('a');link.href=href;link.download=('full_analysis_'+row.title+'_'+row.sensor).replace(/[<>:"/\\|?*\x00-\x1f]/g,'_').slice(0,120)+'.'+ext;document.body.appendChild(link);link.click();link.remove();}
  img.onload=function(){try{var scale=Math.min(3.2,32000/W,32000/H,Math.sqrt(32000000/(W*H))),canvas=document.createElement('canvas');canvas.width=Math.max(1,Math.floor(W*scale));canvas.height=Math.max(1,Math.floor(H*scale));var ctx=canvas.getContext('2d');ctx.drawImage(img,0,0,canvas.width,canvas.height);var png=canvas.toDataURL('image/png');if(png==='data:,')throw Error('canvas');save(png,'png');}catch(e){save(url,'svg');}setTimeout(function(){URL.revokeObjectURL(url);},1000);};img.onerror=function(){save(url,'svg');setTimeout(function(){URL.revokeObjectURL(url);},1000);};img.src=url;
}
function zoomRow(row){
  if(state.zoom)state.zoom.close();
  var prior=document.activeElement,overflow=document.documentElement.style.overflow,dialog=document.createElement('div');dialog.className='fa-zoom';dialog.setAttribute('role','dialog');dialog.setAttribute('aria-modal','true');dialog.style.cssText='position:fixed;inset:16px;z-index:22000;display:flex;flex-direction:column;gap:10px;background:var(--panel,#fff);color:var(--txt);padding:16px;border:1px solid var(--line);border-radius:12px';
  var header=document.createElement('div');header.className='fa-controls';var title=document.createElement('strong');header.appendChild(title);var save=document.createElement('button');save.className='btn primary fa-save-image';save.textContent='이미지 저장 (PNG)';save.onclick=function(){download(row);};header.appendChild(save);var close=document.createElement('button');close.className='btn soft';close.textContent='닫기 (Esc)';header.appendChild(close);dialog.appendChild(header);
  var typeHost=document.createElement('span');typeHost.className='fa-zoom-type';header.appendChild(typeHost);
  var axis=document.createElement('div');axis.className='fa-zoom-axis';dialog.appendChild(axis);
  var body=document.createElement('div');body.className='fa-zoom-scroll';body.style.cssText='overflow:auto;flex:1;min-height:0';dialog.appendChild(body);document.body.appendChild(dialog);document.documentElement.style.overflow='hidden';
  var view={sensor:row.sensor,rowId:row.id,scroll:body,axis:axis,typeHost:typeHost,close:end,update:function(next){row=next;typeHost.replaceChildren(chartTypeToggle(row,'fa-zoom-type-toggle'));axis.replaceChildren(yAxisControls(row));title.textContent=row.title+' · '+row.sensor;dialog.setAttribute('aria-label',row.title+' 확대');var clone=row.plot.querySelector('svg').cloneNode(true);clone.style.width=row.display.chartLayout==='overview'?'100%':Math.round(Number(clone.getAttribute('width'))*1.6)+'px';clone.style.height='auto';body.replaceChildren(clone);body.scrollLeft=state.scrollRatio*Math.max(0,body.scrollWidth-body.clientWidth);body._faSyncLeft=body.scrollLeft;}};
  function end(){if(state.zoom!==view)return;state.zoom=null;dialog.remove();document.documentElement.style.overflow=overflow;if(prior&&prior.isConnected)prior.focus({preventScroll:true});}
  state.zoom=view;view.update(row);scrollSync(body);
  close.onclick=end;dialog.addEventListener('keydown',function(e){if(e.key==='Escape'){e.preventDefault();end();}if(e.key==='Tab'){var items=Array.from(dialog.querySelectorAll('button:not([disabled]),input:not([disabled])')).filter(function(el){return el.getClientRects().length;}),first=items[0],last=items[items.length-1];if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}});save.focus();
}
function editRef(){
  var node=get('ref-editor');if(!node.hidden){node.hidden=true;return;}node.hidden=false;
  var r=state.ref,defaultEq=r&&r.groups.length?r.groups[0].equipment:(state.equipments[0]||unique(state.history.map(eq)).sort()[0]||''),from=Date.parse(get('from').value),to=Date.parse(get('to').value),len=to-from,selected=r&&r.groups.length?r.groups[0].chambers.slice():((state.equipmentChambers[defaultEq]||[]).length?state.equipmentChambers[defaultEq].slice():null);
  node.innerHTML='<b>REF 직접 설정</b> <span class="muted">레시피: '+esc(state.recipe||'전체')+'</span><div class="fa-controls"><label>설비 <select class="fa-r-equipment"></select></label><label>시작 <input class="fa-r-from" type="datetime-local" step="1" required></label><label>종료 <input class="fa-r-to" type="datetime-local" step="1" required></label></div><div class="fa-ref-chambers"></div><div class="fa-controls"><button class="btn soft fa-r-previous">선택기간 바로 전 (같은 길이)</button><button class="btn soft fa-r-day">하루 전 같은 시간대</button><button class="btn soft fa-r-week">일주일 전 같은 시간대</button><button class="btn primary fa-r-save">REF로 저장</button><span class="fa-r-status" role="status"></span></div>';
  var select=node.querySelector('.fa-r-equipment'),a=node.querySelector('.fa-r-from'),b=node.querySelector('.fa-r-to');unique(state.history.map(eq)).sort().forEach(function(name){var o=document.createElement('option');o.value=name;o.textContent=name;select.appendChild(o);});select.value=defaultEq;
  a.value=r?local(Date.parse(r.from)):local(from-len);b.value=r?local(Date.parse(r.to)):local(from);
  function chambers(){var values=sortedChambers(state.history.filter(function(p){return eq(p)===select.value;}).map(function(p){return p.chamber;}));if(selected===null||(selected.length&&selected.every(function(c){return values.indexOf(c)<0;})))selected=values.slice();choices(node.querySelector('.fa-ref-chambers'),values.map(function(c){return {value:c,label:c};}),selected,function(v){selected=v;chambers();});}
  select.onchange=function(){selected=null;chambers();};chambers();
  [['previous',from-len,from],['day',from-86400000,to-86400000],['week',from-604800000,to-604800000]].forEach(function(v){node.querySelector('.fa-r-'+v[0]).onclick=function(){a.value=local(v[1]);b.value=local(v[2]);};});
  node.querySelector('.fa-r-save').onclick=function(){
    var start=Date.parse(a.value),end=Date.parse(b.value),message=node.querySelector('.fa-r-status');if(!a.validity.valid||!b.validity.valid||!isFinite(start)||!isFinite(end)||start>end||!selected.length){message.textContent='기간과 챔버를 올바르게 선택하세요.';return;}
    var proposed={from:a.value,to:b.value,groups:[{equipment:select.value,chambers:selected.slice()}],recipes:state.recipe?[state.recipe]:[]};if(!refPoints(state.history,proposed).length){message.textContent='이 조건의 현재 모델 웨이퍼가 없습니다.';return;}saveRef(proposed,state.model);node.hidden=true;
  };
}
async function init(){await prepareCustomPhases();if(state.host){refreshRef();return runQuery(true);}mount();await runQuery(true);}
w.FullAnalysis={init:init,saveRef:saveRef,clearRef:clearRef,getRef:function(){return state.ref;},setSelection:setSelection,clearSelection:clearSelection,utils:{selectionFilter:selectionFilter,selectionNumber:selectionNumber,plotRegions:plotRegions,clearAnalysisCache:clearAnalysisCache,chartTypeKey:chartTypeKey,rowChartType:rowChartType,boxSummary:boxSummary,rangeSections:rangeSections,phaseLimits:phaseLimits,restoreFavorites:restoreFavorites,isFavorite:isFavorite,sortedChambers:sortedChambers,normalizeSelectionRanges:normalizeSelectionRanges,selectionRangeRuns:selectionRangeRuns,chartGeometry:chartGeometry,yAxisKey:yAxisKey,parseYAxisRange:parseYAxisRange,restoreCustomPhases:restoreCustomPhases,selectionKey:selectionKey,validCustomPhase:validCustomPhase,phaseCatalog:phaseCatalog,positiveSteps:positiveSteps,value:value,phaseValue:phaseValue,stepRange:stepRange,thin:thin,refPoints:refPoints,rowsFor:rowsFor,selectedGroups:selectedGroups,prepare:prepare},state:state};
})(window);
