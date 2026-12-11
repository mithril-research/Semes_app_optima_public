(function(){
'use strict';
var enabled=!window.SEMES_OFFLINE_EXPORT,known=null,loaded=new Map(),ids=new Map(),queues=new Map(),restoring=new Set(),timer=null,dataTimer=null,serial=0,barrier=Promise.resolve(),dataWrites=new Map();
var prefix='optima.overview.layout.v1.',lastKey='optima.overview.last.v1';
function active(){return typeof overviewEquipment==='function'?overviewEquipment():'';}
function endpoint(id,suffix){return '/api/overview/sessions/'+encodeURIComponent(id)+(suffix||'');}
function clean(value){return JSON.parse(JSON.stringify(value));}
function fail(error){if(typeof overviewScoreStatus==='function')overviewScoreStatus('조회 화면 저장 실패: '+error.message);}
function enqueue(id,fn){var task=Promise.all([(queues.get(id)||Promise.resolve()).catch(function(){}),barrier.catch(function(){})]).then(fn);queues.set(id,task);task.catch(fail);return task;}
async function request(url,method,body,signal){var response=await fetch(url,{method:method||'GET',headers:{'Content-Type':'application/json'},body:body?(typeof body==='string'?body:JSON.stringify(body)):undefined,signal:signal});if(!response.ok)throw Error('저장 서버 응답 '+response.status);return response.json();}
function stateOf(saved){
 var state={};['range','scale','recipe','start','end','monthMode','monthDay','chambers','recipes','optionsReady','optionsKey','ready','query','painted','auto','periodInvalid','rule','bands','bandView','controls','lastDrill','position'].forEach(function(key){state[key]=saved[key];});
 var sensor=saved.sensorState||{},selected={};['model','original','selection','ymax','steps','calcSensors','calculationControlsOpen','catalog','missingReasonsOpen','collapsedTrends'].forEach(function(key){if(sensor[key]!==undefined)selected[key]=sensor[key];});state.sensorState=selected;
 return state;
}
function plotData(value){
 if(!value)return null;var data={};['model_id','points','rule','types','recipes','n_na','na_reason','score_basis','auxiliary_version','_stepKey','_stepMissing','_stepReason','_chamberVisibility','_stepSensorScores','_sensorMaxSelection'].forEach(function(key){if(value[key]!==undefined)data[key]=value[key];});return data;
}
function graphOf(saved){
 var box=saved.drill.querySelector('#drillTrendChart'),panels={};
 Object.keys(box._modelPanels||{}).forEach(function(mode){var entry=box._modelPanels[mode],chart=entry.chart,panel=chart.closest('.scatter-model-panel'),selection=chart._curationRangeSelection;
  panels[mode]={open:panel?panel.open:entry.open,opts:chart._opts||{},expanded:chart._scatterExpanded,rawTCN:chart._rawTCN,selection:selection?{membership:selection.membership,ranges:selection.ranges,referenceRange:selection.referenceRange,referencePeriod:selection.referencePeriod,pickMode:selection.pickMode}:null};
 });
 return {open:saved.drill.classList.contains('open'),title:saved.drill.querySelector('#drillTitle').textContent,stats:saved.drill.querySelector('#drillStats').textContent,opts:box._opts||{},shared:box._sharedScatter||{},expanded:box._scatterExpanded,panels:panels};
}
function layoutOf(saved){return clean({state:stateOf(saved),graph:graphOf(saved)});}
function valid(saved){return !!(saved&&saved.ready&&saved.result);}
function localLayout(id,payload){try{localStorage.setItem(prefix+id,JSON.stringify(payload));}catch(error){/* Server persistence still works if browser storage is unavailable. */}}
function enqueueData(id,body){
 var current=dataWrites.get(id);if(current){current.pending=body;return current.promise;}
 var job={pending:body,promise:null};dataWrites.set(id,job);
 job.promise=enqueue(id,async function(){while(job.pending){var next=job.pending;job.pending=null;await request(endpoint(id),'PUT',next);}}).finally(function(){if(dataWrites.get(id)===job)dataWrites.delete(id);job.pending=null;});
 return job.promise;
}
function saveData(id,saved){
 if(!enabled||!id||restoring.has(id))return Promise.resolve();saved=saved||captureOverviewEquipment();if(!valid(saved))return Promise.resolve();
 var key=Date.now().toString(36)+'-'+(++serial)+'-'+Math.random().toString(36).slice(2),box=saved.drill.querySelector('#drillTrendChart');
 var payload={schema_version:1,data_id:key,layout:layoutOf(saved),data:{overview:saved.result,dispersion:saved.dispersion,scatter:plotData(box._data),scatterSource:plotData(box._data&&box._data._stepSource)}};
 ids.set(id,key);if(known)known.add(id);localLayout(id,{schema_version:1,data_id:key,layout:payload.layout});
 return enqueueData(id,JSON.stringify(payload));
}
function scheduleData(){if(!enabled||restoring.has(active()))return;clearTimeout(dataTimer);dataTimer=setTimeout(function(){dataTimer=null;saveData(active()).catch(function(){});},180);}
function saveLayout(beacon){
 var id=active();if(!enabled||!id||restoring.has(id)||!ids.has(id))return;
 var saved=captureOverviewEquipment();if(!valid(saved))return;
 var payload={schema_version:1,data_id:ids.get(id),layout:layoutOf(saved)};localLayout(id,payload);
 if(beacon&&navigator.sendBeacon){try{navigator.sendBeacon(endpoint(id,'/layout'),new Blob([JSON.stringify(payload)],{type:'application/json'}));}catch(error){}return;}
 enqueue(id,function(){return request(endpoint(id,'/layout'),'POST',payload);});
}
function scheduleLayout(){if(!enabled||restoring.has(active()))return;clearTimeout(timer);timer=setTimeout(function(){timer=null;saveLayout(false);},250);}
async function startup(){
 if(!enabled)return '';try{var meta=await request('/api/overview/sessions');known=new Set(meta.equipment_ids||[]);var previous='';try{previous=localStorage.getItem(lastKey)||'';}catch(error){}return known.has(previous)?previous:meta.last_equipment||'';}catch(error){return '';}
}
function decode(payload){
 var layout=payload.layout,state=layout.state,data=payload.data;if(!state||!data||!data.overview||!state.ready)return null;
 var saved=Object.assign({},state,{start:state.start?new Date(state.start):null,end:state.end?new Date(state.end):null,result:data.overview,dispersion:data.dispersion||null,drill:OVERVIEW_DRILL_TEMPLATE.cloneNode(true)});
 return saved;
}
async function load(id,accept,signal){
 if(!enabled||!id||OVERVIEW_EQUIPMENT_VIEWS.has(id)||known&&!known.has(id))return;
 if(queues.has(id))await queues.get(id).catch(function(){});
 if(signal&&signal.aborted||accept&&!accept())return;
 try{
  var payload=await request(endpoint(id),undefined,undefined,signal);if(payload.schema!==1||accept&&!accept())return;
  try{var local=JSON.parse(localStorage.getItem(prefix+id));if(local&&local.data_id===payload.data_id)payload.layout=local.layout;}catch(error){}
  var saved=decode(payload);if(!saved)return;
  restoring.add(id);ids.set(id,payload.data_id);loaded.set(id,payload);OVERVIEW_EQUIPMENT_VIEWS.set(id,saved);
 }catch(error){/* Missing/corrupt snapshots never force a fresh data query. */}
}
async function hydrate(id){
 var payload=loaded.get(id);if(!payload)return;loaded.delete(id);
 try{
  var view=payload.layout.graph||{},source=payload.data.scatter,box=document.getElementById('drillTrendChart');
  if(view.open&&source){
   source._savedView=true;if(payload.data.scatterSource){source._stepSource=payload.data.scatterSource;source._stepSource._savedView=true;}box._sharedScatter=view.shared||{};box._scatterExpanded=view.expanded;box._modelPanels={};
   Object.keys(view.panels||{}).forEach(function(mode){var saved=view.panels[mode],chart=document.createElement('div');chart.className='scatter-mode-content';chart._modelChart=true;chart._scoreMode=mode;chart._opts=saved.opts||{};chart._scatterExpanded=saved.expanded;chart._rawTCN=saved.rawTCN;
    if(saved.selection)chart._curationRangeSelection=Object.assign({},saved.selection,{source:source._stepSource||source,previewRequested:false,previewMode:null});
    box._modelPanels[mode]={open:saved.open,chart:chart};
   });
   var drill=document.getElementById('drill');drill.classList.add('open');document.getElementById('drillTitle').textContent=view.title||'';document.getElementById('drillStats').textContent=view.stats||'';
   drawScatter(box,source,view.opts||{});window._lastDrill=payload.layout.state.lastDrill;
   await new Promise(function(resolve){requestAnimationFrame(function(){requestAnimationFrame(resolve);});});
  }
  if(active()===id&&overviewIsActive())restoreViewPosition(document.getElementById('view-overview'));
 }finally{restoring.delete(id);}
}
function markActive(id){if(!enabled||!id)return;try{localStorage.setItem(lastKey,id);}catch(error){}request(endpoint(id,'/active'),'POST').catch(function(){});}
function forget(id){
 if(!enabled||!id)return;if(dataWrites.has(id))dataWrites.get(id).pending=null;if(id===active()){clearTimeout(timer);clearTimeout(dataTimer);timer=null;dataTimer=null;}ids.delete(id);loaded.delete(id);restoring.delete(id);if(known)known.delete(id);try{localStorage.removeItem(prefix+id);}catch(error){}
 return enqueue(id,function(){return request(endpoint(id),'DELETE');}).catch(function(){});
}
function clear(){
 if(!enabled)return;dataWrites.forEach(function(job){job.pending=null;});clearTimeout(timer);clearTimeout(dataTimer);timer=null;dataTimer=null;ids.clear();loaded.clear();restoring.clear();known=new Set();
 try{Object.keys(localStorage).forEach(function(key){if(key.indexOf(prefix)===0||key===lastKey)localStorage.removeItem(key);});}catch(error){}
 barrier=Promise.all([barrier.catch(function(){})].concat(Array.from(queues.values()).map(function(task){return task.catch(function(){});}))).then(function(){return request('/api/overview/sessions','DELETE');});barrier.catch(fail);return barrier;
}
window.OverviewPersistence={releaseMemory:function(id){loaded.delete(id);restoring.delete(id);},startup:startup,load:load,hydrate:hydrate,markActive:markActive,saveData:saveData,scheduleData:scheduleData,saveLayout:saveLayout,forget:forget,clear:clear,flush:async function(){clearTimeout(dataTimer);dataTimer=null;await saveData(active());await Promise.all(Array.from(queues.values()));}};
if(enabled){
 var view=document.getElementById('view-overview');
 ['change','click','toggle'].forEach(function(event){view.addEventListener(event,function(e){if(e.target.closest&&e.target.closest('#resetFilter'))forget(active());else scheduleLayout();},true);});
 view.addEventListener('scroll',scheduleLayout,{capture:true,passive:true});window.addEventListener('scroll',function(){if(overviewIsActive())scheduleLayout();},{passive:true});
 window.addEventListener('pagehide',function(){saveLayout(true);});document.addEventListener('visibilitychange',function(){if(document.hidden)saveLayout(true);});
}
})();
