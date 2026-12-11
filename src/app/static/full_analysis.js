/* Stage-by-step measured trends and session REF comparison. No simulated values. */
(function(w){
'use strict';
var PHASES=[['supply','가압','#2563eb'],['wait','대기','#8b5cf6'],['process','공정','#059669'],['discharge','배출','#d97706']];
var SCATTER_SAMPLE_LIMIT=320;
var STATS=[['mean','평균'],['max','최대'],['min','최소'],['std','표준편차'],['combined','종합 (평균·최대·최소)']],DURATION='__duration__',REF_KEY='semes-full-analysis-ref-v1';
var state={host:null,history:[],catalog:{},model:null,source:null,recipe:'',equipments:[],equipmentInitialized:false,equipmentChambers:{},sensors:[],sensorInitialized:false,phases:PHASES.map(function(p){return p[0];}),stat:'mean',useRef:true,loaded:false,controller:null,timer:null,observer:null,scrollRatio:0,ref:null,display:null};
var CUSTOM_PHASE_KEY='';
state.customPhases=[];state.customEditing=null;state.showTrend=false;state.chartLayout='overview';state.chartType='scatter';state.chartTypes=new Map();state.sidebarCollapsed=false;state.selection=null;state.detailTargets=null;state.yAxes=new Map();state.clipSeq=0;
state.differencePairs=[];state.rowStats=new Map();
state.calendarRanges=[];state.calendarDirty=false;
var cacheIds=new WeakMap(),cacheSequence=0;
state.phaseCacheBytes=0;state.phaseCache=new Map();state.queryCache=new Map();state.rowRetryAt=new Map();state.cacheStats={phaseHits:0,phaseMisses:0,metadataHits:0,queryHits:0};
function cacheId(value){if(!value||typeof value!=='object')return 0;if(!cacheIds.has(value))cacheIds.set(value,++cacheSequence);return cacheIds.get(value);}
function clearAnalysisCache(){cancelBackgroundQuery();state.phaseCache.clear();state.phaseCacheBytes=0;state.queryCache.clear();state.rowRetryAt.clear();}
function memoPhaseValue(row,sensor,phase,stat,signature){
  if(!row)return null;var k=cacheId(row)+'|'+signature,cache=state.phaseCache;
  if(cache.has(k)){var value=cache.get(k);cache.delete(k);cache.set(k,value);state.cacheStats.phaseHits++;return value;}
  var value=phaseValue(row,sensor,phase,stat);state.cacheStats.phaseMisses++;if(!cache.size)state.phaseCacheBytes=0;cache.set(k,value);state.phaseCacheBytes+=112+k.length*2;while(cache.size>100000||state.phaseCacheBytes>16*1024*1024){var oldest=cache.keys().next().value;state.phaseCacheBytes-=112+oldest.length*2;cache.delete(oldest);}return value;
}
function completeSummary(row,sensors){
  if(!(row&&!row.missing&&row.sensor_metrics&&row.sensor_metrics.count&&row.peaks&&row.step_timing&&row.valve_phases&&row.valve_phases.version===2))return false;
  return !Array.isArray(row.summary_sensors)||(Array.isArray(sensors)&&sensors.every(function(s){return row.summary_sensors.includes(s);}));
}
function mergeSummary(previous,row){
  if(!previous)return row;
  var next=Object.assign({},previous,row),metrics={};
  ['mean','min','std','count'].forEach(function(stat){metrics[stat]=Object.assign({},(previous.sensor_metrics||{})[stat],(row.sensor_metrics||{})[stat]);});
  next.sensor_metrics=metrics;next.peaks=Object.assign({},previous.peaks,row.peaks);
  if(Array.isArray(previous.summary_sensors)&&Array.isArray(row.summary_sensors))next.summary_sensors=unique(previous.summary_sensors.concat(row.summary_sensors));
  else delete next.summary_sensors;
  return next;
}
var numericStepViews=new WeakMap(),compactSummaryRows=new WeakSet(),stepSchemas=new Map(),stepSchemaBytes=0;
function compactSummaryRow(row){
  if(!row||!row.sensor_metrics||compactSummaryRows.has(row))return row;
  var metrics=row.sensor_metrics,fields=['mean','min','std','count'],names=unique(fields.flatMap(function(f){return Object.keys(metrics[f]||{});}).concat(Object.keys(row.peaks||{})));
  var copy=Object.assign({},row),packed={mean:{},min:{},std:{},count:{}},peaks={};
  names.forEach(function(name){
    var maps=fields.map(function(f){return (metrics[f]||{})[name];}).concat([(row.peaks||{})[name]]);
    var views=maps.map(function(map){return map&&numericStepViews.get(map);}),reference=views.find(Boolean);
    if(reference&&maps.every(function(map,column){var view=views[column];return !map||view&&view.column===column&&view.values===reference.values&&view.present===reference.present&&view.nulls===reference.nulls&&view.schema===reference.schema;})){
      maps.forEach(function(map,column){if(!map)return;if(column===4)peaks[name]=map;else packed[fields[column]][name]=map;});return;
    }
    var keys=unique(maps.flatMap(function(map){return Object.keys(map||{});})),schemaKey=JSON.stringify(keys),schema=stepSchemas.get(schemaKey);
    if(!schema){schema={keys:keys,index:new Map(keys.map(function(k,i){return [k,i];}))};schema.bytes=memoryBytes(schema)+64;if(schema.bytes<=1024*1024){stepSchemas.set(schemaKey,schema);stepSchemaBytes+=schema.bytes;while(stepSchemas.size>256||stepSchemaBytes>1024*1024){var oldest=stepSchemas.keys().next().value;stepSchemaBytes-=stepSchemas.get(oldest).bytes;stepSchemas.delete(oldest);}}}
    var values=new Float64Array(keys.length*5),present=new Uint8Array(keys.length),nulls=new Uint8Array(keys.length);
    maps.forEach(function(map,column){if(!map)return;Object.keys(map).forEach(function(k){var i=schema.index.get(k);present[i]|=1<<column;if(map[k]===null)nulls[i]|=1<<column;else values[i*5+column]=map[k];});});
    maps.forEach(function(map,column){
      if(!map)return;
      function contains(k){var i=schema.index.get(k);return i!==undefined&&(present[i]&(1<<column))!==0;}
      var own=schema.keys.every(contains)?schema.keys:schema.keys.filter(contains);
      function read(k){var i=schema.index.get(k);return i===undefined||!(present[i]&(1<<column))?undefined:nulls[i]&(1<<column)?null:values[i*5+column];}
      var view=new Proxy({}, {get:function(target,k){return read(k);},has:function(target,k){return contains(k);},ownKeys:function(){return own;},getOwnPropertyDescriptor:function(target,k){return contains(k)?{enumerable:true,configurable:true,value:read(k)}:undefined;}});
      numericStepViews.set(view,{values:values,present:present,nulls:nulls,schema:schema,own:own,column:column});
      if(column===4)peaks[name]=view;else packed[fields[column]][name]=view;
    });
  });
  copy.sensor_metrics=packed;copy.peaks=peaks;compactSummaryRows.add(copy);return copy;
}
var summaryLedgers=new WeakMap();
function memoryBytes(value,limit,sharedSchemas){
  var stack=[value],seen=new Set(),bytes=0;
  while(stack.length){var item=stack.pop();if(item===null||item===undefined)continue;
    if(typeof item==='string'){bytes+=32+item.length*2;}
    else if(typeof item==='number'||typeof item==='boolean'){bytes+=16;}
    else if(typeof item==='object'&&!seen.has(item)){
      seen.add(item);var numeric=numericStepViews.get(item);if(numeric){bytes+=64;stack.push(numeric.values,numeric.present,numeric.nulls);if(sharedSchemas){sharedSchemas.add(numeric.schema);if(numeric.own!==numeric.schema.keys)stack.push(numeric.own);}else stack.push(numeric.schema,numeric.own);continue;}if(item.nodeType)continue;
      if(ArrayBuffer.isView(item)){bytes+=64+item.byteLength;}
      else if(item instanceof Map||item instanceof Set){bytes+=64+item.size*32;item.forEach(function(v,k){stack.push(v);if(item instanceof Map)stack.push(k);});}
      else{var names=Object.keys(item);bytes+=64+names.length*16;names.forEach(function(k){bytes+=k.length*2;stack.push(item[k]);});}
    }
    if(limit&&bytes>limit)return bytes;
  }
  return bytes;
}
function summaryFootprint(row){var shared=new Set(),bytes=memoryBytes(row,0,shared);return {bytes:bytes,shared:shared};}
function sharedSchemaSize(schema){return schema.bytes||memoryBytes(schema);}
function projectedSummaryBytes(ledger,k,info){
  var old=ledger.rows.get(k),bytes=ledger.bytes-(old?old.bytes:0)+info.bytes;
  if(old)old.shared.forEach(function(schema){var refs=ledger.shared.get(schema);if(!info.shared.has(schema)&&refs&&refs.count===1)bytes-=refs.bytes;});
  info.shared.forEach(function(schema){if(!ledger.shared.has(schema))bytes+=sharedSchemaSize(schema);});return bytes;
}
function releaseSummaryEntry(ledger,k){
  var info=ledger.rows.get(k);if(!info)return;
  ledger.bytes-=info.bytes;info.shared.forEach(function(schema){var refs=ledger.shared.get(schema);if(--refs.count===0){ledger.bytes-=refs.bytes;ledger.shared.delete(schema);}});
  ledger.rows.delete(k);ledger.sizes.delete(k);
}
function recordSummaryEntry(ledger,k,info){
  ledger.rows.set(k,info);ledger.sizes.set(k,info.bytes);ledger.bytes+=info.bytes;
  info.shared.forEach(function(schema){var refs=ledger.shared.get(schema);if(refs)refs.count++;else{var size=sharedSchemaSize(schema);ledger.shared.set(schema,{count:1,bytes:size});ledger.bytes+=size;}});
}
function summaryLedger(cache){
  var ledger=summaryLedgers.get(cache);if(ledger)return ledger;
  ledger={bytes:0,sizes:new Map(),rows:new Map(),shared:new Map(),protected:new Set(),evictions:0};
  Object.keys(cache).forEach(function(k){recordSummaryEntry(ledger,k,summaryFootprint(cache[k]));});summaryLedgers.set(cache,ledger);return ledger;
}
function summaryLimit(background){return background?(state.backgroundBudgetBytes||64*1024*1024):(state.summaryBudgetBytes||128*1024*1024);}
function setSummaryScope(cache,points){
  var ledger=summaryLedger(cache);ledger.protected=new Set(points.map(key));
  for(var entry of ledger.sizes){if(ledger.bytes<=summaryLimit(false))break;if(ledger.protected.has(entry[0]))continue;delete cache[entry[0]];releaseSummaryEntry(ledger,entry[0]);ledger.evictions++;}
  return ledger;
}
function storeSummary(cache,k,row,background){
  row=compactSummaryRow(row);
  var ledger=summaryLedger(cache),info=summaryFootprint(row),limit=summaryLimit(!!background);
  if(background&&projectedSummaryBytes(ledger,k,info)>limit)return false;
  if(!background)for(var entry of ledger.sizes){if(projectedSummaryBytes(ledger,k,info)<=limit)break;if(entry[0]===k||ledger.protected.has(entry[0]))continue;delete cache[entry[0]];releaseSummaryEntry(ledger,entry[0]);ledger.evictions++;}
  releaseSummaryEntry(ledger,k);cache[k]=row;recordSummaryEntry(ledger,k,info);return true;
}
function analysisMemory(){var cache=state.source&&state.source._stepTimingRows,ledger=cache?summaryLedger(cache):null;return {summaryBytes:ledger?ledger.bytes:0,summaryBudget:summaryLimit(false),backgroundBudget:summaryLimit(true),entries:cache?Object.keys(cache).length:0,evictions:ledger?ledger.evictions:0,activeOverBudget:!!(ledger&&ledger.bytes>summaryLimit(false))};}
function summaryCells(cache){
  return Object.keys(cache).reduce(function(total,k){var counts=((cache[k]||{}).sensor_metrics||{}).count||{};return total+Object.keys(counts).reduce(function(n,sensor){return n+Object.keys(counts[sensor]||{}).length*6;},0);},0);
}
function trimSummaryCache(cache,needed,sensors){
  summaryLedgers.delete(cache);
  if(sensors==null){var retained=new Set(needed.map(key));Object.keys(cache).forEach(function(k){if(!retained.has(k))delete cache[k];});return;}
  var keep=new Set(needed.map(key)),names=new Set(sensors);
  Object.keys(cache).forEach(function(k){
    if(!keep.has(k)){delete cache[k];return;}var old=cache[k],row=Object.assign({},old),metrics={};
    ['mean','min','std','count'].forEach(function(stat){var values=(old.sensor_metrics||{})[stat]||{};metrics[stat]={};Object.keys(values).forEach(function(sensor){if(names.has(sensor))metrics[stat][sensor]=values[sensor];});});
    row.sensor_metrics=metrics;row.peaks={};Object.keys(old.peaks||{}).forEach(function(sensor){if(names.has(sensor))row.peaks[sensor]=old.peaks[sensor];});
    row.summary_sensors=Array.isArray(old.summary_sensors)?old.summary_sensors.filter(function(s){return names.has(s);}):sensors.slice();
    if(old._differencePairs)row._differencePairs=old._differencePairs.filter(function(s){return names.has(s);});cache[k]=row;
  });return summaryCells(cache);
}
function projectCachedSummary(row,sensors){
  if(sensors==null)return row;
  var names=new Set(sensors),copy=Object.assign({},row),metrics={};
  ['mean','min','std','count'].forEach(function(stat){var values=(row.sensor_metrics||{})[stat]||{};metrics[stat]={};Object.keys(values).forEach(function(name){if(names.has(name))metrics[stat][name]=values[name];});});
  copy.sensor_metrics=metrics;copy.peaks={};Object.keys(row.peaks||{}).forEach(function(name){if(names.has(name))copy.peaks[name]=row.peaks[name];});copy.summary_sensors=sensors.slice();if(copy._differencePairs)copy._differencePairs=copy._differencePairs.filter(function(name){return names.has(name);});
  return copy;
}
function mergeResidentSummary(previous,row,sensors){
  var wanted=sensors==null?Object.keys((row.sensor_metrics||{}).mean||{}):sensors,missing=previous?wanted.filter(function(name){return !completeSummary(previous,[name]);}):wanted;
  var next=mergeSummary(previous,projectCachedSummary(row,missing));
  if(previous)['valve_phases','step_timing','cylinder_difference'].forEach(function(name){if(previous[name]!=null)next[name]=previous[name];});
  return projectCachedSummary(next,wanted);
}
function mergeForegroundSummary(cache,k,row,sensors){
  var previous=cache[k],selected=mergeResidentSummary(previous,row,sensors);
  if(!previous)return selected;
  var known=Array.isArray(previous.summary_sensors)?previous.summary_sensors:Object.keys((previous.sensor_metrics||{}).count||{}).concat(Object.keys(previous.peaks||{}));
  if(known.every(function(name){return sensors.includes(name);}))return selected;
  var retained=compactSummaryRow(mergeResidentSummary(previous,row,unique(sensors.concat(known,previous._differencePairs||[]))));
  var ledger=summaryLedger(cache);
  return projectedSummaryBytes(ledger,k,summaryFootprint(retained))<=summaryLimit(false)?retained:selected;
}
function cachePreparationStatus(job,text){
  if(!state.host||state.backgroundQuery!==job||state.source!==job.source)return;
  var node=state.host.querySelector('.fa-cache-status');
  if(!node){node=document.createElement('div');node.className='fa-cache-status muted';node.setAttribute('role','status');node.style.cssText='font-size:12px;margin:6px 0';var anchor=get('status');anchor.after(node);}
  node.textContent=text;
}

function backgroundIdle(signal){
  return new Promise(function(resolve){
    if(signal.aborted){resolve(false);return;}var idle=typeof w.requestIdleCallback==='function',id;
    function finish(ready){if(idle)w.cancelIdleCallback(id);else clearTimeout(id);signal.removeEventListener('abort',abort);resolve(ready);}
    function abort(){finish(false);}
    signal.addEventListener('abort',abort,{once:true});
    id=idle?w.requestIdleCallback(function(){finish(true);},{timeout:1500}):setTimeout(function(){finish(true);},100);
  });
}
function rememberSummarySensors(rows,source,model){
  if(state.source!==source||state.model!==model)return false;
  var names=new Set((state.catalog.all_sensors||[]).concat(state.catalog.recon_sensors||[],state.catalog.input_sensors||[])),io=new Set(state.catalog.io||[]),added=false;
  rows.forEach(function(row){Object.keys(((row.sensor_metrics||{}).mean)||{}).forEach(function(name){
    if(!names.has(name)&&!io.has(name)&&!/^\d+$/.test(name)&&!name.startsWith('__difference__')){names.add(name);added=true;}
  });});
  if(added)state.catalog.all_sensors=Array.from(names);
  return added;
}
function cancelBackgroundQuery(){var job=state.backgroundQuery;state.backgroundQuery=null;if(!job)return;var controller=job.controller;job.points=[];job.source=null;job.controller=null;if(job.active&&controller)controller.abort();}
function cancelForegroundQuery(keepBackground){
  cancelOptionQuery();
  var job=state.backgroundQuery;
  if(!keepBackground)cancelBackgroundQuery();
  if(state.controller&&!(keepBackground&&job&&job.active&&job.controller===state.controller))state.controller.abort();
  state.controller=null;
}
function interleaveChambers(points){
  var groups=new Map(),ordered=[];points.forEach(function(point){var scope=JSON.stringify([eq(point),point.chamber]);if(!groups.has(scope))groups.set(scope,[]);groups.get(scope).push(point);});
  var chambers=Array.from(groups.entries()).sort(function(a,b){return a[0].localeCompare(b[0],undefined,{numeric:true});}).map(function(entry){return sortPoints(entry[1]);});
  for(var index=0;ordered.length<points.length;index++)chambers.forEach(function(rows){if(index<rows.length)ordered.push(rows[index]);});
  return ordered;
}
function residentSensorPlan(row,count){
  // Plan the same sensor set across the cohort without multiplying shared schemas.
  function cohortBytes(candidate){var info=summaryFootprint(candidate),bytes=info.bytes*Math.max(1,count);info.shared.forEach(function(schema){bytes+=sharedSchemaSize(schema);});return bytes;}
  // A shared step schema belongs to the cohort once, not to every wafer.
  // Actual inserts still enforce the unchanged total budget as row sizes vary.
  if(cohortBytes(row)<=summaryLimit(true))return null;
  var plannedBudget=summaryLimit(true)*.9;
  var names=unique(Object.keys(((row.sensor_metrics||{}).mean)||{}).concat(Object.keys(((row.sensor_metrics||{}).count)||{}),Object.keys(row.peaks||{})));
  var keep=state.sensors.filter(function(name){return name!==DURATION;}).concat(state.differencePairs.map(differenceKey));
  names.filter(function(name){return !keep.includes(name);}).sort(function(a,b){return Number(isFavorite(b))-Number(isFavorite(a))||a.localeCompare(b);}).forEach(function(name){
    if(cohortBytes(projectCachedSummary(row,keep.concat([name])))<=plannedBudget)keep.push(name);
  });
  return keep;
}
function prefetchSummaries(points,source,model,controller,sensors){
  var previous=state.backgroundQuery;
  if(previous&&previous.active&&!previous.controller.signal.aborted&&previous.source===source&&previous.model===model&&previous.points.length===points.length&&points.every(function(p,i){return p===previous.points[i];}))return previous;
  cancelBackgroundQuery();source._warmCohortCount=points.length;
  var selected=(sensors||[]).slice(),favorites=unique((state.catalog.all_sensors||[]).concat(state.catalog.recon_sensors||[],state.catalog.input_sensors||[],['d_001_PV','d_004_PV'])).filter(function(name){return name!==DURATION&&isFavorite(name)&&!selected.includes(name)&&!(state.catalog.io||[]).includes(name);}),passes=(selected.length?[selected]:[]).concat(favorites.length?[favorites]:[],[null]),cache=source._stepTimingRows,signal=controller.signal,job={active:true,phase:'selected',completed:0,total:points.length*passes.length,prepared:0,error:null,points:points,source:source,model:model,controller:controller};state.backgroundQuery=job;
  function live(){return state.backgroundQuery===job&&!signal.aborted&&state.source===source;}
  job.promise=(async function(){
    try{
      if(!live())return;
      for(var pass=0;pass<passes.length;pass++){
        var summarySensors=passes[pass];job.phase=summarySensors?(pass===0&&selected.length?'selected':'favorites'):'all';
        // Bound background replies using the measured row size.
        var batchSize=4;
        for(var i=0;i<points.length;){
          if(!live())return;
          var foreground=state.optionQuery;if(foreground&&foreground.active){await foreground.promise;if(!live())return;continue;}
          var chunk=points.slice(i,i+batchSize),wanted=chunk.filter(function(p){return !completeSummary(cache[key(p)],summarySensors);});
          if(!wanted.length){i+=chunk.length;job.completed+=chunk.length;if(!summarySensors)job.prepared+=chunk.length;continue;}
          if(!await backgroundIdle(signal)||!live())return;
          if(state.optionQuery&&state.optionQuery.active||renderQueue.size)continue;
          if(summaryLedger(cache).bytes>=summaryLimit(true)){job.phase='budget';job.limited=true;return;}
          i+=chunk.length;
          var batch=chunk.filter(function(p){return !completeSummary(cache[key(p)],summarySensors)&&Date.now()>=(state.rowRetryAt.get(key(p))||0);});
          var result=batch.length?await fetchTrendBatch(source,model,'step-times',batch.map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};}),signal,[],summarySensors||undefined):{model_id:model,wafers:[]};
          if(!live())return;if(result.model_id!==model)throw Error('모델이 변경되었습니다.');
          var fetched=(result.wafers||[]).map(compactSummaryRow);
          var largestRow=fetched.reduce(function(size,row){return Math.max(size,memoryBytes(row));},1);
          batchSize=Math.max(1,Math.min(32,Math.floor(4*1024*1024/largestRow)));
          fetched.forEach(function(row){
            var k=JSON.stringify([row.date,row.wid]),next=null;
            // Reuse immutable numeric columns instead of packing the same sensor again.
            if(completeSummary(row,null)){
              if(!Object.prototype.hasOwnProperty.call(job,'residentSensors'))job.residentSensors=residentSensorPlan(row,points.length);
              var warm=job.residentSensors===null?mergeSummary(cache[k],row):mergeResidentSummary(cache[k],row,unique(job.residentSensors.concat(state.sensors.filter(function(name){return name!==DURATION;}),state.differencePairs.map(differenceKey))));
              var ledger=summaryLedger(cache);
              if(projectedSummaryBytes(ledger,k,summaryFootprint(warm))<=summaryLimit(true))next=warm;
            }
            if(!next)next=mergeForegroundSummary(cache,k,row,unique(state.sensors.filter(function(s){return s!==DURATION;}).concat(summarySensors||[],state.differencePairs.map(differenceKey))));
            if(!storeSummary(cache,k,next,true))job.memoryLimited=true;
            if(!completeSummary(row,summarySensors))state.rowRetryAt.set(k,Date.now()+10000);else state.rowRetryAt.delete(k);
          });
          if(job.memoryLimited){job.phase='budget';job.limited=true;return;}
          if(rememberSummarySensors(fetched,source,model))updateChoices();
          job.completed+=chunk.length;
          if(!summarySensors){job.prepared+=chunk.filter(function(p){return completeSummary(cache[key(p)],null);}).length;cachePreparationStatus(job,'전체 센서 준비 '+job.prepared+' / '+points.length+'매');}
        }
      }
      job.phase=job.prepared===points.length?'complete':'partial';
      cachePreparationStatus(job,job.phase==='complete'?'전체 센서 준비 완료':'메모리 내 센서 준비 완료 · 추가 센서는 선택 시 조회');
    }catch(error){if(live()){job.error=error.message;cachePreparationStatus(job,error.message);}}finally{job.active=false;job.points=[];job.source=null;job.controller=null;}
  })();return job;
}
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
function differenceKey(pair){return '__difference__'+JSON.stringify(pair);}
function sensorLabel(sensor){var pair=state.differencePairs.find(function(p){return differenceKey(p)===sensor;});return pair?pair[0]+' − '+pair[1]:sensor;}
function differenceMetricRow(base,result,pair){
  var id=differenceKey(pair),series=(result&&result.series||[]).find(function(s){return s.left===pair[0]&&s.right===pair[1];}),reverse=false;
  if(!series){series=(result&&result.series||[]).find(function(s){return s.left===pair[1]&&s.right===pair[0];});reverse=!!series;}
  var metrics=Object.assign({},base.sensor_metrics),peaks=Object.assign({},base.peaks);
  ['mean','min','std','count'].forEach(function(stat){metrics[stat]=Object.assign({},metrics[stat]);metrics[stat][id]={};});peaks[id]={};
  var stats=series&&(series.step_stats||series.export_step_stats)||{};
  Object.keys(stats).forEach(function(step){if(!/^\d+$/.test(step)||Number(step)<=0)return;var v=stats[step];['mean','min','std','count','max'].forEach(function(stat){var source=reverse?(stat==='min'?'max':stat==='max'?'min':stat):stat,value=v[source];if(typeof value!=='number'||!isFinite(value))return;if(reverse&&['mean','min','max'].indexOf(stat)>=0)value=-value;if(stat==='max')peaks[id][step]=value;else metrics[stat][id][step]=value;});});
  return Object.assign({},base,{sensor_metrics:metrics,peaks:peaks,_differencePairs:unique((base._differencePairs||[]).concat([id]))});
}
async function loadDifferenceRows(points,pairs,cache,source,model,signal,live){
  if(!pairs.length)return;var pending=points.filter(function(p){var row=cache[key(p)];return pairs.some(function(pair){return !row||!(row._differencePairs||[]).includes(differenceKey(pair));});});
  for(var i=0;i<pending.length;i+=64){var batch=pending.slice(i,i+64).map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};}),result=await fetchTrendBatch(source,model,'differences',batch,signal,pairs);if(!live())return;if(result.model_id!==model)throw Error('모델이 변경되었습니다. 다시 조회하세요.');
    var received=new Set();(result.wafers||[]).forEach(function(row){var k=JSON.stringify([row.date,row.wid]);if(!cache[k])return;received.add(k);pairs.forEach(function(pair){storeSummary(cache,k,differenceMetricRow(cache[k],row,pair),false);});});
    if(batch.some(function(p){return !received.has(JSON.stringify([p.date,p.wid]));}))throw Error('일부 센서 차이 응답이 누락되었습니다. 다시 조회하세요.');
  }
}
function updateDifferenceChoices(){
  if(!state.host)return;var names=state.availableSensors||[];
  ['difference-left','difference-right'].forEach(function(name,index){var select=get(name),old=select.value;select.replaceChildren();var blank=document.createElement('option');blank.value='';blank.textContent='센서 선택';select.appendChild(blank);names.forEach(function(n){var option=document.createElement('option');option.value=n;option.textContent=n;select.appendChild(option);});select.value=names.includes(old)?old:names[index]||'';});
  get('difference-add').disabled=names.length<2;
  var list=get('difference-list');list.replaceChildren();state.differencePairs.forEach(function(pair){var item=document.createElement('div');item.className='fa-difference-item';item.style.cssText='position:relative;width:100%;box-sizing:border-box;padding:8px 30px 8px 8px;border:1px solid var(--line);border-radius:8px';var label=document.createElement('span');label.textContent=pair[0]+' − '+pair[1];label.style.cssText='display:block;overflow-wrap:anywhere';item.appendChild(label);var button=document.createElement('button');button.type='button';button.className='btn soft fa-difference-remove';button.textContent='×';button.title='센서 차이 비교 삭제';button.setAttribute('aria-label',pair[0]+' − '+pair[1]+' 비교 삭제');button.style.cssText='position:absolute;top:3px;right:3px;width:20px;height:20px;padding:0;font-size:16px;line-height:1;display:flex;align-items:center;justify-content:center';button.onclick=function(){state.differencePairs=state.differencePairs.filter(function(p){return differenceKey(p)!==differenceKey(pair);});updateDifferenceChoices();if(state.display)finishChartRemoval();};item.appendChild(button);list.appendChild(item);});
}
function appendSensorHeading(node,sensor,context){
  var name=document.createElement('b');name.className='fa-row-sensor';name.textContent=sensor===DURATION?'공정 소요시간 (초)':sensorLabel(sensor);node.appendChild(name);
  var meta=document.createElement('span');meta.className='fa-row-context';meta.textContent=context;node.appendChild(meta);
}
function hideWaferTooltip(){
  var tip=document.getElementById('fa-wafer-tooltip');if(!tip)return;
  if(tip._nativeTitle)tip._nativeTitle.textContent=tip._nativeText;
  if(tip._owner&&tip._owner.getAttribute('aria-describedby')===tip.id)tip._owner.removeAttribute('aria-describedby');
  tip._owner=null;tip._nativeTitle=null;tip.hidden=true;
}
function waferTooltip(){
  var tip=document.getElementById('fa-wafer-tooltip');if(tip)return tip;
  tip=document.createElement('div');tip.id='fa-wafer-tooltip';tip.className='fa-wafer-tooltip';tip.setAttribute('role','tooltip');tip.hidden=true;document.body.appendChild(tip);
  document.addEventListener('scroll',hideWaferTooltip,true);window.addEventListener('resize',hideWaferTooltip);return tip;
}
function bindWaferTooltip(root,getRow){
  root._faTooltipRow=getRow;if(root._faTooltipBound)return;root._faTooltipBound=true;
  function show(event){
    var group=event.target.closest&&event.target.closest('[data-fa-wafer]'),row=root._faTooltipRow();
    if(!group||!root.contains(group)||!row){hideWaferTooltip();return;}
    var marker=event.target.closest('[data-value]')||group.querySelector('.fa-point[data-value]')||group.querySelector('[data-value]'),p=row.pointMap&&row.pointMap.get(group.getAttribute('data-fa-wafer'));
    if(!marker||!p){hideWaferTooltip();return;}
    var raw=Number(marker.getAttribute('data-value'));if(!isFinite(raw)){hideWaferTooltip();return;}
    var tip=waferTooltip();if(tip._owner!==group){hideWaferTooltip();tip._owner=group;tip._nativeTitle=group.querySelector('title');if(tip._nativeTitle){tip._nativeText=tip._nativeTitle.textContent;tip._nativeTitle.textContent='';}}
    var display=row.display,phase=display.phases.find(function(phase){return phaseId(phase)===marker.dataset.phase;}),stat=STATS.find(function(item){return item[0]===display.stat;}),ts=isFinite(time(p))?local(time(p)):stamp(p),value=raw.toLocaleString(undefined,{maximumSignificantDigits:8});
    var status=marker.dataset.reference==='true'?'기준 구간':marker.dataset.selectionRange?'선택 구간 '+marker.dataset.selectionRange:'분석 구간';if(marker.classList.contains('fa-cluster-outlier'))status+=' · 군집 이탈';
    tip.innerHTML='<div class="fa-tooltip-when"><span class="fa-tooltip-date">'+esc(ts.slice(0,10))+'</span><b class="fa-tooltip-time">'+esc(ts.slice(11,19)||'—')+'</b></div><div class="fa-tooltip-value"><span>'+esc(row.sensor===DURATION?'소요시간':stat?stat[1]+'값':'값')+'</span><strong>'+esc(value)+(row.sensor===DURATION?' 초':'')+'</strong></div><div class="fa-tooltip-meta">'+esc(row.sensor===DURATION?'공정 소요시간':sensorLabel(row.sensor))+'<br>'+esc(eq(p)+' · '+chamberLabel(p.chamber)+' · 레시피 '+(p.recipe||'미상'))+'<br>'+esc((phase?phase[1]+' · '+stepRange(positiveSteps(display.cache[key(p)],phase)):'')+' · '+status)+'<br>웨이퍼 '+esc(p.wafer_id)+'<br><span>클릭하면 이상 분석</span></div>';
    if(display.stat==='combined'&&row.sensor!==DURATION&&phase){var allValues=combinedValues(display.cache[key(p)],row.sensor,phase);var valueBox=tip.querySelector('.fa-tooltip-value');valueBox.style.display='grid';valueBox.style.gap='6px';valueBox.innerHTML=['max','mean','min'].map(function(metric){return '<div data-stat="'+metric+'" style="display:flex;align-items:baseline;justify-content:space-between;gap:24px;font-weight:'+(marker.dataset.stat===metric?'700':'400')+'"><span>'+({mean:'평균',max:'최대',min:'최소'}[metric])+'</span><strong style="font-size:18px">'+esc(number(allValues[metric]))+'</strong></div>';}).join('');}
    group.setAttribute('aria-describedby',tip.id);tip.hidden=false;
    var rect=group.getBoundingClientRect(),x=event.type==='focusin'?rect.right:event.clientX,y=event.type==='focusin'?rect.top:event.clientY,box=tip.getBoundingClientRect(),left=x+14,top=y+14;
    if(left+box.width>window.innerWidth-8)left=x-box.width-14;if(top+box.height>window.innerHeight-8)top=y-box.height-14;
    tip.style.left=Math.max(8,Math.min(window.innerWidth-box.width-8,left))+'px';tip.style.top=Math.max(8,Math.min(window.innerHeight-box.height-8,top))+'px';
  }
  root.addEventListener('mousemove',show);root.addEventListener('focusin',show);root.addEventListener('mouseleave',hideWaferTooltip);root.addEventListener('focusout',hideWaferTooltip);root.addEventListener('keydown',function(event){if(event.key==='Escape')hideWaferTooltip();});
}
function chamberLabel(value){return String(value==null?'':value).replace(/dsv/gi,'DSV');}
function stamp(p){return String(p.ts||'').replace(' ','T');}
var pointTimes=new WeakMap();
function time(p){
  var source=stamp(p),cached=pointTimes.get(p);
  if(cached&&cached.source===source)return cached.value;
  var value=Date.parse(source);pointTimes.set(p,{source:source,value:value});return value;
}
function eq(p){return sensorTrendEquipment(p);}
function key(p){return JSON.stringify([p.date||stamp(p).slice(0,10),p.wafer_id]);}
function number(v){return v==null?'자료 없음':Number(v.toPrecision(6)).toString();}
function unique(a){return Array.from(new Set(a));}
function sortedChambers(values){return unique(values||[]).sort(function(a,b){return String(a).localeCompare(String(b),undefined,{numeric:true,sensitivity:'base'})||String(a).localeCompare(String(b));});}
var FAVORITES_KEY='semes-full-analysis-sensor-favorites-v1:';
function loadFavorites(model){
  var overrides={};
  try{var saved=JSON.parse(localStorage.getItem(FAVORITES_KEY+JSON.stringify(model||''))||'{}');if(saved&&typeof saved==='object'&&!Array.isArray(saved))Object.keys(saved).forEach(function(name){if(typeof saved[name]==='boolean')Object.defineProperty(overrides,name,{value:saved[name],writable:true,enumerable:true,configurable:true});});}catch(e){}
  return overrides;
}
function restoreFavorites(model){state.favoriteModel=model;state.favoriteOverrides=loadFavorites(model);}
function favoriteSelected(name,catalog,overrides){return Object.prototype.hasOwnProperty.call(overrides||{},name)?overrides[name]:name===DURATION||["d_001_PV","d_004_PV"].indexOf(name)>=0||(catalog.recon_sensors||[]).indexOf(name)>=0;}
function isFavorite(name){return favoriteSelected(name,state.catalog,state.favoriteOverrides);}
function toggleFavorite(name){
  var next=Object.assign({},state.favoriteOverrides);Object.defineProperty(next,name,{value:!isFavorite(name),enumerable:true,configurable:true,writable:true});
  try{localStorage.setItem(FAVORITES_KEY+JSON.stringify(state.model||''),JSON.stringify(next));}catch(e){status('즐겨찾기를 저장하지 못했습니다. 브라우저의 저장 권한을 확인하세요.');return;}
  state.favoriteOverrides=next;updateChoices();
}
function sortPoints(a){return a.slice().sort(function(a,b){return time(a)-time(b)||String(a.wafer_id).localeCompare(String(b.wafer_id));});}
function local(t){var d=new Date(t),pad=function(n){return String(n).padStart(2,'0');};return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())+'T'+pad(d.getHours())+':'+pad(d.getMinutes())+':'+pad(d.getSeconds());}
function get(id){return state.host.querySelector('.fa-'+id);}
function status(text){if(state.host){var node=get('status');node.textContent=text;node.hidden=!text;}}
function queryProgress(value,label){
  if(!state.host)return;var host=get('progress');if(!host)return;
  host.hidden=value===undefined;if(host.hidden)return;
  var bar=get('query-progress');get('progress-label').textContent=label||'조회 중';
  if(value===null){bar.removeAttribute('value');get('progress-percent').textContent='';bar.setAttribute('aria-valuetext',label||'조회 중');}
  else{var percentage=Math.max(0,Math.min(100,Math.round(value)));bar.value=percentage;get('progress-percent').textContent=percentage+'%';bar.setAttribute('aria-valuetext',percentage+'%');}
}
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
// Preserve each statistic's phase aggregation and cache; never average step maxima/minima.
function combinedValues(row,sensor,phase,signatures){
  var result={};['mean','max','min'].forEach(function(stat,i){result[stat]=memoPhaseValue(row,sensor,phase,stat,signatures?signatures[i]:JSON.stringify([sensor,stat,phase]));});return result;
}
function stepRange(steps){
  var ranges=[],start=null,end=null;steps.forEach(function(n){if(start===null){start=end=n;}else if(n===end+1){end=n;}else{ranges.push(start===end?String(start):start+'–'+end);start=end=n;}});if(start!==null)ranges.push(start===end?String(start):start+'–'+end);return ranges.length?'스텝 '+ranges.join(', '):'스텝 구간 없음';
}
function thin(points,limit){
  var ordered=sortPoints(points);if(ordered.length<=limit)return {points:ordered,thinned:false};
  var pick=[];for(var i=0;i<limit;i++)pick.push(ordered[Math.floor(i*(ordered.length-1)/Math.max(1,limit-1))]);return {points:pick,thinned:true};
}
// Bounded extrema buckets cover every valid wafer for representative sampling.
function rangeEnvelope(points,values,limit){
  if(!points.length)return [];
  var count=Math.min(points.length,limit),buckets=Array.from({length:count},function(){return {first:-1,last:-1,count:0,valid:0,min:Infinity,max:-Infinity,minPoint:null,maxPoint:null};});
  points.forEach(function(point,index){
    var bucket=buckets[Math.min(count-1,Math.floor(index*count/points.length))];
    if(bucket.first<0)bucket.first=index;bucket.last=index;bucket.count++;
    var found=false,list=values(point);if(!Array.isArray(list))list=[list];
    list.forEach(function(value){if(typeof value!=='number'||!isFinite(value))return;found=true;if(value<bucket.min){bucket.min=value;bucket.minPoint=point;}if(value>bucket.max){bucket.max=value;bucket.maxPoint=point;}});
    if(found)bucket.valid++;
  });
  return buckets.filter(function(bucket){return bucket.valid>0;});
}
// Divide one chamber/phase budget across its selection regions, including overlapping ones.
function sampleBudgets(counts,limit){
  var total=counts.reduce(function(n,count){return n+count;},0);
  if(total<=limit)return counts.slice();
  var base=counts.map(function(count){return Math.min(count,counts.length*2<=limit?2:0);});
  var remaining=limit-base.reduce(function(n,count){return n+count;},0),capacity=total-base.reduce(function(n,count){return n+count;},0);
  var quotas=counts.map(function(count,i){return remaining*(count-base[i])/capacity;}),budgets=base.map(function(count,i){return count+Math.floor(quotas[i]);});
  var left=limit-budgets.reduce(function(n,count){return n+count;},0);
  quotas.map(function(q,i){return {index:i,remainder:q-Math.floor(q)};}).sort(function(a,b){return b.remainder-a.remainder||a.index-b.index;}).slice(0,left).forEach(function(item){budgets[item.index]++;});
  return budgets;
}
// Reuse the already computed envelope. No model, summary or full-value pass here.
function sampleEnvelope(ordered,buckets,limit,anchors){
  if(limit<=0)return [];
  if(ordered.length<=limit)return ordered.slice();
  var chosen=new Set();function add(point){if(point&&chosen.size<limit)chosen.add(point);}
  var minimum=null,maximum=null;
  buckets.forEach(function(bucket){if(!minimum||bucket.min<minimum.min)minimum=bucket;if(!maximum||bucket.max>maximum.max)maximum=bucket;});
  if(maximum)add(maximum.maxPoint);if(minimum)add(minimum.minPoint);
  add(ordered[0]);add(ordered[ordered.length-1]);
  // Keep a bounded allowance for existing cluster anchors; they cannot exceed the cap.
  (anchors||[]).slice(0,Math.floor(limit/4)).forEach(add);
  var groups=Math.min(buckets.length,Math.floor((limit-chosen.size)/2));
  for(var i=0;i<groups;i++){
    var lo=null,hi=null,start=Math.floor(i*buckets.length/groups),end=Math.floor((i+1)*buckets.length/groups);
    for(var j=start;j<end;j++){var bucket=buckets[j];if(!lo||bucket.min<lo.min)lo=bucket;if(!hi||bucket.max>hi.max)hi=bucket;}
    if(hi)add(hi.maxPoint);if(lo)add(lo.minPoint);
  }
  // Ties and repeated extrema leave room for time-distributed representative wafers.
  for(var n=0;n<limit&&chosen.size<limit;n++)add(ordered[Math.floor(n*(ordered.length-1)/Math.max(1,limit-1))]);
  return sortPoints(Array.from(chosen));
}
function validRef(r){return r&&isFinite(Date.parse(r.from))&&isFinite(Date.parse(r.to))&&Date.parse(r.from)<=Date.parse(r.to)&&Array.isArray(r.groups)&&r.groups.length&&r.groups.every(function(g){return typeof g.equipment==='string'&&Array.isArray(g.chambers)&&g.chambers.length;});}
function selectionKey(p){return JSON.stringify([eq(p),p.chamber,p.recipe,time(p),p.wafer_id]);}
// Original scopes retain exact wafer membership; added scopes use the same time intervals.
function selectionFilter(selection){
  if(selection.kind==='calendar')return function(p){var t=time(p);return selection.ranges.some(function(r){return t>=r[0]&&t<=r[1];});};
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
function clearSelection(refresh){state.selection=null;state.detailTargets=null;state.calendarRanges=[];state.calendarDirty=false;if(state.host)renderCalendarRanges();if(refresh!==false&&state.host&&state.loaded&&document.getElementById('view-full-analysis').classList.contains('active'))queueQuery();}
function scopeChanged(allowLocal){
  state.detailTargets=null;
  var display=state.display,groups=selectedGroups(state),previous=display?selectedGroups(display):[];
  if(allowLocal===true&&display&&display.recipe===state.recipe&&groups.every(function(g){return g.chambers.every(function(ch){return previous.some(function(old){return old.equipment===g.equipment&&old.chambers.indexOf(ch)>=0;});});})){
    clearTimeout(state.timer);state.timer=null;cancelForegroundQuery(true);get('query').disabled=false;state.host.removeAttribute('aria-busy');
    function included(p){return groups.some(function(g){return g.equipment===eq(p)&&g.chambers.indexOf(p.chamber)>=0;});}
    var current=display.current.filter(included);
    state.display=Object.assign({},display,{current:current,reference:display.reference.filter(included),equipments:state.equipments.slice(),groups:groups});
    renderRows();queryProgress();status('');return;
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
  // A newly imported overview selection supersedes any older query immediately.
  clearTimeout(state.timer);state.timer=null;cancelForegroundQuery();state.pendingQuery=null;
  if(state.host){state.host.removeAttribute('aria-busy');get('query').disabled=false;queryProgress();}
  state.detailTargets=null;state.selection={from:ordered[0].ts,to:ordered[ordered.length-1].ts,waferKeys:unique(ordered.map(selectionKey)),ranges:ranges,rangeByWafer:membership,groups:Array.from(by).map(function(entry){return {equipment:entry[0],chambers:sortedChambers(entry[1])};}),model_id:model||state.model};
  state.calendarRanges=[];state.calendarDirty=false;
  state.equipments=Array.from(by.keys());state.equipmentChambers={};by.forEach(function(chambers,e){state.equipmentChambers[e]=sortedChambers(chambers);});state.equipmentInitialized=true;
  state.from=local(Date.parse(state.selection.from));state.to=local(Date.parse(state.selection.to));
  var recipes=unique(ordered.map(function(p){return p.recipe;}).filter(Boolean));state.recipe=recipes.length===1?recipes[0]:'';
  if(state.host){setPeriodInput('from',local(Date.parse(state.selection.from)));setPeriodInput('to',local(Date.parse(state.selection.to)));renderCalendarRanges();if(state.model)updateChoices();}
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
  refreshRef();if(!quiet&&state.host&&document.getElementById('view-full-analysis').classList.contains('active')&&state.loaded)startQuery(false);return true;
}
function clearRef(quiet){
  state.ref=null;try{sessionStorage.removeItem(REF_KEY);}catch(e){}refreshRef();
  if(quiet!==true&&state.host&&state.display){
    state.display=Object.assign({},state.display,{ref:null,reference:[]});renderRows();
    if(!state.host.hasAttribute('aria-busy'))status('');
  }
}
function refLabel(r){return r.groups.map(function(g){return g.equipment+' · '+g.chambers.map(chamberLabel).join(', ');}).join(' / ')+' · 레시피 '+(r.recipes&&r.recipes.length?r.recipes.join(', '):'전체')+' · '+r.from.replace('T',' ')+' ~ '+r.to.replace('T',' ');}
function refreshRef(){if(!state.host)return;get('ref-label').textContent=state.ref?refLabel(state.ref):'기준 구간 미선택 · 선택 분석구간의 실측 추이를 표시합니다.';get('use-ref').checked=state.useRef;get('ref-clear').disabled=!state.ref;}
function setupPeriodInput(name){
  var input=get(name),label=input.parentNode,date=document.createElement('input'),clock=document.createElement('input');
  input.type='hidden';input.removeAttribute('required');date.type='date';date.required=true;date.className='fa-'+name+'-date';date.setAttribute('aria-label','조회 '+(name==='from'?'시작':'종료')+' 날짜');clock.type='time';clock.step='1';clock.className='fa-'+name+'-time';clock.setAttribute('aria-label','조회 '+(name==='from'?'시작':'종료')+' 시간 (미선택 시 12:00)');clock.title='시간을 선택하지 않으면 12:00';clock.style.width='128px';clock.style.marginLeft='6px';label.appendChild(date);label.appendChild(clock);
  input._dateInput=date;input._timeInput=clock;input._timeEdited=false;
  function sync(){var value=date.value&&date.validity.valid&&clock.validity.valid?date.value+'T'+(clock.value||'12:00:00'):'';input.value=value;input.dispatchEvent(new Event('change',{bubbles:true}));}
  date.oninput=date.onchange=function(){if(!input._timeEdited)clock.value='';sync();};
  clock.oninput=clock.onchange=function(){input._timeEdited=clock.value!==''||clock.validity.badInput;sync();};
}
function setPeriodInput(name,value){
  var input=get(name),parts=String(value||'').split('T');input.value=value||'';
  if(input._dateInput){input._dateInput.value=parts[0]||'';input._timeInput.value=parts[1]||'';input._timeEdited=false;}
}
function renderCalendarRanges(){
  var list=get('period-list');list.replaceChildren();
  state.calendarRanges.forEach(function(range,index){
    var item=document.createElement('span');item.className='fa-calendar-period';item.style.cssText='display:inline-flex;align-items:center;gap:8px;padding:5px 8px;border:1px solid var(--line);border-radius:7px;font-size:12px';
    var label=document.createElement('span');label.textContent='구간 '+(index+1)+' · '+local(range[0]).replace('T',' ')+' ~ '+local(range[1]).replace('T',' ');item.appendChild(label);
    var remove=document.createElement('button');remove.type='button';remove.className='btn soft fa-period-remove';remove.textContent='×';remove.setAttribute('aria-label','구간 '+(index+1)+' 삭제');remove.style.cssText='padding:0 4px;font-size:15px;line-height:1.2';remove.onclick=function(){state.calendarRanges=state.calendarRanges.filter(function(r,i){return i!==index;});state.calendarDirty=true;renderCalendarRanges();};item.appendChild(remove);list.appendChild(item);
  });
  get('period-clear').hidden=!state.calendarRanges.length;
  get('period-status').textContent=state.calendarDirty?'기간 목록을 변경했습니다. 조회를 누르면 반영됩니다.':state.calendarRanges.length?'추가한 '+state.calendarRanges.length+'개 기간으로 조회합니다.':state.selection&&state.selection.kind!=='calendar'?'Overview에서 선택한 '+state.selection.ranges.length+'개 구간을 유지합니다.':'기간 추가 후 조회하면 여러 기간을 함께 볼 수 있습니다.';
}
function addCalendarRange(){
  var from=get('from'),to=get('to'),a=Date.parse(from.value),b=Date.parse(to.value);
  if(!from.value||!to.value||!from.validity.valid||!to.validity.valid||!isFinite(a)||!isFinite(b)||a>b){get('period-status').textContent='추가할 시작·종료 일시를 올바르게 입력하세요.';return;}
  var ranges=state.calendarRanges.concat([[a,b]]).sort(function(x,y){return x[0]-y[0]||x[1]-y[1];});
  if(ranges.length>20){get('period-status').textContent='조회기간은 최대 20개까지 추가할 수 있습니다.';return;}
  state.calendarRanges=ranges;state.calendarDirty=true;renderCalendarRanges();
}
function css(){if(document.getElementById('full-analysis-style'))return;var s=document.createElement('style');s.id='full-analysis-style';s.textContent='.fa-main{background:var(--panel,#fff);color:var(--txt);border:1px solid var(--line);border-radius:16px;padding:20px}.fa-controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0;font-size:12px}.fa-choices{display:flex;gap:8px;flex-wrap:wrap;padding:8px 0;max-height:240px;overflow:auto}.fa-choices label{display:inline-flex;gap:4px;align-items:center}.fa-group{width:100%;border-top:1px solid var(--line);padding-top:8px}.fa-equipment-group{border:1px solid var(--line);border-radius:12px;padding:12px;margin:18px 0}.fa-equipment-title{margin:0 0 8px;font-size:16px}.fa-equipment-chambers{width:100%;padding:8px;border:1px solid var(--line);border-radius:8px}.fa-equipment-chambers> b{display:block;margin-bottom:6px}.fa-row{border:1px solid var(--line);border-radius:10px;margin:12px 0;padding:10px;min-width:0}.fa-row-head{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px}.fa-row-sensor{font-size:16px;font-weight:750;color:var(--accent,#2b7fc4);overflow-wrap:anywhere}.fa-row-context,.fa-row-note{font-size:11px;color:var(--txt-dim,#64748b);font-weight:400}.phase-preview-card h3,.fa-zoom-heading{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.fa-wafer-tooltip{position:fixed;z-index:24000;width:320px;max-width:calc(100vw - 16px);box-sizing:border-box;padding:12px 14px;border:1px solid #475569;border-radius:9px;background:rgba(15,23,42,.97);color:#f8fafc;box-shadow:0 5px 18px rgba(0,0,0,.25);pointer-events:none;line-height:1.5;font-family:inherit}.fa-wafer-tooltip[hidden]{display:none!important}.fa-tooltip-when{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}.fa-tooltip-date{font-size:14px;font-weight:600}.fa-tooltip-time{font-size:17px;font-weight:700;font-variant-numeric:tabular-nums}.fa-tooltip-value{display:flex;gap:10px;align-items:baseline;margin:5px 0 7px}.fa-tooltip-value>span{font-size:11px;color:#cbd5e1}.fa-tooltip-value>strong{font-size:21px;font-weight:750;overflow-wrap:anywhere}.fa-tooltip-meta{font-size:11px;color:#cbd5e1;overflow-wrap:anywhere}.fa-tooltip-meta>span{font-size:10px;color:#94a3b8}.fa-chart-scroll{overflow-x:auto;overflow-y:hidden;max-width:100%;box-sizing:border-box;min-height:282px;margin-top:8px;padding-bottom:8px}.fa-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin:12px 0}.fa-refbar{padding:10px;border:1px dashed var(--accent,#2563eb);border-radius:8px;font-size:12px;margin:12px 0}.fa-ref-editor{margin:10px 0;border:1px solid var(--line);padding:12px;border-radius:8px}.fa-ref-editor[hidden]{display:none!important}#fullAnalysisApp{position:relative}.fa-panel-controls{position:absolute;top:0;right:0;z-index:1;justify-content:flex-end;margin:0}.fa-workspace>.fa-controls:first-child{margin-top:0}.fa-sidebar-collapsed .fa-workspace>.fa-controls:first-child{padding-right:140px}.fa-layout{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:20px;align-items:start}.fa-layout.fa-sidebar-collapsed{grid-template-columns:minmax(0,1fr)}.fa-sidebar[hidden]{display:none!important}.fa-workspace{min-width:0}.fa-phases{display:flex;gap:8px;flex-wrap:wrap}.fa-custom-phase-form{display:flex;flex-wrap:wrap;gap:8px}.fa-custom-phase-form label{display:flex;gap:4px;align-items:center;flex-wrap:wrap;width:100%;font-size:12px}.fa-custom-phase-form input{box-sizing:border-box;min-width:0;width:100%;font-size:12px;padding:4px 7px}.fa-custom-item{padding:8px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.fa-custom-item .btn{margin:4px 4px 0 0;font-size:11px;padding:4px 8px}.fa-sidebar{position:sticky;top:12px;max-height:calc(100vh - 32px);overflow:auto;min-width:0;padding:44px 12px 12px;border:1px solid var(--line);border-radius:10px;background:var(--panel,#fff)}.fa-selection-section+.fa-selection-section{margin-top:16px;padding-top:12px;border-top:1px solid var(--line)}.fa-sidebar .fa-choices{max-height:none}.fa-sidebar .fa-sensor-search{width:100%;box-sizing:border-box}.fa-sidebar .fa-equipment-chambers{box-sizing:border-box}.fa-sidebar .fa-equipment-chamber-choices{display:block}.fa-sidebar .fa-equipment-chambers+.fa-equipment-chambers{margin-top:8px}@media(max-width:900px){.fa-layout{grid-template-columns:minmax(0,1fr)}.fa-sidebar{position:static;max-height:420px;grid-row:1}}.fa-selected{background:var(--accent,#2563eb)!important;color:white!important}.fa-empty{padding:24px;color:var(--txt-dim)}.fa-ref-chambers{display:flex;gap:12px;flex-wrap:wrap}#fullAnalysisApp .fa-workspace>.fa-controls,#fullAnalysisApp .fa-selection-section,#fullAnalysisApp .fa-refbar,#fullAnalysisApp .fa-ref-editor{font-size:12px;line-height:1.45}.fa-selection-title{font-size:12px;font-weight:600;margin:0 0 8px}#fullAnalysisApp .fa-choices,#fullAnalysisApp .fa-choices label,#fullAnalysisApp .fa-ref-chambers label,#fullAnalysisApp .fa-controls label,#fullAnalysisApp .fa-controls b{font-size:12px}#fullAnalysisApp .fa-controls .btn,#fullAnalysisApp .fa-choices .btn,#fullAnalysisApp .fa-ref-chambers .btn{font-size:11px;padding:4px 8px;line-height:1.4}#fullAnalysisApp .fa-controls input:not([type=checkbox]),#fullAnalysisApp .fa-controls select,#fullAnalysisApp .fa-sensor-search{font-size:12px;padding:4px 7px}#fullAnalysisApp .fa-equipment-chambers>b,#fullAnalysisApp .fa-group{font-size:11px}#fullAnalysisApp .fa-sensors label.fa-sensor-choice{display:grid;grid-template-columns:16px minmax(0,1fr) 28px;gap:6px;align-items:start;width:100%;box-sizing:border-box}#fullAnalysisApp .fa-sensor-name{min-width:0;overflow-wrap:anywhere;line-height:26px}#fullAnalysisApp .fa-sensors .fa-sensor-favorite{width:28px;height:26px;min-width:28px;padding:0;justify-content:center;justify-self:end;align-self:start;box-sizing:border-box}#fullAnalysisApp .fa-chart-actions{justify-content:flex-end;gap:8px;width:fit-content;max-width:100%;box-sizing:border-box;margin:16px 0 12px auto;padding:6px;border:1px solid var(--line);border-radius:10px;background:var(--panel-2,#eef2f7)}#fullAnalysisApp .fa-chart-actions .btn{font-size:14px;font-weight:600;padding:10px 16px;min-height:42px;line-height:1.4;white-space:normal;max-width:100%}#fullAnalysisApp .fa-chart-actions>.fa-chart-type-status{flex-basis:100%;text-align:right}.fa-progress{margin:12px 0}.fa-progress-heading{display:flex;justify-content:space-between;gap:12px;margin-bottom:6px;font-size:12px}.fa-query-progress{display:block;width:100%;height:12px;accent-color:var(--accent,#2b7fc4);border:0;border-radius:6px;overflow:hidden}.fa-query-progress::-webkit-progress-bar{background:var(--panel-2,#eef2f7);border-radius:6px}.fa-query-progress::-webkit-progress-value{background:var(--accent,#2b7fc4);border-radius:6px}.fa-query-progress::-moz-progress-bar{background:var(--accent,#2b7fc4);border-radius:6px}#fullAnalysisApp{font-size:14px}#fullAnalysisApp .fa-workspace>.fa-controls,#fullAnalysisApp .fa-selection-section,#fullAnalysisApp .fa-refbar,#fullAnalysisApp .fa-ref-editor,#fullAnalysisApp .fa-selection-title,#fullAnalysisApp .fa-choices,#fullAnalysisApp .fa-choices label,#fullAnalysisApp .fa-ref-chambers label,#fullAnalysisApp .fa-controls label,#fullAnalysisApp .fa-controls b,#fullAnalysisApp .fa-controls input:not([type=checkbox]),#fullAnalysisApp .fa-controls select,#fullAnalysisApp .fa-sensor-search,#fullAnalysisApp .fa-custom-phase-form label,#fullAnalysisApp .fa-custom-phase-form input,#fullAnalysisApp .fa-legend,#fullAnalysisApp .fa-progress-heading{font-size:13px}#fullAnalysisApp .fa-controls .btn,#fullAnalysisApp .fa-choices .btn,#fullAnalysisApp .fa-ref-chambers .btn,#fullAnalysisApp .fa-custom-item .btn,#fullAnalysisApp .fa-equipment-chambers>b,#fullAnalysisApp .fa-group,#fullAnalysisApp .fa-row-context,#fullAnalysisApp .fa-row-note{font-size:12px}#fullAnalysisApp .fa-row-head{font-size:13px}#fullAnalysisApp .fa-row-sensor{font-size:17px}#fullAnalysisApp .fa-chart-actions .btn{font-size:15px}#fullAnalysisApp .fa-svg text[font-size="10"]{font-size:12px}.phase-preview-charts .fa-svg text[font-size="10"],.fa-zoom .fa-svg text[font-size="10"]{font-size:11px}#fullAnalysisApp .fa-svg text[font-size="11"]{font-size:13px}.phase-preview-charts .fa-svg text[font-size="11"],.fa-zoom .fa-svg text[font-size="11"]{font-size:12px}#fullAnalysisApp .fa-svg text[font-size="12"]{font-size:14px}.phase-preview-charts .fa-svg text[font-size="12"],.fa-zoom .fa-svg text[font-size="12"]{font-size:13px}#fullAnalysisApp .fa-svg text[font-size="13"]{font-size:15px}.phase-preview-charts .fa-svg text[font-size="13"],.fa-zoom .fa-svg text[font-size="13"]{font-size:14px}#fullAnalysisApp .fa-svg text[font-size="14"]{font-size:16px}.phase-preview-charts .fa-svg text[font-size="14"],.fa-zoom .fa-svg text[font-size="14"]{font-size:15px}#fullAnalysisApp .fa-svg text.fa-date-label{font-size:13px}.fa-zoom .fa-svg text.fa-date-label{font-size:14px}.phase-preview-charts .fa-svg text.fa-date-label{font-size:12px}';document.head.appendChild(s);}
function mount(){
  css();state.host=document.getElementById('fullAnalysisApp');
  var overview=document.getElementById('drillTrendChart'),opts=overview&&overview._opts||{},now=Date.now();state.from=opts.axisStart||local(now-86400000);state.to=opts.axisEnd||local(now);if(state.selection){state.from=state.selection.from;state.to=state.selection.to;}
  state.host.innerHTML='<div class="fa-controls"><b>선택기간</b>'+[['24h','최근 24시간'],['3d','최근 3일'],['7d','최근 7일']].map(function(x){return '<button class="btn soft fa-quick" data-range="'+x[0]+'">'+x[1]+'</button>';}).join('')+'<label>시작 <input class="fa-from" type="datetime-local" step="1" required></label><label>종료 <input class="fa-to" type="datetime-local" step="1" required></label><button class="btn soft fa-period-add" type="button">기간 추가</button><button class="btn primary fa-query">조회</button></div><div class="fa-calendar-periods" style="margin:8px 0 12px"><div class="fa-period-list" aria-label="여러 조회기간" style="display:flex;gap:8px;flex-wrap:wrap"></div><div style="display:flex;align-items:center;gap:10px;margin-top:6px"><button class="btn soft fa-period-clear" type="button" hidden>기간 목록 비우기</button><span class="fa-period-status muted" role="status" style="font-size:12px"></span></div></div><div class="fa-controls"><label>레시피 <select class="fa-recipe" aria-label="공정 단계별 분석 레시피 선택"></select></label></div><section class="fa-selection-section"><h3 class="fa-selection-title">설비 선택</h3><div class="fa-equipments fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-selection-title">챔버 선택</h3><div class="fa-equipment-chamber-choices fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-sensor-summary fa-selection-title">센서 · 공정 소요시간 선택</h3><input class="fa-sensor-search" type="search" placeholder="센서 검색" aria-label="공정 단계별 분석 센서 검색"><div class="fa-sensors fa-choices"></div></section><section class="fa-selection-section"><h3 class="fa-selection-title">사용자 단계 저장</h3><form class="fa-custom-phase-form"><label>단계 이름 <input class="fa-custom-name" maxlength="40" required placeholder="예: 초기 안정화"></label><label>시작 스텝 <input class="fa-custom-from" type="number" min="1" step="1" required></label><label>끝 스텝 <input class="fa-custom-to" type="number" min="1" step="1" required></label><button class="btn primary fa-custom-save" type="submit">단계 저장</button><button class="btn soft fa-custom-new" type="button">새 단계</button></form><div class="fa-custom-status muted" role="status"></div><div class="fa-custom-list"></div><p class="muted">저장한 단계는 위의 단계 체크박스에서 선택할 수 있습니다. 같은 빌드에서 유지되며 새 빌드에서는 초기화됩니다.</p></section><div class="fa-controls"><b>단계</b><span class="fa-phases"></span><b>공정 통계값</b><span class="fa-statistics"></span></div><div class="fa-refbar"><b>기준 구간</b> <span class="fa-ref-label"></span><div class="fa-controls"><label><input class="fa-use-ref" type="checkbox"> 기준 구간과 비교 (단계마다 옆에 표시)</label><button class="btn soft fa-ref-edit">기준 구간 직접 설정</button><button class="btn soft fa-ref-clear">기준 구간 해제</button><button class="btn soft fa-overview">Overview에서 선택</button></div></div><div class="fa-ref-editor" hidden></div><div class="fa-progress" hidden><div class="fa-progress-heading"><span class="fa-progress-label">조회 중</span><span class="fa-progress-percent"></span></div><progress class="fa-query-progress" max="100" aria-label="조회 진행률"></progress></div><div class="fa-status muted" role="status" hidden></div><div class="fa-legend">'+PHASES.map(function(p){return '<span style="color:'+p[2]+'">● '+p[1]+'</span>';}).join('')+'<span>기준 구간: 이름으로 구분</span></div><div class="fa-rows"></div>';
  var differences=document.createElement('section');differences.className='fa-selection-section fa-difference-options';differences.innerHTML='<h3 class="fa-selection-title">센서값 차이</h3><form class="fa-difference-form"><label style="display:block">기준 센서 <select class="fa-difference-left" aria-label="센서 차이 기준 센서" style="width:100%"></select></label><label style="display:block;margin:6px 0">비교 센서 <select class="fa-difference-right" aria-label="센서 차이 비교 센서" style="width:100%"></select></label><button class="btn primary fa-difference-add" type="submit">차이 산점도 추가</button></form><div class="muted" style="font-size:11px;margin:6px 0">기준 센서 − 비교 센서 · 같은 시점 실측값 기준</div><div class="fa-difference-status muted" role="status"></div><div class="fa-difference-list" style="display:flex;gap:6px;flex-wrap:wrap"></div>';
  get('sensors').closest('section').after(differences);
  get('difference-form').onsubmit=function(event){event.preventDefault();var pair=[get('difference-left').value,get('difference-right').value],message=get('difference-status');if(!pair[0]||!pair[1]||pair[0]===pair[1]){message.textContent='서로 다른 센서 두 개를 선택하세요.';return;}if(state.differencePairs.some(function(p){return differenceKey(p)===differenceKey(pair);})){message.textContent='이미 추가한 비교입니다.';return;}if(state.differencePairs.length>=24){message.textContent='센서 차이는 최대 24개까지 추가할 수 있습니다.';return;}state.differencePairs.push(pair);if(state.display)state.chartTypes.set(chartTypeKey(state.display,differenceKey(pair),0),'scatter');message.textContent='';updateDifferenceChoices();if(state.display)loadSelectedOptions(state.sensors.slice());else message.textContent='조회 버튼을 누르면 차이 산점도를 표시합니다.';};
  var layout=document.createElement('div'),workspace=document.createElement('div'),sidebar=document.createElement('aside');
  layout.className='fa-layout';workspace.className='fa-workspace';sidebar.className='fa-sidebar';sidebar.setAttribute('aria-label','공정 단계별 분석 설비·챔버·센서 선택');
  Array.from(state.host.children).forEach(function(node){(node.classList.contains('fa-selection-section')?sidebar:workspace).appendChild(node);});
  layout.appendChild(workspace);layout.appendChild(sidebar);state.host.appendChild(layout);
  sidebar.id='full-analysis-option-panel';
  var trendOptions=document.createElement('label');trendOptions.className='fa-trend-option';trendOptions.style.cssText='display:inline-flex;align-items:center;gap:5px;white-space:nowrap';
  trendOptions.innerHTML='<input type="checkbox" class="fa-show-trend"> 추세선 표시';
  get('statistics').after(trendOptions);get('show-trend').checked=state.showTrend;
  get('show-trend').onchange=function(){state.showTrend=this.checked;if(state.display)renderRows();};
  var panelControls=document.createElement('div');panelControls.className='fa-controls fa-panel-controls';panelControls.innerHTML='<button class="btn soft fa-sidebar-toggle" type="button" aria-controls="full-analysis-option-panel"></button>';state.host.prepend(panelControls);
  function togglePanel(){layout.classList.toggle('fa-sidebar-collapsed',state.sidebarCollapsed);sidebar.hidden=state.sidebarCollapsed;var button=get('sidebar-toggle');button.setAttribute('aria-expanded',String(!state.sidebarCollapsed));button.textContent=state.sidebarCollapsed?'옵션 패널 펼치기':'옵션 패널 접기';}
  get('sidebar-toggle').onclick=function(){state.sidebarCollapsed=!state.sidebarCollapsed;togglePanel();if(state.display&&!state.layoutObserver)renderRows();};togglePanel();
  var chartActions=document.createElement('div');chartActions.className='fa-controls fa-chart-actions';chartActions.setAttribute('role','group');chartActions.setAttribute('aria-label','그래프 보기');get('legend').before(chartActions);
  var chartStatus=document.createElement('span');chartStatus.className='fa-chart-width-status muted';chartStatus.textContent='자동 너비';chartActions.appendChild(chartStatus);
  var overviewButton=document.createElement('button');overviewButton.className='btn soft fa-chart-overview';overviewButton.type='button';overviewButton.textContent='한눈에 보기';overviewButton.setAttribute('aria-pressed','false');chartStatus.after(overviewButton);
  overviewButton.onclick=function(){state.chartLayout=state.chartLayout==='overview'?'fit':'overview';updateChartLayout();if(state.display)renderRows();};updateChartLayout();
  var chartTypes=document.createElement('span');chartTypes.className='fa-chart-types';chartTypes.setAttribute('role','group');chartTypes.setAttribute('aria-label','공정 단계별 분석 그래프 형태');chartTypes.style.cssText='display:inline-flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;max-width:100%';
  [['scatter','전체 산점도'],['box','전체 박스플롯']].forEach(function(item){var button=document.createElement('button');button.type='button';button.className='btn soft fa-chart-type';button.dataset.chartType=item[0];button.textContent=item[1];button.onclick=function(){state.chartType=item[0];state.chartTypes.clear();if(state.display)renderRows();else updateChartTypes();};chartTypes.appendChild(button);});overviewButton.after(chartTypes);var typeStatus=document.createElement('span');typeStatus.className='fa-chart-type-status muted';typeStatus.setAttribute('role','status');chartTypes.after(typeStatus);updateChartTypes();
  if(window.ResizeObserver){var lastWidth=workspace.clientWidth,frame=null;state.layoutObserver=new ResizeObserver(function(entries){if(!workspace.isConnected){state.layoutObserver.disconnect();return;}var width=entries[0].contentRect.width;if(Math.abs(width-lastWidth)<1)return;lastWidth=width;if(frame!==null)cancelAnimationFrame(frame);frame=requestAnimationFrame(function(){frame=null;if(state.display&&workspace.isConnected&&!state.host.hasAttribute('aria-busy'))renderRows();});});state.layoutObserver.observe(workspace);}

  setupPeriodInput('from');setupPeriodInput('to');
  setPeriodInput('from',local(Date.parse(state.from)));setPeriodInput('to',local(Date.parse(state.to)));
  get('query').onclick=function(){startQuery(true,true);};get('period-add').onclick=addCalendarRange;get('period-clear').onclick=function(){state.calendarRanges=[];state.calendarDirty=true;renderCalendarRanges();};renderCalendarRanges();function periodEdited(){status('기간을 변경했습니다. 조회 버튼을 누르면 반영됩니다.');}get('from').onchange=periodEdited;get('to').onchange=periodEdited;get('recipe').onchange=function(){state.recipe=this.value;get('ref-editor').hidden=true;scopeChanged();};
  state.host.querySelectorAll('.fa-quick').forEach(function(b){b.onclick=function(){var days={"24h":1,"3d":3,"7d":7}[b.dataset.range],end=Date.now();setPeriodInput('from',local(end-days*86400000));setPeriodInput('to',local(end));periodEdited();};});
  renderPhaseChoices();setupCustomPhases();updateChoices();
  STATS.forEach(function(pair){var b=document.createElement('button');b.className='btn soft fa-stat';b.dataset.stat=pair[0];b.textContent=pair[1];b.onclick=function(){state.stat=pair[0];state.rowStats.clear();if(state.display)renderRows();updateStats();};get('statistics').appendChild(b);});
  get('sensor-search').oninput=filterSensors;get('use-ref').onchange=function(){state.useRef=this.checked;queueQuery();};get('ref-edit').onclick=editRef;get('ref-clear').onclick=clearRef;get('overview').onclick=function(){switchView('overview');};updateStats();refreshRef();
}
function visibleChartTypes(){var types=unique(Array.from(state.host.querySelectorAll('.fa-row')).map(function(row){return row.dataset.chartType;}));return types.length?types:[state.chartType];}
function updateChartTypes(){var types=visibleChartTypes();state.host.querySelectorAll('.fa-chart-type').forEach(function(button){var selected=types.length===1&&button.dataset.chartType===types[0];button.classList.toggle('fa-selected',selected);button.setAttribute('aria-pressed',String(selected));});var message=get('chart-type-status');if(message){message.textContent=types.length>1?'개별 그래프 설정 적용 중':'';message.hidden=types.length<2;}}
function chartTypeKey(display,sensor,rangeNumber){return JSON.stringify([display.model||state.model||'',sensor,rangeNumber||0,rangeNumber?(display.selectionRanges||[])[rangeNumber-1]:null]);}
function rowChartType(display,sensor,rangeNumber){return state.chartTypes.get(chartTypeKey(display,sensor,rangeNumber))||state.chartType;}
function rowStatKey(row,display){return JSON.stringify([display.model||state.model||'',row.id]);}
function rowStatControl(row,className){
  var label=document.createElement('label');label.style.cssText='display:inline-flex;align-items:center;gap:5px';label.appendChild(document.createTextNode('통계 '));
  var select=document.createElement('select');select.className=className;select.setAttribute('aria-label',sensorLabel(row.sensor)+' 그래프 통계');select.style.cssText='font:inherit;padding:4px 7px;border:1px solid var(--line);border-radius:6px;background:var(--panel,#fff);color:inherit';
  STATS.forEach(function(stat){var option=document.createElement('option');option.value=stat[0];option.textContent=stat[1];select.appendChild(option);});select.value=row.display.stat;label.appendChild(select);
  select.onchange=function(){
    if(select.value===state.stat)state.rowStats.delete(row.statKey);else state.rowStats.set(row.statKey,select.value);
    renderRows();
    var root=state.zoom?state.zoom.statHost:Array.from(get('rows').querySelectorAll('.fa-row')).find(function(section){return section.dataset.rowId===row.id;});
    var next=root&&root.querySelector('.'+className);if(next)next.focus({preventScroll:true});
  };
  return label;
}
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
    check.onchange=function(){state.detailTargets=null;state.phases=Array.from(node.querySelectorAll('input:checked')).map(function(c){return c.value;});if(state.display)renderRows();};
    label.style.color=p[2];label.appendChild(check);label.appendChild(document.createTextNode(p[1]+(p[3]?' (스텝 '+p[3].from+'–'+p[3].to+')':'')));node.appendChild(label);
  });
  renderPhaseLegend();
}
function renderPhaseLegend(){
  var legend=state.host.querySelector('.fa-legend'),display=state.display||{},chambers=sortedChambers(selectedGroups(display).flatMap(function(g){return g.chambers;}));
  legend.innerHTML=chambers.map(function(ch){return '<span class="fa-chamber-legend" data-chamber="'+esc(ch)+'" style="color:'+chamberColor(ch)+'">● '+esc(String(ch).toUpperCase())+'</span>';}).join('')+'<span>단계: '+phaseCatalog().filter(function(p){return state.phases.indexOf(p[0])>=0;}).map(function(p){return '<span class="fa-phase-legend" style="color:'+p[2]+'">'+esc(p[1])+'</span>';}).join(' · ')+'</span><span>기준 구간: 이름으로 구분</span>'+((display.selectionRanges||[]).length>1?'<span>세로 점선: 선택구간 경계 · 구간별 공통 Y축</span>':'');
}
function setupCustomPhases(){
  var form=get('custom-phase-form'),message=get('custom-status');
  function reset(){state.customEditing=null;form.reset();get('custom-save').textContent='단계 저장';}
  function persist(next,selected){
    try{localStorage.setItem(CUSTOM_PHASE_KEY,JSON.stringify(next));}catch(e){message.textContent='단계를 저장하지 못했습니다. 브라우저의 저장 권한을 확인하세요.';return false;}
    state.detailTargets=null;state.customPhases=next;state.phases=selected;renderPhaseChoices();renderList();if(state.display)renderRows();return true;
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
function updateChartLayout(){if(!state.host)return;var overview=state.chartLayout==='overview';get('chart-width-status').textContent=overview?'한눈에 보기':'자동 너비';get('chart-overview').setAttribute('aria-pressed',String(overview));get('chart-overview').textContent=overview?'자동 너비로 보기':'한눈에 보기';}
function updateStats(){var rows=Array.from(state.host.querySelectorAll('.fa-row[data-stat]')),stats=rows.length?unique(rows.map(function(row){return row.dataset.stat;})):[state.stat];state.host.querySelectorAll('.fa-stat').forEach(function(b){var selected=stats.length===1&&stats[0]===b.dataset.stat;b.classList.toggle('fa-selected',selected);b.setAttribute('aria-pressed',String(selected));});}
function choices(node,items,selected,change,max,grouped){
  node.innerHTML='';var commands=document.createElement('span');commands.style.width='100%';
  [['전체 선택'+(max?' (최대 '+max+'개)':''),true],['전체 해제',false]].forEach(function(pair){var b=document.createElement('button');b.type='button';b.className='btn soft';b.textContent=pair[0];b.onclick=function(){change(pair[1]?items.slice(0,max||items.length).map(function(x){return x.value;}):[]);};commands.appendChild(b);});node.appendChild(commands);
  var last=null,lastSection=null;items.forEach(function(item){
    if(item.section&&item.section!==lastSection){var heading=document.createElement('b');heading.className='fa-group fa-sensor-section';heading.dataset.section=item.section;heading.textContent=item.section==='favorites'?'★ 즐겨찾기':'나머지 센서 · 공정 소요시간';node.appendChild(heading);lastSection=item.section;last=null;}
    if(grouped&&item.section!=='favorites'&&item.value!==DURATION){var area=typeof trendSensorArea==='function'?trendSensorArea(item.value):6;if(area!==last){var title=document.createElement('b');title.className='fa-group';title.textContent=typeof TREND_AREAS!=='undefined'?TREND_AREAS[area]:'센서';node.appendChild(title);last=area;}}
    var label=document.createElement('label'),check=document.createElement('input');label.dataset.name=item.label.toLowerCase();if(item.section)label.dataset.sensorSection=item.section;check.type='checkbox';check.value=item.value;check.checked=selected.indexOf(item.value)>=0;check.onchange=function(){var checked=Array.from(node.querySelectorAll('input:checked')).map(function(c){return c.value;}),next=selected.filter(function(v){return checked.indexOf(v)>=0;}).concat(checked.filter(function(v){return selected.indexOf(v)<0;}));if(max&&next.length>max){check.checked=false;status('한 번에 최대 '+max+'개까지 선택하세요.');return;}change(next);};label.appendChild(check);if(item.favorite!==undefined){label.className='fa-sensor-choice';var name=document.createElement('span');name.className='fa-sensor-name';name.textContent=item.label;label.appendChild(name);}else label.appendChild(document.createTextNode(item.label));if(item.favorite!==undefined){var star=document.createElement('button');star.type='button';star.className='btn soft fa-sensor-favorite';star.dataset.sensor=item.value;star.disabled=state.model===null;star.textContent=item.favorite?'★':'☆';star.setAttribute('aria-pressed',String(item.favorite));star.setAttribute('aria-label',item.label+(item.favorite?' 즐겨찾기 해제':' 즐겨찾기 추가'));star.title=star.getAttribute('aria-label');star.onclick=function(e){e.preventDefault();e.stopPropagation();toggleFavorite(item.value);};label.appendChild(star);}node.appendChild(label);
  });
}
function updateChoices(){
  var importedGroups=state.selection&&state.selection.kind!=='calendar'?state.selection.groups||[]:[];
  var equipments=unique((state.registeredEquipments||[]).concat(state.history.map(eq),importedGroups.map(function(group){return group.equipment;}))).sort();if(!state.equipmentInitialized&&equipments.length){state.equipments=[equipments[0]];state.equipmentInitialized=true;}state.equipments=state.equipments.filter(function(e){return equipments.indexOf(e)>=0;});
  var recipes=unique(state.history.map(function(p){return p.recipe;}).filter(Boolean)).sort(),recipeSelect=get('recipe');recipeSelect.innerHTML='';
  var allRecipes=document.createElement('option');allRecipes.value='';allRecipes.textContent='전체 레시피';recipeSelect.appendChild(allRecipes);
  recipes.concat(state.recipe&&recipes.indexOf(state.recipe)<0?[state.recipe]:[]).forEach(function(name){var option=document.createElement('option');option.value=name;option.textContent=name+(recipes.indexOf(name)<0?' (자료 없음)':'');recipeSelect.appendChild(option);});recipeSelect.value=state.recipe;
  choices(get('equipments'),equipments.map(function(e){return {value:e,label:e};}),state.equipments,function(v){var added=v.some(function(e){return !state.equipments.includes(e);});cancelBackgroundQuery();state.equipments=v;state.equipmentInitialized=true;updateChoices();if(state.loaded||state.pendingQuery)scopeChanged(!added);},20);
  var chamberChoices=get('equipment-chamber-choices');chamberChoices.innerHTML='';
  state.equipments.forEach(function(e){
    var available=['dsv1','dsv2','dsv3','dsv4','dsv5','dsv6'];
    var selected=state.equipmentChambers[e];
    var observed=sortedChambers(state.history.filter(function(p){return eq(p)===e;}).map(function(p){return p.chamber;}).concat(importedGroups.filter(function(group){return group.equipment===e;}).flatMap(function(group){return group.chambers;})).filter(function(c){return available.indexOf(c)>=0;}));
    // Show all six before querying; keep explicit selections, including absent chambers.
    if(Array.isArray(selected)||observed.length)state.equipmentChambers[e]=sortedChambers(Array.isArray(selected)?selected.filter(function(c){return available.indexOf(c)>=0;}):observed);
    var group=document.createElement('div');group.className='fa-equipment-chambers';group.dataset.equipment=e;var title=document.createElement('b');title.textContent=e+' · 챔버 선택';group.appendChild(title);var options=document.createElement('div');options.className='fa-choices';group.appendChild(options);chamberChoices.appendChild(group);
    choices(options,available.map(function(c){return {value:c,label:chamberLabel(c)};}),state.equipmentChambers[e]||[],function(v){state.equipmentChambers[e]=sortedChambers(v);updateChoices();if(state.loaded||state.pendingQuery)scopeChanged(true);});
  });
  var io=new Set(state.catalog.io||[]),sensorNames=new Set((state.catalog.recon_sensors||[]).concat(state.catalog.input_sensors||[],state.catalog.all_sensors||[]));
  // These raw channels are also used by the archived cylinder comparison contract.
  ['d_001_PV','d_004_PV'].forEach(function(name){sensorNames.add(name);});
  var preferredNames=new Set(sensorNames);
  // The installed physical-sensor schema is available before model/history I/O.
  if(typeof TREND_ROUTE_ORDER!=='undefined')TREND_ROUTE_ORDER.forEach(function(name){sensorNames.add(name);});
  if(state.source)Object.keys(state.source._stepTimingRows).forEach(function(k){Object.keys((((state.source._stepTimingRows[k]||{}).sensor_metrics||{}).mean)||{}).forEach(function(name){sensorNames.add(name);});});
  (state.detailTargets||[]).forEach(function(t){if(t.sensor!==DURATION)sensorNames.add(t.sensor);});
  if(state.favoriteModel!==state.model)restoreFavorites(state.model);
  // Cache trimming and period changes must not hide saved favorites or selected sensors.
  Object.keys(state.favoriteOverrides||{}).forEach(function(name){if(name!==DURATION&&state.favoriteOverrides[name])sensorNames.add(name);});
  state.sensors.forEach(function(name){if(name!==DURATION)sensorNames.add(name);});
  var names=Array.from(sensorNames).filter(function(n){return !n.startsWith('__difference__')&&!io.has(n)&&!/^\d+$/.test(n);});if(typeof trendSensorCompare==='function')names.sort(trendSensorCompare);else names.sort();
  state.availableSensors=names;state.differencePairs=state.differencePairs.filter(function(pair){return pair.every(function(n){return names.includes(n);});});updateDifferenceChoices();if(!state.sensorInitialized&&sensorCatalogReady){state.sensors=names.length?[names.find(function(name){return preferredNames.has(name);})||names[0]]:[DURATION];state.sensorInitialized=true;}
  state.sensors=state.sensors.filter(function(s){return s===DURATION||names.indexOf(s)>=0;});
  var selectable=names.concat([DURATION]),favorites=selectable.filter(isFavorite),otherNames=selectable.filter(function(n){return !isFavorite(n);});
  function sensorItem(n,section){return {value:n,label:n===DURATION?'공정 소요시간 (초)':n,favorite:isFavorite(n),section:section};}
  var sensorItems=favorites.map(function(n){return sensorItem(n,'favorites');}).concat(otherNames.map(function(n){return sensorItem(n,'other');}));
  choices(get('sensors'),sensorItems,state.sensors,function(v){changeSensors(v);},20,true);
  if(!favorites.length){var empty=document.createElement('div');empty.className='fa-favorites-empty muted';empty.style.width='100%';empty.textContent='즐겨찾기 없음 · 센서 옆 별표로 추가하세요.';get('sensors').insertBefore(empty,get('sensors').children[1]);}
  get('sensors').querySelector('button').onclick=function(){changeSensors(Array.from(get('sensors').querySelectorAll('label[data-name]')).filter(function(label){return !label.hidden;}).map(function(label){return label.querySelector('input').value;}).slice(0,20));};
  var favoritesButton=document.createElement('button');favoritesButton.type='button';favoritesButton.className='btn soft fa-favorites-select';favoritesButton.textContent='즐겨찾기 선택';favoritesButton.onclick=function(){var favorites=selectable.filter(isFavorite);changeSensors(favorites.slice(0,20));if(favorites.length>20)status('즐겨찾기 중 앞의 20개 센서를 선택했습니다.');};get('sensors').firstChild.appendChild(favoritesButton);
  get('sensor-summary').textContent='센서 · 공정 소요시간 선택 ('+state.sensors.length+'개 / 최대 20개)';filterSensors();
}
function filterSensors(){
  var query=get('sensor-search').value.trim().toLowerCase(),node=get('sensors');node.querySelectorAll('label[data-name]').forEach(function(label){label.hidden=!!query&&label.dataset.name.indexOf(query)<0;label.style.display=label.hidden?'none':'grid';});
  node.querySelectorAll('.fa-group').forEach(function(heading){var visible=false;for(var next=heading.nextElementSibling;next;next=next.nextElementSibling){if(next.classList.contains(heading.classList.contains('fa-sensor-section')?'fa-sensor-section':'fa-group'))break;if(next.matches('label[data-name]')&&!next.hidden){visible=true;break;}}heading.hidden=!visible;});
}

function removeUnselectedCharts(){
  if(!state.display)return;
  var keep=new Set(state.sensors.concat(state.differencePairs.map(differenceKey)));
  Array.from(get('rows').querySelectorAll('.fa-row')).forEach(function(section){
    if(keep.has(section.dataset.sensor))return;
    var plot=section.querySelector('.fa-chart-scroll'),row=plot&&plot._faRow;
    if(row){renderQueue.delete(row);if(state.renderedRows)state.renderedRows.delete(row.id);if(row.pointMap)row.pointMap.clear();row.display=null;row.segments=[];plot._faRow=null;plot.replaceChildren();}if(plot&&state.observer)state.observer.unobserve(plot);
    section.remove();
  });
  if(state.zoom&&!keep.has(state.zoom.sensor))state.zoom.close();
  hideWaferTooltip();
  if(!get('rows').querySelector('.fa-row'))get('rows').innerHTML='<div class="fa-empty">센서, 단계, 챔버 또는 설비를 하나 이상 선택하세요.</div>';
  updateChartTypes();updateStats();
}
function finishChartRemoval(){
  cancelOptionQuery();
  var pending=!!state.timer||state.host.hasAttribute('aria-busy');
  clearTimeout(state.timer);state.timer=null;
  // Keep an idle prefetch alive when only displayed charts are removed.
  if(pending){cancelForegroundQuery(true);state.pendingQuery=null;}
  get('query').disabled=false;state.host.removeAttribute('aria-busy');queryProgress();status('');removeUnselectedCharts();
  var visible=new Set(Array.from(get('rows').querySelectorAll('.fa-row')).map(function(row){return row.dataset.sensor;}));
  if(state.sensors.concat(state.differencePairs.map(differenceKey)).some(function(name){return !visible.has(name);}))queueQuery();
}
function cachedSummaryPoints(display){var groups=selectedGroups(display),points=display.current.concat(display.useRef?display.reference.filter(function(p){return groups.some(function(g){return g.equipment===eq(p)&&g.chambers.includes(p.chamber);});}):[]);return Array.from(new Map(points.map(function(p){return [key(p),p];})).values());}
function sensorsReadyInCache(next){
  var display=state.display,source=state.source;
  if(!state.loaded||!display||!source||display.cache!==source._stepTimingRows||display.model!==state.model||state.timer||state.host.hasAttribute('aria-busy'))return false;
  var needed=cachedSummaryPoints(display),sensors=next.filter(function(name){return name!==DURATION;});
  return needed.every(function(p){var row=display.cache[key(p)];return completeSummary(row,sensors)&&state.differencePairs.every(function(pair){return (row._differencePairs||[]).includes(differenceKey(pair));});});
}
function cancelOptionQuery(){
  var job=state.optionQuery;state.optionQuery=null;if(!job)return;
  if(job.controller)job.controller.abort();job.points=[];job.source=null;job.display=null;job.controller=null;
}
function loadSelectedOptions(next){
  cancelOptionQuery();
  var source=state.source,display=state.display,model=state.model,cache=source._stepTimingRows,controller=new AbortController(),signal=controller.signal;
  var sensors=next.filter(function(name){return name!==DURATION;}),needed=cachedSummaryPoints(display),shown=new Set(Array.from(get('rows').querySelectorAll('.fa-row')).map(function(node){return node.dataset.sensor;}));
  var job={controller:controller,source:source,display:display,points:needed,pendingSensors:new Set(next.concat(state.differencePairs.map(differenceKey)).filter(function(name){return !shown.has(name);})),active:true};state.optionQuery=job;
  function live(){return state.optionQuery===job&&!signal.aborted&&state.source===source&&state.display===display&&state.model===model;}
  status('추가한 센서 자료를 불러오는 중…');queryProgress(null,'추가 센서 준비 중');
  job.promise=(async function(){
    try{
      var groups=new Map();needed.forEach(function(p){var missing=sensors.filter(function(name){return !completeSummary(cache[key(p)],[name]);});if(!missing.length)return;var summaryOnly=completeSummary(cache[key(p)],[]),id=JSON.stringify([missing,summaryOnly]);if(!groups.has(id))groups.set(id,{sensors:missing,summaryOnly:summaryOnly,points:[],batchSize:64});groups.get(id).points.push(p);});
      var total=Array.from(groups.values()).reduce(function(n,group){return n+group.points.length;},0),completed=0;
      queryProgress(0,'조회 중');
      for(var group of groups.values()){
        var cursor=0;
        async function readNext(){
          while(live()&&cursor<group.points.length){
            var chunk=group.points.slice(cursor,cursor+group.batchSize);cursor+=chunk.length;
            var batch=chunk.map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};});
            var result=await fetchTrendBatch(source,model,'step-times',batch,signal,[],group.sensors,group.summaryOnly);
            if(!live())return;if(result.model_id!==model)throw Error('모델이 변경되었습니다. 조회 버튼을 눌러 주세요.');
            if(group.summaryOnly&&group.sensors.length<=2){var largest=(result.wafers||[]).reduce(function(n,row){return Math.max(n,memoryBytes(row));},1);group.batchSize=Math.max(1,Math.min(256,Math.floor(2*1024*1024/largest)));}
            var received=new Set();(result.wafers||[]).forEach(function(row){
              if(row.missing)return;var k=JSON.stringify([row.date,row.wid]);received.add(k);
              var merged=mergeForegroundSummary(cache,k,row,sensors.concat(state.differencePairs.map(differenceKey)));
              storeSummary(cache,k,merged,false);
              if(completeSummary(merged,group.sensors))state.rowRetryAt.delete(k);
            });
            if(batch.some(function(p){return !received.has(JSON.stringify([p.date,p.wid]));}))throw Error('추가한 센서의 일부 자료가 없습니다. 기존 그래프는 유지합니다.');
            completed+=batch.length;queryProgress(total?completed/total*100:100,'조회 중');
          }
        }
        // Only narrow sensor-only replies overlap; full auxiliary/all-sensor responses stay serial.
        await Promise.all(group.summaryOnly&&group.sensors.length<=2?[readNext(),readNext()]:[readNext()]);
        if(!live())return;
      }
      if(!live())return;
      var pairs=state.differencePairs.filter(function(pair){return needed.some(function(p){return !((cache[key(p)]||{})._differencePairs||[]).includes(differenceKey(pair));});});
      if(pairs.length)queryProgress(null,'센서 차이 자료 준비 중');
      await loadDifferenceRows(needed,pairs,cache,source,model,signal,live);if(!live())return;
      var additions=Array.from(job.pendingSensors);job.pendingSensors.clear();
      renderRows({appendSensors:additions});queryProgress(100,'조회 완료');status('');
    }catch(error){if(live()){queryProgress();status('조회 실패: '+error.message);controller.abort();}}
    finally{if(state.optionQuery===job)state.optionQuery=null;job.active=false;job.points=[];job.source=null;job.display=null;job.controller=null;}
  })();return job.promise;
}
function changeSensors(next){
  cancelOptionQuery();
  var previous=state.sensors.slice(),removal=next.every(function(name){return previous.includes(name);});
  state.sensors=next;state.sensorInitialized=true;
  removeUnselectedCharts();updateChoices();
  if(!state.loaded&&!state.pendingQuery&&!state.source)return;
  if(state.display&&removal&&next.every(function(name){return Array.from(get('rows').querySelectorAll('.fa-row')).some(function(row){return row.dataset.sensor===name;});}))finishChartRemoval();
  else if(sensorsReadyInCache(next)){renderRows({appendSensors:next.filter(function(name){return !previous.includes(name);})});queryProgress(100,'준비된 센서 표시 완료');status('');}
  else if(state.loaded&&state.display&&state.source&&!state.timer&&!state.host.hasAttribute('aria-busy'))loadSelectedOptions(next);
  else queueQuery();
}
function queueQuery(){
  clearTimeout(state.timer);cancelForegroundQuery(true);get('query').disabled=false;state.host.setAttribute('aria-busy','true');status('');queryProgress(null,'조회 준비 중');state.timer=setTimeout(function(){state.timer=null;startQuery(false);},180);
}
function prepareControls(){
  if(!state.controlsReady){
    get('custom-save').disabled=!state.customStorageKey;
    state.controlsReady=prepareCustomPhases().then(function(){renderPhaseChoices();setupCustomPhases();get('custom-save').disabled=false;});
  }
  return state.controlsReady;
}
function releaseAnalysisRows(measurements,keepGraphs){
  cancelRowRendering();hideWaferTooltip();if(state.observer){state.observer.disconnect();state.observer=null;}
  if(state.zoom)state.zoom.close();
  if(state.renderedRows)state.renderedRows.forEach(function(row){if(row.pointMap)row.pointMap.clear();if(row.plot){row.plot._faRow=null;if(!keepGraphs)row.plot.replaceChildren();}if(row.section&&!keepGraphs)row.section.remove();row.display=null;row.segments=[];row.targetDisplay=null;row.target=null;row.signature=null;});
  state.renderedRows=new Map();state.rowsHost=null;state.display=null;
  if(state.host){var host=get('rows');if(keepGraphs&&host.querySelector('.fa-row')){host.dataset.previousResult='true';host.style.pointerEvents='none';host.querySelectorAll('button,input,select').forEach(function(node){node.disabled=true;});}else{host.replaceChildren();delete host.dataset.previousResult;host.style.pointerEvents='';}}
  if(measurements){clearAnalysisCache();if(state.source){var old=state.source._stepTimingRows;Array.from(previewHosts).forEach(function(host){if(host._analysisCache===old){cancelOverviewPreview(host);host.hidden=true;}});if(old){Object.keys(old).forEach(function(k){delete old[k];});summaryLedgers.delete(old);}state.source._stepTimingRows={};delete state.source._phasePreviewCache;}}
}
function startQuery(refresh,applyPeriod){
  var pending=runQuery(refresh,applyPeriod);state.pendingQuery=pending;
  function done(){if(state.pendingQuery===pending)state.pendingQuery=null;}
  pending.then(done,done);return pending;
}
async function runQuery(refresh,applyPeriod){
  clearTimeout(state.timer);state.timer=null;cancelForegroundQuery(!refresh&&!applyPeriod);get('query').disabled=false;if(refresh||applyPeriod){var notice=state.host.querySelector('.fa-cache-status');if(notice)notice.textContent='';}
  var from=get('from'),to=get('to'),useInputs=applyPeriod||!state.loaded,draft=useInputs?state.calendarRanges.map(function(r){return r.slice();}):[],calendar=draft.length>0,draftSignature=JSON.stringify(draft),calendarDirty=state.calendarDirty,queryFrom=calendar?local(draft[0][0]):useInputs?from.value:local(Date.parse(state.from)),queryTo=calendar?local(Math.max.apply(null,draft.map(function(r){return r[1];}))):useInputs?to.value:local(Date.parse(state.to)),a=Date.parse(queryFrom),b=Date.parse(queryTo);
  if((useInputs&&!calendar&&(!from.validity.valid||!to.validity.valid))||!isFinite(a)||!isFinite(b)||a>b){state.host.removeAttribute('aria-busy');queryProgress();status('시작·종료 일시를 올바르게 입력하세요.');return;}
  // A new period must not coexist with the previous period's SVGs and statistics
  // while metadata and HTTP responses allocate the next result.
  var previousSelection=state.appliedSelection,periodChanged=useInputs&&state.source&&(queryFrom!==state.from||queryTo!==state.to||
    (calendar?JSON.stringify(previousSelection&&previousSelection.kind==='calendar'?previousSelection.ranges:[])!==draftSignature:calendarDirty&&previousSelection&&previousSelection.kind==='calendar'));
  if(periodChanged)releaseAnalysisRows(true,false);
  else if(refresh&&applyPeriod){
    // Clear SVGs immediately, but keep this same-period cohort available when
    // a chamber is deselected while the replacement request is in flight.
    var samePeriodDisplay=state.display;releaseAnalysisRows(false,false);state.display=samePeriodDisplay;
  }
  if(periodChanged){state.loaded=false;state.residentScope=null;state.residentDataScope=null;}
  var controller=new AbortController();state.controller=controller;var signal=controller.signal;state.querySelection=state.selection;var selectionAtStart=state.selection;state.host.setAttribute('aria-busy','true');status('');queryProgress(null,'조회 중');
  function live(){return state.controller===controller&&!signal.aborted;}
  try{
    await prepareControls();if(!live())return;
    var revision=null;
    try{var check=await fetch('/api/full-analysis/revision',{signal:signal,cache:'no-store'});if(check.ok){var info=await check.json();if(info&&typeof info.revision==='string'&&typeof info.model_id==='string'&&info.sensors)revision=info;}}catch(error){if(signal.aborted)throw error;}
    if(!live())return;
    var periodSelection=state.selection,ignoreSelection=periodSelection&&applyPeriod&&((calendarDirty&&!calendar)||a!==Date.parse(local(Date.parse(periodSelection.from)))||b!==Date.parse(local(Date.parse(periodSelection.to))));
    var historyRanges=(calendar?draft:periodSelection&&!ignoreSelection?periodSelection.ranges:[[a,b]]).map(function(range){return range.slice();});
    if(state.useRef&&validRef(state.ref))historyRanges.push([Date.parse(state.ref.from),Date.parse(state.ref.to)]);
    historyRanges.sort(function(x,y){return x[0]-y[0]||x[1]-y[1];});historyRanges=historyRanges.reduce(function(ranges,range){var previous=ranges[ranges.length-1];if(previous&&range[0]<=previous[1])previous[1]=Math.max(previous[1],range[1]);else ranges.push(range);return ranges;},[]);
    var browserZone='';try{browserZone=Intl.DateTimeFormat().resolvedOptions().timeZone||'';}catch(ignore){}
    var historyEquipments=unique(state.equipments||[]).sort();
    var historyScope=JSON.stringify([historyRanges,browserZone,new Date().getTimezoneOffset(),historyEquipments]);
    if(!state.source||state.historyScope!==historyScope||(revision?(revision.revision!==state.dataRevision||revision.model_id!==state.model):refresh)){
      if(state.source)releaseAnalysisRows(true,true);
      var responses=await Promise.all([fetch('/api/scatter?limit=1000000&chamber=all&recipe=all&equipments='+encodeURIComponent(JSON.stringify(historyEquipments))+'&periods='+encodeURIComponent(JSON.stringify(historyRanges))+'&timezone='+encodeURIComponent(browserZone)+'&offset='+new Date().getTimezoneOffset(),{signal:signal}),revision?Promise.resolve({ok:true,json:async function(){return revision.sensors;}}):fetch('/api/sensors',{signal:signal})]);
      if(!responses[0].ok||!responses[1].ok)throw Error('조회 조건 또는 센서 목록을 불러오지 못했습니다.');
      var data=await responses[0].json(),catalog=await responses[1].json();if(!live())return;
      if(revision&&revision.model_id!==data.model_id)throw Error('조회 중 모델이 변경되었습니다. 조회를 다시 눌러주세요.');
      state.history=sortPoints((data.points||[]).filter(function(p){return p.wafer_id&&isFinite(time(p))&&historyEquipments.includes(eq(p));}));state.catalog=mergeSensorCatalog(catalog,data.model_id);sensorCatalogReady=true;
      state.model=data.model_id;state.source={model_id:state.model,_stepTimingRows:{}};state.dataRevision=revision?revision.revision:null;state.source._summaryRevision=state.dataRevision;clearAnalysisCache();
      state.historyScope=historyScope;state.rule=data.rule||null;updateChoices();
    }else{state.cacheStats.metadataHits++;}
    if(calendar){
      if(!state.selection||state.selection.kind!=='calendar'||JSON.stringify(state.selection.ranges)!==draftSignature)state.selection={kind:'calendar',from:queryFrom,to:queryTo,ranges:draft,waferKeys:[],rangeByWafer:{}};
      state.detailTargets=null;
    }else if(applyPeriod&&calendarDirty)clearSelection(false);
    if(state.selection&&state.selection.kind!=='calendar'&&state.selection.model_id&&state.selection.model_id!==state.model)throw Error('선택구간의 모델이 변경되었습니다. 종합 산점도에서 구간을 다시 선택하세요.');
    if(state.selection&&applyPeriod&&(a!==Date.parse(local(Date.parse(state.selection.from)))||b!==Date.parse(local(Date.parse(state.selection.to)))))clearSelection(false);
    selectionAtStart=state.selection;state.querySelection=state.selection;
    var selectedFilter=state.selection?selectionFilter(state.selection):null;
    var query={recipe:state.recipe,equipments:state.equipments.slice(),useRef:state.useRef,ref:state.ref,equipmentChambers:JSON.parse(JSON.stringify(state.equipmentChambers)),independentRanges:!!(state.selection&&state.selection.kind==='calendar'),selectionRanges:state.selection?state.selection.ranges.map(function(r){return r.slice();}):[],rangeByWafer:state.selection?Object.assign({},state.selection.rangeByWafer):{}};
    var groups=selectedGroups(query),requestedScope=JSON.stringify([queryFrom,queryTo,query.recipe,groups,query.useRef,cacheId(query.ref),query.selectionRanges]);
    var requestedDataScope=JSON.stringify([queryFrom,queryTo,query.useRef,cacheId(query.ref),query.selectionRanges]);
    if(state.residentScope&&state.residentScope!==requestedScope)releaseAnalysisRows(state.residentDataScope!==requestedDataScope,true);
    var queryKey=JSON.stringify([cacheId(state.source),a,b,query.recipe,groups,query.useRef,cacheId(query.ref),cacheId(state.selection)]),cohort=state.queryCache.get(queryKey);
    if(cohort){state.queryCache.delete(queryKey);state.queryCache.set(queryKey,cohort);state.cacheStats.queryHits++;}else{
      cohort={current:state.history.filter(function(p){return (selectedFilter?selectedFilter(p):time(p)>=a&&time(p)<=b)&&(!query.recipe||p.recipe===query.recipe)&&groups.some(function(g){return eq(p)===g.equipment&&g.chambers.indexOf(p.chamber)>=0;});}),reference:query.useRef?refPoints(state.history,query.ref).filter(function(p){return !query.recipe||p.recipe===query.recipe;}):[]};
      if(cohort.current.length+cohort.reference.length<=300000){state.queryCache.set(queryKey,cohort);var size=0;state.queryCache.forEach(function(c){size+=c.current.length+c.reference.length;});while(state.queryCache.size>8||size>300000){var oldest=state.queryCache.keys().next().value,old=state.queryCache.get(oldest);size-=old.current.length+old.reference.length;state.queryCache.delete(oldest);}}
    }
    var current=cohort.current,reference=cohort.reference,all=new Map();current.concat(reference.filter(function(p){return groups.some(function(g){return eq(p)===g.equipment&&g.chambers.includes(p.chamber);});})).forEach(function(p){all.set(key(p),p);});var cache=state.source._stepTimingRows;
    if(state.selection&&state.selection.kind==='calendar'){query.rangeByWafer={};current.forEach(function(p){query.rangeByWafer[selectionKey(p)]=query.selectionRanges.findIndex(function(r){return time(p)>=r[0]&&time(p)<=r[1];})+1;});}
    var sensors=state.sensors.filter(function(s){return s!==DURATION;}),needed=Array.from(all.values());
    var warmRanges=query.selectionRanges.length?query.selectionRanges:[[a,b]],refFrom=query.ref?Date.parse(query.ref.from):NaN,refTo=query.ref?Date.parse(query.ref.to):NaN;
    var rest=state.history.filter(function(p){
      if(!query.equipments.includes(eq(p)))return false;
      var t=time(p),inAnalysis=warmRanges.some(function(range){return t>=range[0]&&t<=range[1];});
      var inReference=query.useRef&&query.ref&&t>=refFrom&&t<=refTo&&(!query.ref.recipes||!query.ref.recipes.length||query.ref.recipes.includes(p.recipe));
      return inAnalysis||inReference;
    });
    var warmPoints=interleaveChambers(Array.from(new Map(needed.concat(rest).map(function(p){return [key(p),p];})).values()));
    var warmScope=JSON.stringify([a,b,cacheId(state.selection),query.useRef?cacheId(query.ref):0,query.equipments.slice().sort()]);
    if(refresh||applyPeriod||state.source._warmScope!==warmScope){trimSummaryCache(cache,warmPoints,null);state.source._warmScope=warmScope;}
    setSummaryScope(cache,needed);
    var pending=needed.filter(function(p){var k=key(p),row=cache[k];return !row||!completeSummary(row,sensors)&&Date.now()>=(state.rowRetryAt.get(k)||0);});
    queryProgress(0,'조회 중');
    for(var i=0;i<pending.length;i+=64){
      var batch=pending.slice(i,i+64).map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};}),result=await fetchTrendBatch(state.source,state.model,'step-times',batch,signal,[],sensors);
      if(!live())return;if(result.model_id!==state.model)throw Error('모델이 변경되었습니다. 조회를 다시 눌러주세요.');
      (result.wafers||[]).forEach(function(row){var k=JSON.stringify([row.date,row.wid]);storeSummary(cache,k,Array.isArray(row.summary_sensors)?mergeResidentSummary(cache[k],row,sensors.concat(state.differencePairs.map(differenceKey))):mergeSummary(cache[k],row),false);if(!completeSummary(row,sensors))state.rowRetryAt.set(k,Date.now()+10000);else state.rowRetryAt.delete(k);if(state.rowRetryAt.size>1000)state.rowRetryAt.delete(state.rowRetryAt.keys().next().value);});
      rememberSummarySensors(result.wafers||[],state.source,state.model);
      if(batch.some(function(p){return !cache[JSON.stringify([p.date,p.wid])];}))throw Error('일부 웨이퍼 응답이 누락되었습니다. 다시 조회하세요.');
      queryProgress(Math.min(i+64,pending.length)/pending.length*100,'조회 중');
    }
    if(!live())return;
    await loadDifferenceRows(needed,state.differencePairs.map(function(p){return p.slice();}),cache,state.source,state.model,signal,live);
    if(!live())return;
    // A request started before REF was cleared must not restore its old comparison.
    if(query.ref&&!state.ref){query.ref=null;reference=[];}
    state.residentScope=requestedScope;state.residentDataScope=requestedDataScope;state.appliedSelection=selectionAtStart;state.from=queryFrom;state.to=queryTo;state.loaded=true;state.display={model:state.model,current:current,reference:reference,from:state.from,to:state.to,recipe:query.recipe,equipments:query.equipments,groups:groups,cache:cache,ref:query.ref,useRef:query.useRef,independentRanges:query.independentRanges,selectionRanges:query.selectionRanges,rangeByWafer:query.rangeByWafer};
    updateChoices();renderRows();refreshRef();
    if(useInputs&&JSON.stringify(state.calendarRanges)===draftSignature){state.calendarDirty=false;renderCalendarRanges();}
    status('');queryProgress(100,'조회 완료');
    prefetchSummaries(warmPoints,state.source,state.model,controller,sensors);
  }catch(e){if(live()){queryProgress();status('조회 실패: '+e.message+(get('rows').dataset.previousResult?' · 이전 조회 결과를 표시합니다.':''));}}finally{if(live()){get('query').disabled=false;state.host.removeAttribute('aria-busy');}}
}
// One-dimensional DBSCAN: classify only values outside every density-connected cluster.
function clusterOutliers(values){
  var sorted=values.map(function(v,i){return {value:v,index:i};}).filter(function(p){return typeof p.value==='number'&&isFinite(p.value);}).sort(function(a,b){return a.value-b.value||a.index-b.index;}),n=sorted.length;
  if(n<5)return {eligible:false,outliers:[],count:n};
  function quantile(p){var position=(n-1)*p,i=Math.floor(position),f=position-i;return sorted[i].value*(1-f)+sorted[Math.min(n-1,i+1)].value*f;}
  var epsilon=Math.max((quantile(.75)-quantile(.25))*.3,Math.abs(quantile(.5))*.01,1e-9),minimum=Math.max(3,Math.ceil(n*.05)),left=0,right=0,windows=[],prefix=[0];
  for(var i=0;i<n;i++){
    while(sorted[i].value-sorted[left].value>epsilon)left++;
    while(right+1<n&&sorted[right+1].value-sorted[i].value<=epsilon)right++;
    windows.push([left,right]);prefix.push(prefix[i]+(right-left+1>=minimum?1:0));
  }
  if(!prefix[n])return {eligible:false,outliers:[],count:n,epsilon:epsilon,minimum:minimum};
  return {eligible:true,count:n,epsilon:epsilon,minimum:minimum,outliers:sorted.filter(function(p,i){return prefix[windows[i][1]+1]===prefix[windows[i][0]];}).map(function(p){return p.index;})};
}
function clusterCandidate(points,cache,sensor,phase){
  var recipes=new Map(),outliers=new Set(),valid=0,assessed=0;
  points.forEach(function(p){var v=phaseValue(cache[key(p)],sensor,phase,'mean');if(typeof v!=='number'||!isFinite(v))return;valid++;var recipe=p.recipe||'';if(!recipes.has(recipe))recipes.set(recipe,[]);recipes.get(recipe).push({point:p,value:v});});
  recipes.forEach(function(rows){var result=clusterOutliers(rows.map(function(row){return row.value;}));if(!result.eligible)return;assessed+=rows.length;result.outliers.forEach(function(i){outliers.add(selectionKey(rows[i].point));});});
  return {sensor:sensor,phase:phase,points:points,outliers:outliers,count:outliers.size,valid:valid,assessed:assessed,excluded:points.length-assessed};
}
// Compare like-for-like recipes against REF; scale by REF variability, never sensor units.
function offsetCandidate(points,references,cache,sensor,phase){
  var recipes=new Map(),valid=0,assessed=0,totalScore=0,totalOffset=0,comparisons=[];
  function collect(list,name){list.forEach(function(p){var v=phaseValue(cache[key(p)],sensor,phase,'mean');if(typeof v!=='number'||!isFinite(v))return;var recipe=p.recipe||'';if(!recipes.has(recipe))recipes.set(recipe,{current:[],reference:[]});recipes.get(recipe)[name].push(v);if(name==='current')valid++;});}
  collect(points,'current');collect(references,'reference');
  recipes.forEach(function(group,recipe){
    if(!group.current.length||!group.reference.length)return;
    // Average using scaled values to avoid overflow for large finite sensor values.
    function mean(values){return values.reduce(function(sum,v){return sum+v/values.length;},0);}
    var baseline=mean(group.reference),current=mean(group.current),deviation=Math.abs(current-baseline);
    var spread=0;group.reference.forEach(function(v){spread=Math.hypot(spread,(v-baseline)/Math.sqrt(group.reference.length));});
    var scale=Math.max(spread,Math.abs(baseline)*.01,1e-9),ratio=deviation/scale,score=ratio===Infinity?1:ratio/(1+ratio),count=group.current.length;
    totalScore+=score*count;totalOffset+=deviation*count;assessed+=count;
    comparisons.push({recipe:recipe,referenceMean:baseline,analysisMean:current,signedOffset:current-baseline,absoluteOffset:deviation,scale:scale,score:score,referenceCount:group.reference.length,analysisCount:count});
  });
  return {sensor:sensor,phase:phase,points:points,outliers:new Set(),score:assessed?totalScore/assessed:0,offset:assessed?totalOffset/assessed:0,comparisons:comparisons.sort(function(a,b){return a.recipe.localeCompare(b.recipe,undefined,{numeric:true});}),valid:valid,assessed:assessed,excluded:points.length-assessed};
}
function compareOffsets(a,b){return b.score-a.score||a.equipment.localeCompare(b.equipment)||String(a.chamber).localeCompare(String(b.chamber),undefined,{numeric:true})||String(phaseId(a.phase)).localeCompare(String(phaseId(b.phase)))||a.sensor.localeCompare(b.sensor);}
function comparePhaseOrder(a,b){var order=phaseCatalog().map(phaseId);return order.indexOf(phaseId(a.phase))-order.indexOf(phaseId(b.phase))||compareOffsets(a,b);}
function addPhaseOffset(buckets,candidate){
  var phase=phaseId(candidate.phase),top=buckets.get(phase)||[],index=top.findIndex(function(item){return item.sensor===candidate.sensor;});
  if(index>=0){if(compareOffsets(candidate,top[index])>=0)return;top[index]=candidate;}else top.push(candidate);
  top.sort(compareOffsets);if(top.length>3)top.length=3;buckets.set(phase,top);
}
function phaseOffsetResults(buckets,phases){
  return phases.flatMap(function(phase){return (buckets.get(phaseId(phase))||[]).map(function(item,index){item.offsetRank=index+1;return item;});});
}
async function rankPhaseOffsets(points,references,cache,sensors,phases,signal){
  var groups=new Map(),refs=new Map(),buckets=new Map(),evaluated=0,eligible=0;
  function group(list,map){list.forEach(function(p){var k=JSON.stringify([eq(p),p.chamber]);if(!map.has(k))map.set(k,[]);map.get(k).push(p);});}
  group(points,groups);group(references,refs);
  var grouped=Array.from(groups.entries());
  for(var g=0;g<grouped.length;g++)for(var pi=0;pi<phases.length;pi++)for(var si=0;si<sensors.length;si++){
    if(signal&&signal.aborted)throw new Error('분석이 취소되었습니다.');
    var candidate=offsetCandidate(grouped[g][1],refs.get(grouped[g][0])||[],cache,sensors[si],phases[pi]);candidate.equipment=eq(grouped[g][1][0]);candidate.chamber=grouped[g][1][0].chamber;evaluated++;if(candidate.assessed)eligible++;
    if(candidate.assessed&&candidate.score>0)addPhaseOffset(buckets,candidate);
    if(evaluated%12===0)await new Promise(function(resolve){setTimeout(resolve,0);});
  }
  return {top:phaseOffsetResults(buckets,phases),evaluated:evaluated,eligible:eligible};
}
// Compare chamber means only within the same recipe; normalize by within-chamber spread.
function chamberOffsetCandidate(points,cache,sensor,phase){
  var recipes=new Map(),eligiblePoints=[],scores=new Map();
  function mean(values){return values.reduce(function(sum,v){return sum+v/values.length;},0);}
  function median(values){values=values.slice().sort(function(a,b){return a-b;});var m=Math.floor(values.length/2);return values.length%2?values[m]:values[m-1]/2+values[m]/2;}
  points.forEach(function(p){var v=phaseValue(cache[key(p)],sensor,phase,'mean');if(typeof v!=='number'||!isFinite(v))return;var r=p.recipe||'',g=JSON.stringify([eq(p),p.chamber]);if(!recipes.has(r))recipes.set(r,new Map());var groups=recipes.get(r);if(!groups.has(g))groups.set(g,{equipment:eq(p),chamber:p.chamber,values:[],points:[]});groups.get(g).values.push(v);groups.get(g).points.push(p);});
  recipes.forEach(function(groups){
    if(groups.size<2)return;
    var stats=Array.from(groups.entries()).map(function(entry){var g=entry[1],m=mean(g.values),spread=0;g.values.forEach(function(v){spread=Math.hypot(spread,(v-m)/Math.sqrt(g.values.length));});eligiblePoints=eligiblePoints.concat(g.points);return {id:entry[0],equipment:g.equipment,chamber:g.chamber,mean:m,spread:spread,count:g.values.length};});
    stats.forEach(function(g){var peers=stats.filter(function(other){return other.id!==g.id;}),baseline=median(peers.map(function(other){return other.mean;})),delta=Math.abs(g.mean-baseline),spread=Math.max(g.spread,median(peers.map(function(other){return other.spread;}))),scale=Math.max(spread,Math.abs(baseline)*.01,Math.abs(g.mean)*.01,1e-9),ratio=delta/scale,score=isFinite(ratio)?ratio/(1+ratio):1,weight=Math.min(g.count,peers.reduce(function(n,other){return n+other.count;},0));
      if(!scores.has(g.id))scores.set(g.id,{equipment:g.equipment,chamber:g.chamber,total:0,offset:0,weight:0});var item=scores.get(g.id);item.total+=score*weight;item.offset+=delta*weight;item.weight+=weight;
    });
  });
  var ranked=Array.from(scores.values()).map(function(g){return {equipment:g.equipment,chamber:g.chamber,score:g.total/g.weight,offset:g.offset/g.weight};}).sort(function(a,b){return b.score-a.score||a.equipment.localeCompare(b.equipment)||String(a.chamber).localeCompare(String(b.chamber),undefined,{numeric:true});}),best=ranked[0];
  var groups=new Map();eligiblePoints.forEach(function(p){if(!groups.has(eq(p)))groups.set(eq(p),[]);groups.get(eq(p)).push(p.chamber);});
  return {sensor:sensor,phase:phase,points:eligiblePoints,groups:Array.from(groups.entries()).map(function(g){return {equipment:g[0],chambers:sortedChambers(g[1])};}),outliers:new Set(),equipment:best?best.equipment:'',chamber:best?best.chamber:'',score:best?best.score:0,offset:best?best.offset:0,assessed:eligiblePoints.length,excluded:points.length-eligiblePoints.length,chambers:ranked};
}
function maxDifferenceChambers(candidate){
  var chambers=candidate.chambers||[],maximum=chambers.length?chambers[0].score:0;
  return chambers.filter(function(chamber){return maximum>.5&&Math.abs(chamber.score-maximum)<=1e-12;});
}
async function rankChamberOffsets(points,cache,sensors,phases,signal){
  var buckets=new Map(),evaluated=0;
  for(var pi=0;pi<phases.length;pi++)for(var si=0;si<sensors.length;si++){
    if(signal&&signal.aborted)throw new Error('분석이 취소되었습니다.');
    var candidate=chamberOffsetCandidate(points,cache,sensors[si],phases[pi]);evaluated++;
    // Require a difference larger than both ordinary within-chamber variation and 1% of level.
    if(candidate.assessed&&candidate.score>.5)addPhaseOffset(buckets,candidate);
    if(evaluated%12===0)await new Promise(function(resolve){setTimeout(resolve,0);});
  }
  return {top:phaseOffsetResults(buckets,phases),evaluated:evaluated};
}
var previewHosts=new Set();
function cancelOverviewPreview(host){var tip=document.getElementById('fa-wafer-tooltip');if(tip&&tip._owner&&host&&host.contains(tip._owner))hideWaferTooltip();if(host&&host._phasePreviewCancel)host._phasePreviewCancel();}
async function renderOverviewPreview(host,selection,source,options){
  var chamberCompare=!!(options&&options.chamberCompare);
  cancelOverviewPreview(host);css();
  var controller=new AbortController(),observer=null,frame=null,rows=[];host._phasePreviewCancel=function(){controller.abort();if(observer)observer.disconnect();if(frame!==null)cancelAnimationFrame(frame);rows.forEach(function(row){if(row.pointMap)row.pointMap.clear();row.display=null;row.segments=[];if(row.plot)row.plot.replaceChildren();});rows=[];if(phaseSections)phaseSections.clear();phaseSections=null;ranked=null;detailTargets=[];if(source._phasePreviewCache&&memoryBytes(source._phasePreviewCache.rows,summaryLimit(true))>summaryLimit(true))delete source._phasePreviewCache;previewHosts.delete(host);host._analysisCache=null;host.replaceChildren();host._phasePreviewCancel=null;};
  previewHosts.add(host);
  function live(){return !controller.signal.aborted&&host.isConnected;}
  host.hidden=false;host.innerHTML='';host.setAttribute('aria-busy','true');
  var heading=document.createElement('h2');heading.textContent=chamberCompare?'챔버 비교 분석 · 단계별 상위 3개 센서':'공정 단계별 분석 · 단계별 상위 3개 센서';heading.style.cssText='font-size:17px;margin:12px 0';host.appendChild(heading);
  var phaseControls=document.createElement('div');phaseControls.className='phase-preview-phase-controls';phaseControls.setAttribute('role','group');phaseControls.setAttribute('aria-label','분석할 공정 구간');phaseControls.style.cssText='display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:10px 0 14px';host.appendChild(phaseControls);
  function selectedPhases(){var catalog=phaseCatalog(),selected=source._overviewPreviewPhase||'supply';if(!catalog.some(function(phase){return phaseId(phase)===selected;}))selected='supply';return catalog.filter(function(phase){return phaseId(phase)===selected;});}
  function phaseChoices(){
    phaseControls.textContent='';var label=document.createElement('strong');label.textContent='공정 구간';label.style.fontSize='13px';phaseControls.appendChild(label);
    var catalog=phaseCatalog(),selected=selectedPhases();
    function button(label,id,active,color,choose){var button=document.createElement('button');button.type='button';button.className='btn soft phase-preview-phase';button.dataset.phase=id;button.textContent=label;button.setAttribute('aria-pressed',String(active));button.style.cssText='padding:8px 14px;font-size:13px;border:1px solid '+(active?color:'var(--line,#cbd5e1)')+';background:'+(active?color:'var(--panel,#fff)')+';color:'+(active?'#fff':'var(--txt,#334155)');button.onclick=function(){if(!live()||active)return;choose();phaseChoices();showPhase();};phaseControls.appendChild(button);}
    catalog.forEach(function(phase){var id=phaseId(phase),active=selected.some(function(p){return phaseId(p)===id;});button(phase[1],id,active,phase[2],function(){source._overviewPreviewPhase=id;});});
  }
  phaseChoices();
  var message=document.createElement('p');message.className='muted phase-preview-status';message.setAttribute('role','status');message.style.cssText='font-size:12px;margin:8px 0';message.textContent='선택구간의 실측값을 불러오는 중…';host.appendChild(message);
  var charts=document.createElement('div');charts.className='phase-preview-charts';host.appendChild(charts);
  var model=source.model_id,analysis=selection&&selection.analysis,reference=chamberCompare?null:selection&&selection.reference;
  var detailTargets=[];
  var points=sortPoints(Array.from(new Map((analysis&&analysis.points||[]).filter(function(p){return p.wafer_id&&eq(p)&&p.chamber&&isFinite(time(p));}).map(function(p){return [selectionKey(p),p];})).values())),ref=sortPoints(Array.from(new Map((reference&&reference.points||[]).map(function(p){return [selectionKey(p),p];})).values()));
  var scopes=new Set(points.map(function(p){return JSON.stringify([eq(p),p.chamber,p.recipe]);}));ref=ref.filter(function(p){return scopes.has(JSON.stringify([eq(p),p.chamber,p.recipe]));});
  // Capture the original transfer; later range changes cancel this preview.
  var snapshot={analysis:{points:points.slice(),timeSegments:analysis&&analysis.timeSegments?analysis.timeSegments.map(function(r){return r.slice();}):undefined},reference:reference&&ref.length?Object.assign({},reference,{points:ref.slice()}):undefined};
  function detail(){if(!live())return;if(!setSelection(snapshot,model)){message.textContent='선택한 분석 구간과 기준 구간을 확인하세요.';return;}applyPreviewTargets(detailTargets);w.switchView('full-analysis');}
  function addDetail(){var button=document.createElement('button');button.type='button';button.className='btn primary phase-preview-detail';button.textContent='상세분석';button.style.cssText='margin:12px 0;padding:10px 18px;font-size:14px';button.onclick=detail;host.appendChild(button);}
  var phaseSections=null,ranked=null,phaseReady=false;
  function showPhase(){
    if(!live()||!phaseReady||!phaseSections||!ranked)return;
    hideWaferTooltip();var selected=selectedPhases(),ids=new Set(selected.map(phaseId));
    detailTargets=ranked.top.filter(function(item){return ids.has(phaseId(item.phase));});
    // Retain each phase's graph nodes and controls; switching never starts a query or ranking.
    charts.replaceChildren.apply(charts,selected.map(function(phase){return phaseSections.get(phaseId(phase));}).filter(Boolean));
    rows.forEach(function(row){if(row.plot.isConnected)drawRow(row);});
    message.textContent=!sensors.length?'즐겨찾기 항목을 선택해 주세요.':detailTargets.length?'단계별 상위 3개 센서 · 총 '+detailTargets.length+'개 · '+selected.map(function(phase){return phase[1];}).join(' → '):chamberCompare?'같은 레시피로 비교 가능한 챔버가 없거나 유의한 오프셋 차이가 없습니다.':'비교 가능한 기준 구간이 없거나 기준 구간과 차이가 없습니다. 기준 구간을 선택해 주세요.';
    if(!chamberCompare&&reference&&!ref.length)message.textContent+=' · 같은 설비·챔버·레시피 기준 구간 없음';
  }
  try{
    if(!points.length)throw Error('분석 구간을 먼저 선택하세요.');
    if(chamberCompare&&new Set(points.map(function(p){return JSON.stringify([eq(p),p.chamber]);})).size<2)throw Error('비교할 챔버를 2개 이상 선택하세요.');
    await prepareCustomPhases();if(!live())return;
    phaseChoices();var phases=phaseCatalog();
    if(!phases.length){message.textContent='분석할 공정 구간을 선택해 주세요.';return;}
    var response=await fetch('/api/full-analysis/revision',{signal:controller.signal,cache:'no-store'}),revision=response.ok?await response.json():null;
    if(!live())return;if(revision&&revision.model_id!==model)throw Error('모델이 변경되었습니다. 종합 산점도를 다시 조회하세요.');
    var catalog=revision&&revision.sensors;if(!catalog){var catalogResponse=await fetch('/api/sensors',{signal:controller.signal});if(!catalogResponse.ok)throw Error('센서 목록을 불러오지 못했습니다.');catalog=await catalogResponse.json();}
    if(!live())return;
    var token=revision&&revision.revision||String(Date.now()),cached=source._phasePreviewCache;
    if(!cached||cached.model!==model||cached.revision!==token){cached={model:model,revision:token,rows:state.model===model&&state.dataRevision===token&&state.source?state.source._stepTimingRows:{}};source._phasePreviewCache=cached;}
    host._analysisCache=cached.rows;
    var previewOverrides=loadFavorites(model),previewIo=new Set(catalog.io||[]),previewSensors=unique((catalog.recon_sensors||[]).concat(catalog.input_sensors||[],catalog.all_sensors||[],Object.keys(previewOverrides))).filter(function(name){return name!==DURATION&&!previewIo.has(name)&&favoriteSelected(name,catalog,previewOverrides);});
    var cache=cached.rows,all=Array.from(new Map(points.concat(ref).map(function(p){return [key(p),p];})).values()),pending=all.filter(function(p){return !cache[key(p)]||!completeSummary(cache[key(p)],previewSensors);});
    setSummaryScope(cache,all.concat(state.display&&state.display.cache===cache?state.display.current.concat(state.display.reference):[]));
    for(var i=0;i<pending.length;i+=64){
      if(!live())return;message.textContent='실측값 조회 중 '+Math.min(i+64,pending.length)+' / '+pending.length+'매';
      var batch=pending.slice(i,i+64).map(function(p){return {date:p.date||stamp(p).slice(0,10),wid:p.wafer_id};}),result=await fetchTrendBatch(source,model,'step-times',batch,controller.signal,[],previewSensors);
      if(!live())return;if(result.model_id!==model)throw Error('모델이 변경되었습니다. 종합 산점도를 다시 조회하세요.');
      (result.wafers||[]).forEach(function(row){var k=JSON.stringify([row.date,row.wid]);storeSummary(cache,k,mergeSummary(cache[k],row),false);});if(batch.some(function(p){return !cache[JSON.stringify([p.date,p.wid])];}))throw Error('일부 웨이퍼 실측값이 누락되었습니다. 다시 시도하세요.');
    }
    var io=new Set(catalog.io||[]),names=new Set((catalog.recon_sensors||[]).concat(catalog.input_sensors||[],catalog.all_sensors||[]));points.forEach(function(p){Object.keys((((cache[key(p)]||{}).sensor_metrics||{}).mean)||{}).forEach(function(name){names.add(name);});});
    names.add(DURATION);var overrides=loadFavorites(model);
    var sensors=Array.from(names).filter(function(name){return !io.has(name)&&!/^\d+$/.test(name)&&favoriteSelected(name,catalog,overrides);}).sort();
    message.textContent=chamberCompare?'모든 단계의 챔버·센서별 오프셋 차이를 계산하는 중…':'모든 단계의 챔버·센서별 기준 구간 차이를 계산하는 중…';
    var ranked=chamberCompare?await rankChamberOffsets(points,cache,sensors,phases,controller.signal):await rankPhaseOffsets(points,ref,cache,sensors,phases,controller.signal);if(!live())return;detailTargets=ranked.top.slice();
    message.textContent=!sensors.length?'즐겨찾기 항목을 선택해 주세요.':ranked.top.length?'단계별 상위 3개 센서 · 총 '+ranked.top.length+'개 · '+phases.map(function(phase){return phase[1];}).join(' → ')+' 순서':'비교 가능한 기준 구간이 없거나 기준 구간과 차이가 없습니다. 기준 구간을 선택해 주세요.';
    if(chamberCompare)message.textContent=!sensors.length?'즐겨찾기 항목을 선택해 주세요.':ranked.top.length?'단계별 상위 3개 센서 · 총 '+ranked.top.length+'개 · 단계 안에서 정규화 차이가 큰 순서':'같은 레시피로 비교 가능한 챔버가 없거나 유의한 오프셋 차이가 없습니다.';
    if(!chamberCompare&&reference&&!ref.length)message.textContent+=' · 같은 설비·챔버·레시피 기준 구간 없음';
    var criteria=document.createElement('details');criteria.style.cssText='font-size:12px;margin:8px 0';var summary=document.createElement('summary');summary.textContent='선별 기준';criteria.appendChild(summary);var explanation=document.createElement('p');explanation.textContent='즐겨찾기 항목의 단계별 평균(소요시간은 단계별 합계)을 같은 설비·챔버·레시피의 기준 구간과 비교합니다. 차이 d=|분석 평균−기준 평균|, 기준 척도 s=max(기준 표준편차, |기준 평균|×1%, 0.000000001), 정규화 점수=d/(s+d)입니다. 0은 차이 없음, 1에 가까울수록 기준 대비 큰 차이를 뜻하며 이상 확률이 아닙니다. 여러 레시피는 비교 가능한 분석 웨이퍼 수로 점수를 가중 평균합니다. 단계마다 센서별로 차이가 가장 큰 설비·챔버를 대표로 고른 후 서로 다른 상위 3개 센서를 선정합니다. 가압·대기·공정·배출 순서로 구분하며 사용자 단계는 그 뒤에 표시합니다. 기준 실측값이 없는 항목과 차이가 0인 항목은 제외합니다. 순위는 표시용 축소 표본이 아닌 전체 유효 실측값으로 계산합니다.';if(chamberCompare)explanation.textContent='즐겨찾기 항목만 대상으로 선택한 챔버의 같은 레시피·단계·센서별 평균을 비교합니다. 2개이면 두 챔버 평균 차이, 3개 이상이면 각 챔버 평균과 나머지 챔버 평균들의 중앙값 차이를 계산합니다. 챔버 내부 표준편차 및 센서값 크기의 1% 중 큰 값으로 차이를 나누고 d/(s+d)로 0~1 정규화합니다. 같은 레시피끼리 비교한 점수를 표본 수로 가중 평균하며, 가장 벌어진 챔버 점수가 0.5를 초과한 단계·센서를 각 단계에서 차이가 큰 순서대로 서로 다른 상위 3개 센서까지 표시합니다. 기준 구간은 사용하지 않습니다. 이는 비교 순위이며 불량 확률이 아닙니다.';criteria.appendChild(explanation);if(chamberCompare)host.insertBefore(criteria,charts);
    var ranges=normalizeSelectionRanges(snapshot.analysis.timeSegments,points);if(!ranges)throw Error('분석 구간 정보가 올바르지 않습니다. 구간을 다시 선택하세요.');
    var phaseSections=new Map();
    phases.forEach(function(phase){
      var phaseKey=phaseId(phase),items=ranked.top.filter(function(item){return phaseId(item.phase)===phaseKey;}),group=document.createElement('section');group.className='phase-preview-group';group.dataset.phase=phaseKey;group.style.cssText='margin:16px 0;padding:12px;min-width:0;border:1px solid var(--line,#dbe2ec);border-radius:10px';
      var heading=document.createElement('h3');heading.className='phase-preview-group-title';heading.textContent=phase[1]+' · '+(items.length?'상위 '+items.length+'개 센서':'선정 센서 없음');heading.style.cssText='margin:0 0 10px;font-size:17px;color:'+phase[2];group.appendChild(heading);
      if(!items.length){var empty=document.createElement('p');empty.className='muted phase-preview-group-empty';empty.textContent=!sensors.length?'즐겨찾기 센서를 선택해 주세요.':chamberCompare?'비교 가능한 챔버가 없거나 유의한 차이가 없습니다.':'같은 설비·챔버·레시피의 기준 자료가 없거나 차이가 없습니다.';group.appendChild(empty);}
      phaseSections.set(phaseKey,group);charts.appendChild(group);
    });
    ranked.top.forEach(function(item,index){
      var matchingRef=ref.filter(function(p){return eq(p)===item.equipment&&p.chamber===item.chamber;}),display={preview:true,clusterOutliers:item.outliers,model:model,current:item.points,reference:matchingRef,useRef:matchingRef.length>0,groups:[{equipment:item.equipment,chambers:[item.chamber]}],cache:cache,phases:[item.phase],stat:'mean',chartType:'scatter',chartLayout:'overview',selectionRanges:ranges,rangeByWafer:{},from:local(time(points[0])),to:local(time(points[points.length-1])),ref:reference?{from:reference.from||stamp(ref[0]||{}),to:reference.to||stamp(ref[ref.length-1]||{})}:null};
      if(chamberCompare){display.reference=[];display.useRef=false;display.ref=null;display.groups=item.groups;display.chamberAnomalies=maxDifferenceChambers(item);}
      var row=rowsFor(display,[item.sensor])[0];row.display=display;row.id='preview:'+index;row.previewAxes=source._phasePreviewYAxes||(source._phasePreviewYAxes=new Map());row.previewAxisKey=JSON.stringify([chamberCompare?'chamber':'reference',model,item.equipment,item.chamber,item.phase,item.sensor,'mean']);
      var section=document.createElement('section');section.className='fa-row phase-preview-card';section.dataset.equipment=item.equipment;section.dataset.chamber=item.chamber;section.dataset.sensor=item.sensor;section.dataset.phase=phaseId(item.phase);section.dataset.offsetScore=item.score;section.dataset.offsetRank=item.offsetRank;
      var title=document.createElement('h3');title.style.cssText='font-size:14px;margin:0 0 6px';appendSensorHeading(title,item.sensor,(chamberCompare?item.offsetRank+'. 챔버 비교':item.equipment+' · '+chamberLabel(item.chamber))+' · '+item.phase[1]);section.appendChild(title);
      if(!chamberCompare)display.previewOffsets=item.comparisons;
      if(chamberCompare){
        var warning=document.createElement('strong');warning.className='phase-chamber-anomaly-summary';warning.style.cssText='display:inline-block;margin:4px 0 8px;padding:4px 8px;border:1px solid #fca5a5;border-radius:6px;background:#fef2f2;color:#b91c1c;font-size:13px';
        warning.textContent='! 비교 이상'+(display.chamberAnomalies.length>1?' (공동 최대)':'')+': '+display.chamberAnomalies.map(function(ch){return ch.equipment+' '+chamberLabel(ch.chamber);}).join(', ');warning.title='이 그래프에서 챔버 간 정규화 차이가 가장 큰 챔버입니다. 점수가 같은 경우 함께 표시합니다.';section.appendChild(warning);
      }

      row.note=document.createElement('span');row.note.className='muted';row.note.style.fontSize='12px';row.note.textContent='기준 대비 차이 '+item.score.toFixed(3)+' / 1 · 차이 순위 '+item.offsetRank+'위 · 평균 절대 차이 '+number(item.offset)+' · 비교 '+item.assessed+'매'+(item.excluded?' · 기준 미대응/값 없음 '+item.excluded+'매':'');if(chamberCompare)row.note.textContent='정규화 차이 '+item.score.toFixed(3)+' / 1 · 최대 차이 '+display.chamberAnomalies.map(function(ch){return ch.equipment+' '+chamberLabel(ch.chamber);}).join(', ')+' · 평균 절대 차이 '+number(item.offset)+' · 비교 '+item.assessed+'매';if(chamberCompare)section.appendChild(row.note);
      section.appendChild(yAxisControls(row));row.plot=document.createElement('div');row.plot.className='fa-chart-scroll';section.appendChild(row.plot);phaseSections.get(phaseId(item.phase)).appendChild(section);rows.push(row);drawRow(row);
    });
    if(typeof ResizeObserver!=='undefined'&&rows.length){var width=charts.clientWidth;observer=new ResizeObserver(function(){if(!live()){observer.disconnect();return;}if(charts.clientWidth===width)return;width=charts.clientWidth;if(frame!==null)cancelAnimationFrame(frame);frame=requestAnimationFrame(function(){frame=null;if(live())rows.forEach(function(row){row.drawn=false;if(row.plot.isConnected)drawRow(row);});});});observer.observe(charts);}
    phaseReady=true;showPhase();if(!chamberCompare)addDetail();
  }catch(error){if(live()){charts.textContent='';message.textContent='분석을 완료하지 못했습니다: '+error.message;var retry=document.createElement('button');retry.type='button';retry.className='btn soft phase-preview-retry';retry.textContent='다시 분석';retry.onclick=function(){renderOverviewPreview(host,snapshot,source,options);};host.appendChild(retry);if(points.length&&!chamberCompare)addDetail();}}
  finally{if(live())host.removeAttribute('aria-busy');}
}

function applyPreviewTargets(targets){
  if(!targets.length)return;
  state.detailTargets=targets.map(function(t){return {equipment:t.equipment,chamber:t.chamber,sensor:t.sensor,phase:t.phase.slice(),outliers:new Set(t.outliers)};});
  state.sensors=unique(targets.map(function(t){return t.sensor;}));state.sensorInitialized=true;state.phases=unique(targets.map(function(t){return phaseId(t.phase);}));
  var groups=new Map();targets.forEach(function(t){if(!groups.has(t.equipment))groups.set(t.equipment,[]);groups.get(t.equipment).push(t.chamber);state.yAxes.delete(yAxisKey({model:state.selection.model_id},t.sensor,'mean'));});
  state.equipments=Array.from(groups.keys());state.equipmentChambers={};groups.forEach(function(chambers,e){state.equipmentChambers[e]=sortedChambers(chambers);});state.equipmentInitialized=true;
  state.stat='mean';state.rowStats.clear();state.chartType='scatter';state.chartTypes.clear();state.chartLayout='overview';
  if(state.host){updateChoices();renderPhaseChoices();updateStats();updateChartLayout();}
}
function targetRows(display,sensors,phases,targets){
  if(!targets||!targets.length)return rowsFor(display,sensors);
  var groups=selectedGroups(display);
  var ranked=targets.flatMap(function(target,index){
    if(sensors.indexOf(target.sensor)<0||!phases.some(function(p){return phaseId(p)===phaseId(target.phase);})||!groups.some(function(g){return g.equipment===target.equipment&&g.chambers.indexOf(target.chamber)>=0;}))return [];
    function included(p){return eq(p)===target.equipment&&p.chamber===target.chamber;}
    var scoped=Object.assign({},display,{current:display.current.filter(included),reference:display.reference.filter(included),groups:[{equipment:target.equipment,chambers:[target.chamber]}],phases:[target.phase],clusterOutliers:target.outliers});
    var row=rowsFor(scoped,[target.sensor])[0];row.target=target;row.rank=index+1;row.targetDisplay=scoped;row.title=(index+1)+'. '+row.title+' · '+target.phase[1];return [row];
  });
  return ranked.concat(rowsFor(display,sensors.filter(function(sensor){return !targets.some(function(target){return target.sensor===sensor;});})));
}
function selectedGroups(display){
  if(display.groups)return display.groups.map(function(g){return Object.assign({},g,{chambers:sortedChambers(g.chambers)});}).filter(function(g){return g.chambers.length;});
  return unique(display.equipments||[]).map(function(e){return {equipment:e,chambers:sortedChambers((display.equipmentChambers||{})[e])};}).filter(function(g){return g.chambers.length;});
}
function rowsFor(display,sensors){
  var groups=selectedGroups(display);if(!groups.length)return [];
  // Partition the cohort once, shared by all selected sensor rows.
  function partition(points){var result=new Map();points.forEach(function(p){var scope=JSON.stringify([eq(p),p.chamber]);if(!result.has(scope))result.set(scope,[]);result.get(scope).push(p);});return result;}
  var current=partition(display.current),reference=partition(display.reference),segments=groups.flatMap(function(group){return group.chambers.map(function(ch){var scope=JSON.stringify([group.equipment,ch]),refs=reference.get(scope)||[];return {equipment:group.equipment,label:ch,points:current.get(scope)||[],ref:refs,refMissing:display.reference.length>0&&!refs.length};});});
  var title=groups.map(function(g){return g.equipment+' ('+g.chambers.map(chamberLabel).join(', ')+')';}).join(' → ')+(display.recipe?' · 레시피 '+display.recipe:'');
  return sensors.map(function(sensor){return {title:title,sensor:sensor,segments:segments};});
}
function prepare(row,display,stat,phases){
  var combined=stat==='combined'&&row.sensor!==DURATION;if(stat==='combined')stat='mean';
  var sets=[];
  row.segments.forEach(function(sg){if(display.useRef&&sg.ref.length)sets.push({segment:sg,ref:true,points:sg.ref});sets.push({segment:sg,ref:false,points:sg.points});});
  var signatures=phases.map(function(phase){var definition=Array.isArray(phase)?phase:state.customPhases.find(function(p){return p.id===phase;})||phase;return JSON.stringify([row.sensor,stat,definition]);});
  var combinedSignatures=phases.map(function(phase){return ['mean','max','min'].map(function(metric){return JSON.stringify([row.sensor,metric,phase]);});});
  sets.forEach(function(set){set.metrics=new Map();set.values=new Map();set.points.forEach(function(p){var values={},metrics={};phases.forEach(function(phase,i){var id=phaseId(phase);if(combined){metrics[id]=combinedValues(display.cache[key(p)],row.sensor,phase,combinedSignatures[i]);values[id]=metrics[id].mean;}else values[id]=memoPhaseValue(display.cache[key(p)],row.sensor,phase,stat,signatures[i]);});set.values.set(key(p),values);if(combined)set.metrics.set(key(p),metrics);});var sampled=thin(set.points,SCATTER_SAMPLE_LIMIT),anchors=[];if(!set.ref&&(display.selectionRanges||[]).length>1){var ordered=sortPoints(set.points);selectionRangeRuns(ordered,display.rangeByWafer).forEach(function(run){anchors.push(ordered[run.first],ordered[run.last]);});}if(display.clusterOutliers&&!set.ref)anchors=anchors.concat(thin(set.points.filter(function(p){return display.clusterOutliers.has(selectionKey(p));}),SCATTER_SAMPLE_LIMIT).points);set.sample=sortPoints(unique(sampled.points.concat(anchors)));set.thinned=set.sample.length<set.points.length;});
  sets.forEach(function(set){
    if(!set.ref&&display.independentRanges&&(display.selectionRanges||[]).length>1){set.rangeGroups=rangeSections(Object.assign({},display,{current:set.points})).map(function(part){var sampled=thin(part.display.current,SCATTER_SAMPLE_LIMIT);return {number:part.number,points:part.display.current,sample:sampled.points};});set.thinned=set.rangeGroups.some(function(group){return group.sample.length<group.points.length;});}
    else if(!set.ref&&(display.selectionRanges||[]).length>1){var samples={};set.sample.forEach(function(p){var n=selectionNumber(p,display);if(!samples[n])samples[n]=[];samples[n].push(p);});set.rangeGroups=rangeSections(Object.assign({},display,{current:set.points})).map(function(part){return {number:part.number,points:part.display.current,sample:samples[part.number]||[]};});}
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
  var axes=row.previewAxes||state.yAxes,axisKey=row.previewAxes?row.previewAxisKey:yAxisKey(row.display,row.sensor,row.display.stat),range=axes.get(axisKey),form=document.createElement('form');form.className='fa-controls fa-y-controls';
  form.setAttribute('aria-label',sensorLabel(row.sensor)+' Y축 범위');
  form.innerHTML='<label>Y축 최소 <input class="fa-y-min" type="number" step="any" placeholder="자동" style="width:100px"></label><label>최대 <input class="fa-y-max" type="number" step="any" placeholder="자동" style="width:100px"></label><button class="btn soft fa-y-apply" type="submit">축 적용</button><button class="btn soft fa-y-reset" type="button">Y축 자동</button><span class="fa-y-status muted" role="status"></span>';
  var a=form.querySelector('.fa-y-min'),b=form.querySelector('.fa-y-max'),message=form.querySelector('.fa-y-status');a.setAttribute('aria-label',sensorLabel(row.sensor)+' Y축 최솟값');b.setAttribute('aria-label',sensorLabel(row.sensor)+' Y축 최댓값');
  a.value=range?range.min:'';b.value=range?range.max:'';message.textContent=row.previewAxes?(range?'수동 범위 · 이 그래프와 기준 구간에 적용':'자동 범위'):(range?'수동 범위 · 모든 단계·설비·챔버·기준 구간에 공통 적용':'자동 범위 · 센서·통계값별 설정');
  function refresh(){if(row.previewAxes){row.drawn=false;drawRow(row);var next=yAxisControls(row);form.replaceWith(next);next.querySelector('.fa-y-apply').focus({preventScroll:true});return;}var zoom=!!form.closest('.fa-zoom');renderRows();if(zoom&&state.zoom)state.zoom.axis.querySelector('.fa-y-apply').focus();}
  form.onsubmit=function(event){event.preventDefault();if(!CUSTOM_PHASE_KEY){message.textContent='단계 저장을 준비하는 중입니다.';return;}try{if(!a.validity.valid||!b.validity.valid)throw Error('Y축 입력값을 확인해 주세요.');var next=parseYAxisRange(a.value,b.value);if(next){axes.set(axisKey,next);if(row.previewAxes&&axes.size>1000)axes.delete(axes.keys().next().value);}else axes.delete(axisKey);refresh();}catch(error){message.textContent=error.message;}};
  form.querySelector('.fa-y-reset').onclick=function(){axes.delete(axisKey);refresh();};return form;
}
function scrollSync(el){
  function apply(other){var range=Math.max(0,other.scrollWidth-other.clientWidth),left=state.scrollRatio*range;other._faSyncWidth=other.clientWidth;other._faSyncRange=range;if(Math.abs(other.scrollLeft-left)>1)other.scrollLeft=left;other._faSyncLeft=other.scrollLeft;}
  el.addEventListener('scroll',function(){if(!el.isConnected||!el.clientWidth)return;var range=el.scrollWidth-el.clientWidth;if(el._faSyncWidth!==el.clientWidth||el._faSyncRange!==range){apply(el);return;}if(el._faSyncLeft!=null&&Math.abs(el.scrollLeft-el._faSyncLeft)<=1)return;if(range<=0)return;state.scrollRatio=el.scrollLeft/range;var targets=Array.from(get('rows').querySelectorAll('.fa-chart-scroll'));if(state.zoom)targets.push(state.zoom.scroll);targets.forEach(function(other){if(other!==el)apply(other);});},{passive:true});el._faSyncApply=function(){apply(el);};apply(el);
}
function selectionNumber(p,display){var ranges=display.selectionRanges||[],number=(display.rangeByWafer||{})[selectionKey(p)];if(Number.isInteger(number)&&number>0&&number<=ranges.length)return number;var t=time(p);return ranges.findIndex(function(range){return t>=range[0]&&t<=range[1];})+1;}
function plotRegions(set,left,width){return set.rangeGroups.map(function(group,i,groups){return {number:group.number,points:group.points,sample:group.sample,left:left+i*width/groups.length,width:width/groups.length};});}
function rangeSections(display){
  var ranges=display.selectionRanges||[];
  if(ranges.length<2)return [{number:0,display:display}];
  if(display.independentRanges)return ranges.map(function(range,i){return {number:i+1,display:Object.assign({},display,{current:display.current.filter(function(p){return time(p)>=range[0]&&time(p)<=range[1];}),from:local(range[0]),to:local(range[1])})};});
  var buckets=ranges.map(function(){return [];});
  display.current.forEach(function(p){var number=selectionNumber(p,display);if(number>0)buckets[number-1].push(p);});
  return ranges.map(function(range,i){return {number:i+1,display:Object.assign({},display,{current:buckets[i],from:local(range[0]),to:local(range[1])})};});
}
function phaseLimits(prepared,phases){
  var limits={};phases.forEach(function(phase){var id=phaseId(phase),lo=Infinity,hi=-Infinity;function include(v){if(v!==null){lo=Math.min(lo,v);hi=Math.max(hi,v);}}
    prepared.sets.forEach(function(set){set.points.forEach(function(p){var pointKey=key(p),metrics=set.metrics&&set.metrics.get(pointKey);if(metrics){var values=metrics[id];include(values.mean);include(values.max);include(values.min);}else include(set.values.get(pointKey)[id]);});});limits[id]=[lo,hi];});return limits;
}
// Yield between SVG rows so scrolling and option changes can interrupt rendering.
var renderQueue=new Set(),renderFrame=null;
function cancelRowRendering(){
  if(renderFrame!==null)cancelAnimationFrame(renderFrame);
  renderFrame=null;renderQueue.clear();
}
function queueRowRendering(row){
  if(!row||row.drawn||!row.plot.isConnected)return;
  renderQueue.add(row);
  if(renderFrame===null)renderFrame=requestAnimationFrame(flushRowRendering);
}
function flushRowRendering(){
  renderFrame=null;
  // One chart per frame: a large SVG must not hold up all other charts and input.
  var row=renderQueue.values().next().value;
  if(row){renderQueue.delete(row);drawRow(row);}
  if(renderQueue.size)renderFrame=requestAnimationFrame(flushRowRendering);
}
// Include only this sensor's measured inputs, not other sensors added to the cache.
function rowRenderSignature(row){
  var d=row.display,sensor=row.sensor;
  function measured(p){var summary=d.cache[key(p)]||{},metrics=summary.sensor_metrics||{};
    // Response merges replace measured maps and retain untouched sensor maps.
    // Their WeakMap IDs avoid copying every step value into every render key.
    return [cacheId(p),key(p),stamp(p),p.recipe,p.chamber,eq(p),summary.missing,cacheId(summary.valve_phases),cacheId(summary.step_timing),
      ['mean','min','std','count'].map(function(stat){return cacheId((metrics[stat]||{})[sensor]);}),cacheId((summary.peaks||{})[sensor])];
  }
  return JSON.stringify([row.title,row.target,row.display.stat,d.chartType,d.chartLayout,d.showTrend,d.model,d.recipe,d.phases,state.customPhases,
    d.useRef,d.from,d.to,d.ref,d.selectionRanges,d.rangeByWafer,d.independentRanges,Array.from(d.clusterOutliers||[]),d.chamberAnomalies,
    state.yAxes.get(yAxisKey(d,sensor,d.stat)),get('rows').clientWidth,
    row.segments.map(function(segment){return [segment.equipment,segment.label,segment.refMissing,segment.points.map(measured),d.useRef?segment.ref.map(measured):[]];})]);
}
function renderRows(options){
  if(!state.display)return;hideWaferTooltip();renderPhaseLegend();
  var host=get('rows'),retained=host.dataset.previousResult?Array.from(host.children):[],observePlots=[],previous=state.renderedRows||new Map(),next=new Map();
  if(state.rowsHost!==host){cancelRowRendering();if(state.observer)state.observer.disconnect();state.observer=null;previous=new Map();state.rowsHost=host;}
  var phases=phaseCatalog().filter(function(p){return state.phases.indexOf(p[0])>=0;}),visibleSensors=state.optionQuery&&state.optionQuery.active?state.sensors.filter(function(name){return !state.optionQuery.pendingSensors.has(name);}):state.sensors,rows=targetRows(state.display,visibleSensors,phases,state.detailTargets).concat(rowsFor(state.display,state.differencePairs.map(differenceKey).filter(function(name){return !(state.optionQuery&&state.optionQuery.active&&state.optionQuery.pendingSensors.has(name));})));
  if(!phases.length||!rows.length){cancelRowRendering();if(state.observer)state.observer.disconnect();state.observer=null;state.renderedRows=new Map();if(state.zoom)state.zoom.close();host.innerHTML='<div class="fa-empty">센서, 단계, 챔버 또는 설비를 하나 이상 선택하세요.</div>';delete host.dataset.previousResult;host.style.pointerEvents='';updateChartTypes();renderPhaseLegend();return;}
  var snapshot=Object.assign({},state.display,{stat:state.stat,phases:phases,chartLayout:state.chartLayout,chartType:state.chartType,showTrend:state.showTrend}),active=new Set();
  rows.forEach(function(row){
    row.id=JSON.stringify(row.target?[row.sensor,row.target.equipment,row.target.chamber,phaseId(row.target.phase)]:[row.sensor,0]);active.add(row.id);row.statKey=rowStatKey(row,snapshot);row.chartTypeKey=chartTypeKey(snapshot,row.sensor,0);row.display=Object.assign({},snapshot,row.targetDisplay||{},{stat:state.rowStats.get(row.statKey)||state.stat,chartLayout:state.chartLayout,chartType:rowChartType(snapshot,row.sensor,0)});
    var existing=previous.get(row.id);if(existing&&options&&Array.isArray(options.appendSensors)&&!options.appendSensors.includes(row.sensor)){next.set(row.id,existing);return;}
    var signature=rowRenderSignature(row);
    if(existing&&existing.signature===signature){
      // Event handlers and tooltips retain this stable row object.
      Object.assign(existing,row);next.set(row.id,existing);observePlots.push(existing.plot);return;
    }
    if(existing){var retained={plot:existing.plot,section:existing.section,_plotHandlersBound:existing._plotHandlersBound,visible:existing.visible};Object.assign(existing,row,retained);row=existing;row.section.querySelector('.fa-row-head').remove();row.section.querySelector('.fa-y-controls').remove();}
    row.signature=signature;row.drawn=false;row.pointMap=new Map();
    var section=row.section||document.createElement('section');row.section=section;section.className='fa-row';section.dataset.sensor=row.sensor;section.dataset.rowId=row.id;section.dataset.chartType=row.display.chartType;section.dataset.stat=row.display.stat;if(row.target){section.dataset.equipment=row.target.equipment;section.dataset.chamber=row.target.chamber;section.dataset.phase=phaseId(row.target.phase);}var head=document.createElement('div');head.className='fa-row-head';
      appendSensorHeading(head,row.sensor,row.title+(row.sensor===DURATION?'':' · 원본 단위'));
      row.note=document.createElement('span');row.note.className='muted fa-row-note';row.note.textContent=row.segments.map(function(sg){return sg.equipment+' · '+chamberLabel(sg.label)+' '+sg.points.length+'매'+(snapshot.useRef?' / 기준 구간 '+sg.ref.length+'매':'')+(snapshot.useRef&&sg.refMissing?' (동일 설비·챔버 기준 구간 없음)':'');}).join(' · ');head.appendChild(row.note);
      var zoom=document.createElement('button');zoom.className='btn soft';zoom.textContent='크게 보기 · 이미지 저장';zoom.style.marginLeft='auto';zoom.onclick=function(){drawRow(row);zoomRow(row);};head.appendChild(zoom);head.appendChild(rowStatControl(row,'fa-row-stat-select'));head.appendChild(chartTypeToggle(row,'fa-row-type-toggle'));section.insertBefore(head,section.firstChild);section.insertBefore(yAxisControls(row),head.nextSibling);
      var plot=row.plot||document.createElement('div');plot.className='fa-chart-scroll';plot.textContent='실측 통계 준비 중…';plot.style.minHeight=(row.display.stat==='combined'&&row.display.chartType==='box'?448:408)+'px';section.appendChild(plot);row.plot=plot;plot._faRow=row;next.set(row.id,row);
      observePlots.push(plot);
  });
  previous.forEach(function(row,id){if(!next.has(id)){renderQueue.delete(row);if(state.observer)state.observer.unobserve(row.plot);row.section.remove();}});
  Array.from(host.children).forEach(function(child){if(!child.classList.contains('fa-row'))child.remove();});
  // Move only changed positions; unchanged SVGs remain connected and keep scroll.
  var cursor=host.firstChild;next.forEach(function(row){if(row.section!==cursor)host.insertBefore(row.section,cursor);cursor=row.section.nextSibling;});state.renderedRows=next;
  if(retained.length){retained.forEach(function(node){node.remove();});delete host.dataset.previousResult;host.style.pointerEvents='';var firstVisible=observePlots.find(function(plot){var r=plot.getBoundingClientRect();return r.width>0&&r.height>0&&r.bottom>=0&&r.top<=window.innerHeight;});if(firstVisible)drawRow(firstVisible._faRow);}
  if(!state.observer&&window.IntersectionObserver)state.observer=new IntersectionObserver(function(entries){entries.forEach(function(entry){var row=entry.target._faRow;if(!row)return;row.visible=entry.isIntersecting;if(row.visible)queueRowRendering(row);else renderQueue.delete(row);});},{rootMargin:'300px'});
  observePlots.forEach(function(plot){var row=plot._faRow;if(state.observer){state.observer.observe(plot);if(row.visible)queueRowRendering(row);}else queueRowRendering(row);if(state.zoom&&state.zoom.rowId===row.id){drawRow(row);state.zoom.update(row);}});
  if(state.zoom&&!active.has(state.zoom.rowId))state.zoom.close();updateChartTypes();updateStats();renderPhaseLegend();
}
// Allocate the full selected phase/chamber/REF layout inside the viewport.
function chartGeometry(available,phaseCount,sets,mode){
  var g={axis:58,chamber:300,phaseGap:26,setGap:18,refGap:12,equipmentGap:26,end:12};
  var weights=sets.map(function(set){var source=set.ref?sets.find(function(other){return !other.ref&&other.segment===set.segment;}):null;return 1/Math.max(1,source&&source.rangeGroups?source.rangeGroups.length:1);}),columns=weights.reduce(function(total,weight){return total+weight;},0);
  function spacing(){var n=g.axis;sets.forEach(function(set,i){if(i)n+=set.segment===sets[i-1].segment?g.refGap:g.setGap;if(i&&set.segment.equipment!==sets[i-1].segment.equipment)n+=g.equipmentGap;});return n;}
  function overhead(){return phaseCount*spacing()+(phaseCount-1)*g.phaseGap+g.end;}
  if(mode==='overview'){
    var scale=Math.min(1,available*.4/Math.max(1,overhead()));['axis','phaseGap','setGap','refGap','equipmentGap','end'].forEach(function(k){g[k]*=scale;});
    g.chamber=(available-overhead())/Math.max(1,phaseCount*columns);
  }else if(mode!=='detail')g.chamber=Math.max(300,(available-overhead())/Math.max(1,phaseCount*sets.length));
  // REF occupies one selected interval in every layout, including overview and zoom.
  g.widths=weights.map(function(weight){return g.chamber*weight;});
  g.width=overhead()+phaseCount*g.widths.reduce(function(total,width){return total+width;},0);return g;
}
function compactText(text,width){var count=Math.max(1,Math.floor(width/7));return text.length>count?text.slice(0,Math.max(0,count-1))+'…':text;}
function bindRowInteractions(row){
  function open(event){var point=event.target.closest('[data-fa-wafer]');if(!point)return;hideWaferTooltip();var p=row.pointMap.get(point.getAttribute('data-fa-wafer'));if(p)openWaferInDetail(encodeURIComponent(p.wafer_id),p.date||stamp(p).slice(0,10),false,null,eq(p));}
  bindWaferTooltip(row.plot,function(){return row;});
  if(!row._plotHandlersBound){row.plot.addEventListener('click',open);row.plot.addEventListener('keydown',function(event){if(event.key==='Enter'||event.key===' '){event.preventDefault();open(event);}});if(!row.display.preview)scrollSync(row.plot);row._plotHandlersBound=true;}
}
function movingTrend(values,groups){
  var result=new Array(values.length).fill(null),start=0;
  function valid(value){return typeof value==='number'&&isFinite(value);}
  while(start<values.length){
    if(!valid(values[start])){start++;continue;}
    var end=start;while(end<values.length&&valid(values[end])&&(!groups||groups[end]===groups[start]))end++;
    var left=start,right=start,sum=0;
    for(var i=start;i<end;i++){
      var a=Math.max(start,i-2),b=Math.min(end,i+3);
      while(right<b)sum+=values[right++];while(left<a)sum-=values[left++];
      result[i]=sum/(right-left);
    }
    start=end;
  }
  return result;
}
function drawRow(row){
  if(row.drawn||!row.plot.isConnected)return;row.drawn=true;
  var d=row.display,prepared=prepare(row,d,d.stat,d.phases),cache=d.cache,combined=d.stat==='combined'&&row.sensor!==DURATION,H=combined&&d.chartType==='box'?440:400,T=combined?108:68,B=combined&&d.chartType==='box'?84:60,svg='',x=0,points=new Map(),boxThinned=false;row.pointMap=points;
  var previewOffsets=d.previewOffsets||[];
  var available=row.plot.clientWidth||Math.max(320,(state.host?state.host.querySelector('.fa-workspace').clientWidth:1000)-22),geometry=chartGeometry(available,d.phases.length,prepared.sets,d.chartLayout),AX=geometry.axis,GAP=geometry.phaseGap;
  var overview=d.chartLayout==='overview',setGap=geometry.setGap,refGap=geometry.refGap,equipmentGap=geometry.equipmentGap;
  var limits=phaseLimits(prepared,d.phases),labelOffset=combined&&d.chartType==='box'?18:0;
  if(combined){
    if(d.chartType==='box')svg+='<text class="fa-range-legend" x="10" y="86" font-size="14" font-weight="700" fill="var(--txt,#0f172a)">평균 · 최대 · 최소 분포</text>';
    else svg+='<g class="fa-range-legend" aria-label="채운 위쪽 삼각형은 최대, 채운 원은 평균, 채운 아래쪽 삼각형은 최소"><line x1="16" x2="16" y1="66" y2="94" stroke="var(--txt-dim,#64748b)" stroke-width="1"/><polygon data-stat="max" points="16,62 12,68 20,68" fill="var(--txt-dim,#64748b)" stroke="none"/><polygon data-stat="min" points="12,92 20,92 16,98" fill="var(--txt-dim,#64748b)" stroke="none"/><circle data-stat="mean" cx="16" cy="80" r="3.5" fill="var(--txt-dim,#64748b)" stroke="none"/><text x="30" y="69" font-size="11" fill="var(--txt-dim,#64748b)">최대</text><text x="30" y="84" font-size="11" font-weight="700" fill="var(--txt,#0f172a)">평균</text><text x="30" y="99" font-size="11" fill="var(--txt-dim,#64748b)">최소</text></g>';
    svg+='<style>.fa-range-wafer:hover .fa-range-stem,.fa-range-wafer:focus .fa-range-stem{stroke-opacity:.9;stroke-width:2}</style>';
  }
  d.phases.forEach(function(phase,pi){
    var phaseKey=phase[0],lo=limits[phaseKey][0],hi=limits[phaseKey][1];
    if(!isFinite(lo)){lo=0;hi=1;}var padding=(hi-lo)*.08||Math.max(Math.abs(lo)*.05,1);lo-=padding;hi+=padding;
    var manual=d.preview?(row.previewAxes&&row.previewAxes.get(row.previewAxisKey)):state.yAxes.get(yAxisKey(d,row.sensor,d.stat));if(manual){lo=manual.min;hi=manual.max;}
    function y(v){return T+(1-(v-lo)/(hi-lo))*(H-T-B);}
    if(pi){svg+='<line x1="'+(x+GAP/2)+'" x2="'+(x+GAP/2)+'" y1="4" y2="'+(H-8)+'" stroke="var(--line,#ccc)"/>';x+=GAP;}
    svg+='<g class="fa-stage" data-phase="'+phaseKey+'" data-y-min="'+lo+'" data-y-max="'+hi+'">';
    var axis=x;for(var tick=0;tick<=4;tick++){var v=lo+(hi-lo)*tick/4,label=number(v);svg+='<text x="'+(axis+AX-5)+'" y="'+(y(v)+4)+'" font-size="11" text-anchor="end"'+(overview&&label.length*7>AX-6?' textLength="'+Math.max(1,AX-6)+'" lengthAdjust="spacingAndGlyphs"':'')+' fill="var(--txt-dim,#64748b)"><title>'+esc(label)+'</title>'+esc(label)+'</text>'; }
    x+=AX;var phaseStart=x,lastEquipment=null;
    prepared.sets.forEach(function(set,si){
      if(si)x+=set.segment===prepared.sets[si-1].segment?refGap:setGap;var left=x,width=geometry.widths[si],patterns=unique(set.points.map(function(p){return stepRange(positiveSteps(cache[key(p)],phase));})),rangeText=patterns.join(' / ')||'스텝 구간 없음',rangeLabel=rangeText;
      if(set.segment.equipment!==lastEquipment){
        if(lastEquipment!==null){svg+='</g>';left+=equipmentGap;x=left;svg+='<line class="fa-equipment-break" x1="'+(left-equipmentGap/2)+'" x2="'+(left-equipmentGap/2)+'" y1="25" y2="'+(H-B)+'" stroke="var(--txt-dim,#94a3b8)" stroke-dasharray="5 4"/>';}
        lastEquipment=set.segment.equipment;
        var equipmentWidth=width;for(var ei=si+1;ei<prepared.sets.length&&prepared.sets[ei].segment.equipment===lastEquipment;ei++)equipmentWidth+=geometry.widths[ei]+(prepared.sets[ei].segment===prepared.sets[ei-1].segment?refGap:setGap);
        var nameWidth=Math.max(1,equipmentWidth-8),fitName=overview&&lastEquipment.length*9>nameWidth;
        svg+='<g class="fa-equipment-block" data-equipment="'+esc(lastEquipment)+'"><text class="fa-equipment-label" x="'+(left+4)+'" y="34" font-size="12" font-weight="700"'+(fitName?' textLength="'+nameWidth+'" lengthAdjust="spacingAndGlyphs"':'')+' fill="var(--txt-dim,#64748b)"><title>'+esc(lastEquipment)+'</title>'+esc(lastEquipment)+'</text>';
      }
      svg+='<g class="fa-chamber-segment" data-equipment="'+esc(set.segment.equipment)+'" data-chamber="'+esc(set.segment.label)+'" data-reference="'+set.ref+'">';
      svg+='<rect class="fa-plot-bounds" x="'+left+'" y="'+T+'" width="'+width+'" height="'+(H-T-B)+'" fill="'+(set.ref?'var(--panel-2,#eaf0ff)':'none')+'" stroke="'+(set.ref?chamberColor(set.segment.label):'none')+'"'+(set.ref?' stroke-dasharray="4 3"':'')+' pointer-events="none"/>';
      var anomaly=!set.ref&&(d.chamberAnomalies||[]).find(function(ch){return ch.equipment===set.segment.equipment&&ch.chamber===set.segment.label;}),chamberName=chamberLabel(set.segment.label)+(set.ref?' 기준 구간':''),chamberTitle=chamberName+(anomaly?' · 비교 이상 (챔버 간 정규화 차이 최대)':'');
      if(anomaly)svg+='<g class="fa-chamber-anomaly-badge" role="img" aria-label="'+esc(set.segment.equipment+' '+chamberTitle)+'" transform="translate('+(left+4)+',43)"><title>'+esc(chamberTitle)+'</title><circle cx="6" cy="6" r="6" fill="#dc2626"/><text x="6" y="9.5" text-anchor="middle" font-size="10" font-weight="800" fill="#fff">!</text></g>';
      svg+='<text class="fa-chamber-label'+(anomaly?' fa-chamber-anomaly-label':'')+'" x="'+(left+(anomaly?20:4))+'" y="55" font-size="11" font-weight="'+(anomaly?'800':'600')+'" fill="'+(anomaly?'#b91c1c':chamberColor(set.segment.label))+'"><title>'+esc(chamberTitle)+'</title>'+esc(overview?compactText(chamberName,width-(anomaly?24:8)):chamberName)+'</text>';
      svg+='<text class="fa-step-range" x="'+(left+width/2)+'" y="'+(H-B+17+labelOffset)+'" font-size="11" text-anchor="middle" fill="var(--txt-dim,#64748b)"><title>'+esc(rangeText)+'</title>'+esc(overview?compactText(rangeLabel,width-8):rangeLabel.length>37?rangeLabel.slice(0,34)+'…':rangeLabel)+'</text>';
      if(d.chartType!=='box'&&!overview&&(set.ref||(d.selectionRanges||[]).length<=1))svg+='<text x="'+(left+width/2)+'" y="'+(H-B+33)+'" font-size="10" text-anchor="middle" fill="var(--txt-dim,#64748b)">종료시간 순 →</text>';
      for(var t=0;t<=4;t++){var val=lo+(hi-lo)*t/4;svg+='<line x1="'+left+'" x2="'+(left+width)+'" y1="'+y(val)+'" y2="'+y(val)+'" stroke="var(--line,#e2e8f0)"/>';}
      var clip='faYClip'+(++state.clipSeq);svg+='<defs><clipPath id="'+clip+'" clipPathUnits="userSpaceOnUse"><rect x="'+left+'" y="'+T+'" width="'+width+'" height="'+(H-T-B)+'"/></clipPath></defs><g class="fa-plot-points" clip-path="url(#'+clip+')">';
      var pointPad=Math.min(combined?7:6,width*.1),radius=3.5;
      if(overview)radius=Math.min(radius,width*.35);
      pointPad=overview?Math.min(width*.45,Math.max(pointPad,radius+2)):Math.max(pointPad,radius+2);
      var regions=plotRegions(set,left,width),samples=[],budgets=sampleBudgets(set.rangeGroups.map(function(group){return group.points.length;}),SCATTER_SAMPLE_LIMIT);
      regions.forEach(function(region,i){var padding=Math.min(region.width*.45,Math.max(pointPad,Math.min(radius,region.width*.35)));region.ordered=sortPoints(region.points);var indices=new Map();region.ordered.forEach(function(p,index){indices.set(key(p),index);});region.x=function(index){return region.left+padding+(region.ordered.length>1?index/(region.ordered.length-1):.5)*(region.width-2*padding);};if(d.chartType!=='box'){
          region.envelope=rangeEnvelope(region.ordered,function(p){return combined?Object.values(set.metrics.get(key(p))[phaseKey]):set.values.get(key(p))[phaseKey];},SCATTER_SAMPLE_LIMIT);
          var anchors=!set.ref&&d.clusterOutliers?region.sample.filter(function(p){return d.clusterOutliers.has(selectionKey(p));}):[];
          region.sample=sampleEnvelope(region.ordered,region.envelope,budgets[i],anchors);
        }
        region.samples=region.sample.map(function(p){return {point:p,number:region.number,x:region.x(indices.get(key(p)))};});samples=samples.concat(region.samples);
        if(region.number){svg+='<rect class="fa-selection-region" data-selection-range="'+region.number+'" data-count="'+region.points.length+'" x="'+region.left+'" y="'+T+'" width="'+region.width+'" height="'+(H-T-B)+'" fill="none" stroke="none" pointer-events="none"/>';}
      });
      // Guides use all chronological wafer values, then follow the existing sampled X positions.
      // Keep process, equipment, chamber, REF and selected periods independent.
      if(d.showTrend&&d.chartType!=='box')regions.forEach(function(region){
        var ordered=sortPoints(region.points),wanted=new Set(region.samples.map(function(sample){return key(sample.point);}));
        (combined?['max','mean','min']:[d.stat==='combined'?'mean':d.stat]).forEach(function(metric){
          var values=ordered.map(function(p){return combined?set.metrics.get(key(p))[phaseKey][metric]:set.values.get(key(p))[phaseKey];}),trend=movingTrend(values,ordered.map(function(p){return p.recipe||'';})),lookup=new Map(),run=0;
          ordered.forEach(function(p,i){if(i&&p.recipe!==ordered[i-1].recipe)run++;if(trend[i]===null){run++;return;}var k=key(p);if(wanted.has(k))lookup.set(k,{value:trend[i],run:run});});
          var path='',segment=[],lastRun=null;
          function flush(){if(segment.length>1)path+=segment.map(function(point,i){return (i?'L':'M')+point[0].toFixed(2)+' '+point[1].toFixed(2);}).join('');segment=[];}
          region.samples.forEach(function(sample){var value=lookup.get(key(sample.point));if(!value){flush();lastRun=null;return;}if(lastRun!==value.run)flush();lastRun=value.run;segment.push([sample.x,y(value.value)]);});flush();
          if(path)svg+='<path class="fa-scatter-trend" data-stat="'+metric+'" data-phase="'+phaseKey+'" data-chamber="'+esc(set.segment.label)+'" data-reference="'+set.ref+'"'+(region.number?' data-selection-range="'+region.number+'"':'')+' d="'+path+'" fill="none" stroke="'+chamberColor(set.segment.label)+'" stroke-opacity="'+(combined&&metric!=='mean'?(set.ref?0.14:0.24):(set.ref?0.24:0.4))+'" stroke-width="1.2" vector-effect="non-scaling-stroke" pointer-events="none" aria-label="5매 이동평균 추세선"/>';
        });
      });
      var drawn=0;
      if(d.chartType==='box'){
        regions.forEach(function(wholeRegion){
        (combined?['mean','max','min']:[d.stat]).forEach(function(metric,metricIndex,metrics){
        var region=Object.assign({},wholeRegion,{left:wholeRegion.left+wholeRegion.width*metricIndex/metrics.length,width:wholeRegion.width/metrics.length});
        function metricValue(p){return combined?set.metrics.get(key(p))[phaseKey][metric]:set.values.get(key(p))[phaseKey];}
        var summary=boxSummary(region.points.map(metricValue));
        if(summary){
          drawn+=summary.count;var center=region.left+region.width/2,boxWidth=Math.min(68,region.width*.45),cap=boxWidth*.65,color=chamberColor(set.segment.label),opacity=set.ref?0.35:0.65;
          var description=(region.number?'선택 구간 '+region.number+' · ':'')+(set.ref?'기준 구간 · ':'')+set.segment.equipment+' · '+chamberLabel(set.segment.label)+' · '+phase[1]+' · '+STATS.find(function(s){return s[0]===metric;})[1]+' · '+summary.count+'매\n25% '+number(summary.q1)+' · 중앙값 '+number(summary.median)+' · 75% '+number(summary.q3)+'\n수염 '+number(summary.lower)+' ~ '+number(summary.upper)+' · 전체 값 '+number(summary.min)+' ~ '+number(summary.max)+' · 수염 밖 '+summary.outsideCount+'매';
          svg+='<g class="fa-boxplot" data-stat="'+metric+'" data-chamber="'+esc(set.segment.label)+'" data-reference="'+set.ref+'" '+(region.number?'data-selection-range="'+region.number+'" ':'')+'data-count="'+summary.count+'" data-q1="'+summary.q1+'" data-median="'+summary.median+'" data-q3="'+summary.q3+'" data-min="'+summary.min+'" data-max="'+summary.max+'" data-lower="'+summary.lower+'" data-upper="'+summary.upper+'" data-outside-count="'+summary.outsideCount+'"><title>'+esc(description)+'</title>';
          svg+='<line class="fa-box-whisker" x1="'+center+'" x2="'+center+'" y1="'+y(summary.lower)+'" y2="'+y(summary.upper)+'" stroke="'+color+'" stroke-width="2"/>';
          [summary.lower,summary.upper].forEach(function(value){svg+='<line class="fa-box-cap" x1="'+(center-cap/2)+'" x2="'+(center+cap/2)+'" y1="'+y(value)+'" y2="'+y(value)+'" stroke="'+color+'" stroke-width="2"/>';});
          svg+='<rect class="fa-box-body" x="'+(center-boxWidth/2)+'" y="'+y(summary.q3)+'" width="'+boxWidth+'" height="'+Math.max(0,y(summary.q1)-y(summary.q3))+'" fill="'+color+'" fill-opacity="'+opacity+'" stroke="'+color+'" stroke-width="2"/><line class="fa-box-median" x1="'+(center-boxWidth/2)+'" x2="'+(center+boxWidth/2)+'" y1="'+y(summary.median)+'" y2="'+y(summary.median)+'" stroke="var(--txt,#0f172a)" stroke-width="2.5"/></g>';
          var outside=region.points.filter(function(p){var value=metricValue(p);return value!==null&&(value<summary.lower||value>summary.upper);}),displayOutside=thin(outside,SCATTER_SAMPLE_LIMIT);boxThinned=boxThinned||displayOutside.thinned;
          displayOutside.points.forEach(function(p,i){var k=key(p),value=metricValue(p),xx=center+((i%7)-3)*Math.min(3,region.width*.025);points.set(k,p);var tip=(region.number?'선택 구간 '+region.number+' · ':'')+(set.ref?'기준 구간 · ':'')+eq(p)+' · '+chamberLabel(p.chamber)+' · '+p.wafer_id+'\n'+phase[1]+' · '+number(value)+' · 수염 밖 개별값 · 클릭하면 이상 분석';svg+='<g data-fa-wafer="'+esc(k)+'" tabindex="0" role="button" aria-label="'+esc(tip)+'" style="cursor:pointer"><circle class="fa-box-outside" data-stat="'+metric+'" data-phase="'+esc(phaseKey)+'" data-chamber="'+esc(p.chamber||'미상')+'" data-reference="'+set.ref+'" '+(region.number?'data-selection-range="'+region.number+'" ':'')+'data-value="'+value+'" cx="'+xx+'" cy="'+y(value)+'" r="'+Math.min(3.5,region.width*.15)+'" fill="'+chamberColor(p.chamber)+'" fill-opacity="'+(set.ref?0.45:0.8)+'"/><title>'+esc(tip)+'</title></g>';});
        }
        });});
      }else samples.forEach(function(sample){
        var p=sample.point;
        var v=set.values.get(key(p))[phaseKey];if(combined&&v===null){var availableValues=set.metrics.get(key(p))[phaseKey];v=availableValues.max!==null?availableValues.max:availableValues.min;}if(v===null)return;drawn++;
        var cx=sample.x,cy=y(v),k=key(p);points.set(k,p);
        var selectedRange=!set.ref&&(sample.number||selectionNumber(p,d));var clusterOutlier=!set.ref&&d.clusterOutliers&&d.clusterOutliers.has(selectionKey(p));
        var tip=(clusterOutlier?'군집 이탈 · ':'')+(selectedRange?'선택 구간 '+selectedRange+' · ':'')+(set.ref?'기준 구간 · ':'')+eq(p)+' · '+chamberLabel(p.chamber)+' · '+p.wafer_id+'\n종료 '+stamp(p)+' · 레시피 '+(p.recipe||'')+'\n'+phase[1]+' · '+stepRange(positiveSteps(cache[key(p)],phase))+'\n'+(row.sensor===DURATION?'공정 소요시간 합계(초)':sensorLabel(row.sensor)+' 공정 '+STATS.find(function(s){return s[0]===d.stat;})[1])+': '+number(v)+' · 클릭하면 이상 분석';
        if(combined){
          var values=set.metrics.get(k)[phaseKey],meanRadius=Math.min(radius,width/regions.length*.35),extremeRadius=meanRadius*.95,color=chamberColor(p.chamber),attrs=' data-chamber="'+esc(p.chamber||'미상')+'" data-reference="'+set.ref+'"'+(selectedRange?' data-selection-range="'+selectedRange+'"':'')+' data-phase="'+phaseKey+'"';
          tip=tip.slice(0,tip.lastIndexOf('\n'))+'\n최대 '+number(values.max)+' · 평균 '+number(values.mean)+' · 최소 '+number(values.min)+' · 클릭하면 이상 분석';
          svg+='<g class="fa-range-wafer" data-fa-wafer="'+esc(k)+'" tabindex="0" role="button" aria-label="'+esc(tip)+'" style="cursor:pointer">';
          if(values.min!==null&&values.max!==null)svg+='<line class="fa-range-stem" x1="'+cx+'" x2="'+cx+'" y1="'+y(values.max)+'" y2="'+y(values.min)+'" stroke="'+color+'" stroke-opacity="0" stroke-width="1" vector-effect="non-scaling-stroke" pointer-events="none"/>';
          ['max','min'].forEach(function(metric){var value=values[metric];if(value===null)return;var cy=y(value),direction=metric==='max'?-1:1,r=extremeRadius,vertices=[[cx,cy+direction*r*1.2],[cx-r*1.04,cy-direction*r*.6],[cx+r*1.04,cy-direction*r*.6]].map(function(p){return p.join(',');}).join(' ');svg+='<polygon class="fa-range-extreme" data-stat="'+metric+'" data-value="'+value+'"'+attrs+' points="'+vertices+'" fill="'+color+'" fill-opacity="'+(set.ref?0.45:0.7)+'" stroke="none"/>';});
          if(values.mean!==null)svg+='<circle class="fa-point fa-range-mean'+(clusterOutlier?' fa-cluster-outlier':'')+'" data-stat="mean" data-value="'+values.mean+'"'+attrs+' cx="'+cx+'" cy="'+y(values.mean)+'" r="'+meanRadius+'" fill="'+color+'" fill-opacity="'+(set.ref?0.45:0.7)+'" stroke="none"/>';
          svg+='<title>'+esc(tip)+'</title></g>';return;
        }
        svg+='<g data-fa-wafer="'+esc(k)+'" tabindex="0" role="button" aria-label="'+esc(tip)+'" style="cursor:pointer"><circle class="fa-point'+(clusterOutlier?' fa-cluster-outlier':'')+'" '+(clusterOutlier?'stroke="#dc2626" stroke-width="2" vector-effect="non-scaling-stroke" ':'')+'data-chamber="'+esc(p.chamber||'미상')+'" data-reference="'+set.ref+'"'+(selectedRange?' data-selection-range="'+selectedRange+'"':'')+' data-stat="'+d.stat+'" data-phase="'+phaseKey+'" data-value="'+v+'" cx="'+cx+'" cy="'+cy+'" r="'+Math.min(radius,width/regions.length*.35)+'" fill="'+chamberColor(p.chamber)+'" fill-opacity="'+(set.ref?0.45:0.7)+'"/><title>'+esc(tip)+'</title></g>';
      });
      svg+='</g>';
      // Draw the mean displacement in the same coordinates as each sensor plot.
      var offsets=previewOffsets.filter(function(comparison){return set.points.some(function(p){return (p.recipe||'')===comparison.recipe;});});
      // One displacement per plot, retaining like-for-like recipe comparisons.
      // Weight both means by analysis counts so recipe mix alone cannot create an offset.
      if(offsets.length>1){
        var count=offsets.reduce(function(total,item){return total+item.analysisCount;},0),referenceMean=0,analysisMean=0;
        offsets.forEach(function(item){var weight=item.analysisCount/count;referenceMean+=item.referenceMean*weight;analysisMean+=item.analysisMean*weight;});
        offsets=[{recipe:offsets.map(function(item){return item.recipe;}).join(' / '),referenceMean:referenceMean,analysisMean:analysisMean,signedOffset:analysisMean-referenceMean}];
      }
      if(offsets.length){
        svg+='<g class="fa-offset-overlay" clip-path="url(#'+clip+')" pointer-events="none">';
        offsets.forEach(function(comparison,index){
          var baseline=y(comparison.referenceMean),current=y(comparison.analysisMean),color='#7c3aed';
          svg+='<line class="fa-offset-reference-mean" data-recipe="'+esc(comparison.recipe)+'" data-value="'+comparison.referenceMean+'" x1="'+left+'" x2="'+(left+width)+'" y1="'+baseline+'" y2="'+baseline+'" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4"/>';
          if(set.ref)return;
          svg+='<line class="fa-offset-analysis-mean" data-recipe="'+esc(comparison.recipe)+'" data-value="'+comparison.analysisMean+'" x1="'+left+'" x2="'+(left+width)+'" y1="'+current+'" y2="'+current+'" stroke="'+color+'" stroke-width="1.6"/>';
          var slot=width/offsets.length,arrowX=left+(index+.82)*slot,head=Math.min(5,Math.abs(current-baseline)/3),direction=current>=baseline?1:-1;
          svg+='<g class="fa-offset-arrow" data-recipe="'+esc(comparison.recipe)+'" data-value="'+comparison.signedOffset+'" data-reference-mean="'+comparison.referenceMean+'" data-analysis-mean="'+comparison.analysisMean+'"><line x1="'+arrowX+'" x2="'+arrowX+'" y1="'+baseline+'" y2="'+current+'" stroke="'+color+'" stroke-width="2"/>';
          if(head>0)svg+='<path d="M'+(arrowX-head)+' '+(baseline+direction*head)+'L'+arrowX+' '+baseline+'L'+(arrowX+head)+' '+(baseline+direction*head)+'M'+(arrowX-head)+' '+(current-direction*head)+'L'+arrowX+' '+current+'L'+(arrowX+head)+' '+(current-direction*head)+'" fill="none" stroke="'+color+'" stroke-width="2"/>';
          var text=(offsets.length>1?comparison.recipe+' · ':'')+'오프셋 '+(comparison.signedOffset>0?'+':'')+number(comparison.signedOffset)+(row.sensor===DURATION?' 초':''),labelY=Math.max(T+15,Math.min(H-B-8,(baseline+current)/2-6));
          svg+='<text class="fa-preview-offset" data-recipe="'+esc(comparison.recipe)+'" data-value="'+comparison.signedOffset+'" data-reference-mean="'+comparison.referenceMean+'" data-analysis-mean="'+comparison.analysisMean+'" x="'+(arrowX-8)+'" y="'+labelY+'" text-anchor="end" font-size="12" font-weight="700" fill="'+color+'" stroke="var(--panel,#fff)" stroke-width="4" paint-order="stroke" stroke-linejoin="round"'+(text.length*7>slot-20?' textLength="'+Math.max(1,slot-20)+'" lengthAdjust="spacingAndGlyphs"':'')+'>'+esc(text)+'</text></g>';
        });svg+='</g>';
      }
      if(combined&&d.chartType==='box')regions.forEach(function(region){['mean','max','min'].forEach(function(metric,i){var label=STATS.find(function(stat){return stat[0]===metric;})[1],slot=region.width/3;svg+='<text class="fa-combined-box-label" data-stat="'+metric+'" x="'+(region.left+(i+.5)*slot)+'" y="'+(H-B+15)+'" text-anchor="middle" font-size="11" fill="var(--txt-dim,#64748b)"'+(slot<26?' textLength="'+Math.max(1,slot-2)+'" lengthAdjust="spacingAndGlyphs"':'')+'><title>'+label+'</title>'+label+'</text>';});});
      if(!set.ref&&regions.length>1){
        regions.forEach(function(region,i){var number=region.number,range=d.selectionRanges[number-1],label='구간 '+number+' · '+region.points.length+'매',tip='선택 구간 '+number+' · '+local(range[0]).replace('T',' ')+' ~ '+local(range[1]).replace('T',' ')+' · '+region.points.length+'매';
          if(i)svg+='<line class="fa-selection-range-break" data-from-range="'+regions[i-1].number+'" data-to-range="'+number+'" x1="'+region.left+'" x2="'+region.left+'" y1="'+T+'" y2="'+(H-B)+'" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 4" vector-effect="non-scaling-stroke" pointer-events="none"/>';
          svg+='<text class="fa-selection-range-label" data-selection-range="'+number+'" x="'+(region.left+region.width/2)+'" y="'+(H-B+33+labelOffset)+'" text-anchor="middle" font-size="10" fill="var(--txt-dim,#64748b)"><title>'+esc(tip)+'</title>'+esc(region.width<65?String(number):label)+'</text>';
          if(!overview&&!region.points.some(function(p){return combined?Object.values(set.metrics.get(key(p))[phaseKey]).some(function(v){return v!==null;}):set.values.get(key(p))[phaseKey]!==null;}))svg+='<text class="fa-region-empty" data-selection-range="'+number+'" x="'+(region.left+region.width/2)+'" y="140" text-anchor="middle" font-size="11" fill="var(--txt-dim,#64748b)">실측 자료 없음</text>';
        });
      }else if(!overview&&!drawn)svg+='<text x="'+(left+width/2)+'" y="140" text-anchor="middle" font-size="12" fill="var(--txt-dim,#64748b)">공정 실측 자료 없음</text>';
      svg+='</g>';x=left+width;
    });
    if(lastEquipment!==null)svg+='</g>';
    svg+='<line class="optima-phase-accent" x1="'+phaseStart+'" x2="'+x+'" y1="22" y2="22" stroke="'+phase[2]+'" stroke-width="2.5" stroke-linecap="round" opacity=".65"/>';
    svg+='<text class="fa-phase-label" data-phase="'+esc(phaseKey)+'" x="'+phaseStart+'" y="15" font-size="13" font-weight="700" fill="'+phase[2]+'">'+(overview?'<title>'+esc(phase[1])+' · 공정 공통 Y축</title>':'')+esc(overview?compactText(phase[1],available/d.phases.length-AX-8):phase[1]+' · 공정 공통 Y축')+'</text></g>';
  });
  var width=x+geometry.end,svgHeight=H;

  if((d.selectionRanges||[]).length>1){
    var footerLine=0;
    function periodSummary(label,from,to,number){
      var start=String(from).replace('T',' '),end=String(to).replace('T',' '),text=label+' '+start+' ~ '+end,lines=width<400?[label+' '+start,'~ '+end]:[text];
      svg+='<g class="fa-period-summary" '+(number?'data-selection-range="'+number+'"':'data-reference="true"')+' aria-label="'+esc(text)+'"><title>'+esc(text)+'</title>';
      lines.forEach(function(line){svg+='<text class="fa-date-label" x="4" y="'+(H-5+(footerLine++)*19)+'" font-size="11" fill="var(--txt-dim,#64748b)">'+esc(line)+'</text>';});svg+='</g>';
    }
    d.selectionRanges.forEach(function(range,i){periodSummary('선택기간 '+(i+1),local(range[0]),local(range[1]),i+1);});
    if(d.useRef&&d.ref)periodSummary('기준 구간',d.ref.from,d.ref.to,0);
    svgHeight+=Math.max(0,footerLine-1)*19;
  }else{
    var datePeriods=[['선택기간',d.from,d.to]];if(d.useRef&&d.ref)datePeriods.push(['기준 구간',d.ref.from,d.ref.to]);
    var dateTexts=datePeriods.map(function(period){return period[0]+' '+period[1].replace('T',' ')+' ~ '+period[2].replace('T',' ');}),dateLines=[];
    if(dateTexts.join(' · ').length*8<=width-8)dateLines=[dateTexts.join(' · ')];
    else datePeriods.forEach(function(period){var from=period[1].replace('T',' '),to=period[2].replace('T',' ');dateLines=dateLines.concat(width<400?[period[0]+' '+from,'~ '+to]:[period[0]+' '+from+' ~ '+to]);});
    dateLines.forEach(function(line,index){svg+='<text class="fa-date-label" x="4" y="'+(H-5+index*19)+'" font-size="11" fill="var(--txt-dim,#64748b)">'+esc(line)+'</text>';});
    svgHeight+=Math.max(0,dateLines.length-1)*19;
  }
  row.plot.style.overflowX=overview?'hidden':'auto';
  var existingTip=document.getElementById('fa-wafer-tooltip');if(existingTip&&existingTip._owner&&row.plot.contains(existingTip._owner))hideWaferTooltip();
  var animateEntry=!row._optimaMotionShown&&typeof optimaMotionAllowed==='function'&&optimaMotionAllowed();row._optimaMotionShown=true;
  row.plot.innerHTML='<svg xmlns="http://www.w3.org/2000/svg" class="fa-svg'+(animateEntry?' optima-animate':'')+'" role="img" aria-label="'+esc(row.title+' '+sensorLabel(row.sensor)+(d.chartType==='box'?' 공정별 박스플롯':' 공정별 산점도'))+'" width="'+width+'" height="'+svgHeight+'" viewBox="0 0 '+width+' '+svgHeight+'" style="display:block;max-width:none">'+svg+'</svg>';
  row.plot.querySelectorAll('.fa-cluster-outlier').forEach(function(marker){var group=marker.parentNode;group.parentNode.appendChild(group);});
  if(d.chartType==='box'){row.note.textContent+=' · 전체 유효 웨이퍼로 분포 계산'+(boxThinned?' · 수염 밖 점 320매 균등 표시':'');}
  else if(prepared.sets.some(function(set){return set.rangeGroups.reduce(function(n,group){return n+group.points.length;},0)>SCATTER_SAMPLE_LIMIT;}))row.note.textContent+=' · 최대 320매 · 극값 보존 표시';
  if(d.showTrend&&d.chartType!=='box'&&!row.note.textContent.includes('실선: 5매 이동평균'))row.note.textContent+=' · 실선: 5매 이동평균';
  bindRowInteractions(row);if(row.plot._faSyncApply)row.plot._faSyncApply();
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
  var header=document.createElement('div');header.className='fa-controls';var title=document.createElement('div');title.className='fa-zoom-heading';header.appendChild(title);var save=document.createElement('button');save.className='btn primary fa-save-image';save.textContent='이미지 저장 (PNG)';save.onclick=function(){download(row);};header.appendChild(save);var close=document.createElement('button');close.className='btn soft';close.textContent='닫기 (Esc)';header.appendChild(close);dialog.appendChild(header);
  var typeHost=document.createElement('span');typeHost.className='fa-zoom-type';header.appendChild(typeHost);
  var statHost=document.createElement('span');statHost.className='fa-zoom-stat';header.appendChild(statHost);
  var axis=document.createElement('div');axis.className='fa-zoom-axis';dialog.appendChild(axis);
  var body=document.createElement('div');body.className='fa-zoom-scroll';body.style.cssText='overflow:auto;flex:1;min-height:0';dialog.appendChild(body);document.body.appendChild(dialog);document.documentElement.style.overflow='hidden';
  var view={sensor:row.sensor,rowId:row.id,scroll:body,axis:axis,typeHost:typeHost,statHost:statHost,close:end,update:function(next){row=next;statHost.replaceChildren(rowStatControl(row,'fa-zoom-stat-select'));typeHost.replaceChildren(chartTypeToggle(row,'fa-zoom-type-toggle'));axis.replaceChildren(yAxisControls(row));title.replaceChildren();appendSensorHeading(title,row.sensor,row.title);dialog.setAttribute('aria-label',row.title+' 확대');var clone=row.plot.querySelector('svg').cloneNode(true);clone.style.width=row.display.chartLayout==='overview'?'100%':Math.round(Number(clone.getAttribute('width'))*1.6)+'px';clone.style.height='auto';hideWaferTooltip();body.replaceChildren(clone);bindWaferTooltip(body,function(){return row;});body.scrollLeft=state.scrollRatio*Math.max(0,body.scrollWidth-body.clientWidth);body._faSyncLeft=body.scrollLeft;}};
  function end(){if(state.zoom!==view)return;hideWaferTooltip();state.zoom=null;dialog.remove();document.documentElement.style.overflow=overflow;if(prior&&prior.isConnected)prior.focus({preventScroll:true});}
  state.zoom=view;view.update(row);scrollSync(body);
  close.onclick=end;dialog.addEventListener('keydown',function(e){if(e.key==='Escape'){e.preventDefault();end();}if(e.key==='Tab'){var items=Array.from(dialog.querySelectorAll('button:not([disabled]),input:not([disabled]),select:not([disabled])')).filter(function(el){return el.getClientRects().length;}),first=items[0],last=items[items.length-1];if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}});save.focus();
}
function editRef(){
  var node=get('ref-editor');if(!node.hidden){node.hidden=true;return;}node.hidden=false;
  var r=state.ref,defaultEq=r&&r.groups.length?r.groups[0].equipment:(state.equipments[0]||unique(state.history.map(eq)).sort()[0]||''),from=Date.parse(get('from').value),to=Date.parse(get('to').value),len=to-from,selected=r&&r.groups.length?r.groups[0].chambers.slice():((state.equipmentChambers[defaultEq]||[]).length?state.equipmentChambers[defaultEq].slice():null);
  node.innerHTML='<b>기준 구간 직접 설정</b> <span class="muted">레시피: '+esc(state.recipe||'전체')+'</span><div class="fa-controls"><label>설비 <select class="fa-r-equipment"></select></label><label>시작 <input class="fa-r-from" type="datetime-local" step="1" required></label><label>종료 <input class="fa-r-to" type="datetime-local" step="1" required></label></div><div class="fa-ref-chambers"></div><div class="fa-controls"><button class="btn soft fa-r-previous">선택기간 바로 전 (같은 길이)</button><button class="btn soft fa-r-day">하루 전 같은 시간대</button><button class="btn soft fa-r-week">일주일 전 같은 시간대</button><button class="btn primary fa-r-save">기준 구간으로 저장</button><span class="fa-r-status" role="status"></span></div>';
  var select=node.querySelector('.fa-r-equipment'),a=node.querySelector('.fa-r-from'),b=node.querySelector('.fa-r-to');unique(state.history.map(eq)).sort().forEach(function(name){var o=document.createElement('option');o.value=name;o.textContent=name;select.appendChild(o);});select.value=defaultEq;
  a.value=r?local(Date.parse(r.from)):local(from-len);b.value=r?local(Date.parse(r.to)):local(from);
  function chambers(){var values=sortedChambers(state.history.filter(function(p){return eq(p)===select.value;}).map(function(p){return p.chamber;}));if(selected===null||(selected.length&&selected.every(function(c){return values.indexOf(c)<0;})))selected=values.slice();choices(node.querySelector('.fa-ref-chambers'),values.map(function(c){return {value:c,label:chamberLabel(c)};}),selected,function(v){selected=v;chambers();});}
  select.onchange=function(){selected=null;chambers();};chambers();
  [['previous',from-len,from],['day',from-86400000,to-86400000],['week',from-604800000,to-604800000]].forEach(function(v){node.querySelector('.fa-r-'+v[0]).onclick=function(){a.value=local(v[1]);b.value=local(v[2]);};});
  node.querySelector('.fa-r-save').onclick=function(){
    var start=Date.parse(a.value),end=Date.parse(b.value),message=node.querySelector('.fa-r-status');if(!a.validity.valid||!b.validity.valid||!isFinite(start)||!isFinite(end)||start>end||!selected.length){message.textContent='기간과 챔버를 올바르게 선택하세요.';return;}
    var proposed={from:a.value,to:b.value,groups:[{equipment:select.value,chambers:selected.slice()}],recipes:state.recipe?[state.recipe]:[]};if(!refPoints(state.history,proposed).length){message.textContent='이 조건의 현재 모델 웨이퍼가 없습니다.';return;}saveRef(proposed,state.model);node.hidden=true;
  };
}
var equipmentCatalogPending=null;
function prepareEquipmentChoices(){
  if(equipmentCatalogPending)return equipmentCatalogPending;
  var controller=new AbortController(),timer=setTimeout(function(){controller.abort();},10000);
  var pending=(async function(){
    try{
      var response=await fetch('/api/equipment-dashboard',{cache:'no-store',signal:controller.signal});
      if(!response.ok)throw Error('설비 목록을 불러오지 못했습니다. 탭을 다시 열어 주세요.');
      var registry=await response.json();
      if(!registry||!Array.isArray(registry.slots))throw Error('설비 등록 정보 응답이 올바르지 않습니다.');
      state.registeredEquipments=unique(registry.slots.filter(function(entry){return entry&&typeof entry.id==='string'&&entry.id.trim();}).map(function(entry){return entry.id.trim();}));
      if(state.host)updateChoices();
    }catch(error){if(state.host)status(error.name==='AbortError'?'설비 목록 응답이 지연됩니다. 탭을 다시 열어 주세요.':error.message);}
    finally{clearTimeout(timer);}
  })();
  equipmentCatalogPending=pending;
  return pending.finally(function(){if(equipmentCatalogPending===pending)equipmentCatalogPending=null;});
}
var sensorCatalogPending=null,sensorCatalogEpoch=0,sensorCatalogReady=false;
function mergeSensorCatalog(catalog,model){return Object.assign({},catalog,{all_sensors:unique((catalog.all_sensors||[]).concat(state.model===model?state.catalog.all_sensors||[]:[]))});}
async function prepareSensorChoices(){
  if(sensorCatalogPending)return sensorCatalogPending;
  var epoch=sensorCatalogEpoch;
  var pending=(async function(){
    try{
      var response=await fetch('/api/full-analysis/sensor-catalog',{cache:'no-store'});
      if(response.status===404)response=await fetch('/api/full-analysis/revision',{cache:'no-store'});
      if(!response.ok)throw Error('센서 목록을 불러오지 못했습니다. 탭을 다시 열어 주세요.');
      var info=await response.json();
      if(!info||typeof info.model_id!=='string'||!info.sensors)throw Error('센서 목록 응답이 올바르지 않습니다.');
      if(epoch!==sensorCatalogEpoch||state.pendingQuery)return;
      if(state.model!==info.model_id){
        state.catalog={};
        if(state.model!==null&&!(state.selection&&state.selection.model_id===info.model_id&&state.detailTargets&&state.detailTargets.length)){state.sensors=[];state.sensorInitialized=false;}
        if(state.source){invalidateModel();epoch=sensorCatalogEpoch;}
      }
      state.catalog=mergeSensorCatalog(info.sensors,info.model_id);state.model=info.model_id;sensorCatalogReady=true;
      restoreFavorites(state.model);updateChoices();
    }catch(error){if(epoch===sensorCatalogEpoch&&!sensorCatalogReady&&!state.pendingQuery&&state.host){updateChoices();status(error.message);}}
  })();
  sensorCatalogPending=pending;
  try{await pending;}finally{if(sensorCatalogPending===pending)sensorCatalogPending=null;}
}
function invalidateModel(){
  sensorCatalogEpoch++;sensorCatalogPending=null;sensorCatalogReady=false;state.rowStats.clear();
  clearTimeout(state.timer);state.timer=null;if(state.controller)state.controller.abort();
  cancelRowRendering();hideWaferTooltip();if(state.observer)state.observer.disconnect();
  if(state.zoom)state.zoom.close();cancelOptionQuery();state.renderedRows=new Map();state.rowsHost=null;state.observer=null;clearAnalysisCache();state.source=null;state.display=null;state.history=[];state.loaded=false;state.pendingQuery=null;state.dataRevision=null;state.historyScope=null;
  if(state.host){get('rows').replaceChildren();delete get('rows').dataset.previousResult;get('rows').style.pointerEvents='';get('query').disabled=false;state.host.removeAttribute('aria-busy');queryProgress();status('모델이 변경되었습니다. 조회 버튼을 눌러 새 모델의 자료를 불러오세요.');}
}

async function init(options){
  if(!state.host)mount();
  await Promise.all([prepareControls(),prepareSensorChoices(),prepareEquipmentChoices()]);refreshRef();
  if(state.pendingQuery&&state.querySelection===state.selection)return state.pendingQuery;
  if(options&&options.entry){
    if(state.timer)return;
    var selectionChanged=state.loaded?state.selection!==state.appliedSelection:!!state.selection;
    if(!selectionChanged){if(!state.loaded)status('기간을 선택하고 조회 버튼을 눌러 주세요.');return;}
  }
  return startQuery(true);
}
w.FullAnalysis={invalidateModel:invalidateModel,hideTooltip:hideWaferTooltip,renderOverviewPreview:renderOverviewPreview,cancelOverviewPreview:cancelOverviewPreview,init:init,saveRef:saveRef,clearRef:clearRef,getRef:function(){return state.ref;},setSelection:setSelection,clearSelection:clearSelection,utils:{summaryFootprint:summaryFootprint,compactSummaryRow:compactSummaryRow,memoryBytes:memoryBytes,analysisMemory:analysisMemory,loadSelectedOptions:loadSelectedOptions,cancelOptionQuery:cancelOptionQuery,projectCachedSummary:projectCachedSummary,storeSummary:storeSummary,setSummaryScope:setSummaryScope,releaseAnalysisRows:releaseAnalysisRows,cancelBackgroundQuery:cancelBackgroundQuery,sampleBudgets:sampleBudgets,sampleEnvelope:sampleEnvelope,rangeEnvelope:rangeEnvelope,scatterSampleLimit:SCATTER_SAMPLE_LIMIT,loadFavorites:loadFavorites,interleaveChambers:interleaveChambers,prefetchSummaries:prefetchSummaries,chamberOffsetCandidate:chamberOffsetCandidate,maxDifferenceChambers:maxDifferenceChambers,rankChamberOffsets:rankChamberOffsets,movingTrend:movingTrend,differenceKey:differenceKey,differenceMetricRow:differenceMetricRow,sensorLabel:sensorLabel,chamberLabel:chamberLabel,targetRows:targetRows,favoriteSelected:favoriteSelected,clusterOutliers:clusterOutliers,clusterCandidate:clusterCandidate,offsetCandidate:offsetCandidate,compareOffsets:compareOffsets,comparePhaseOrder:comparePhaseOrder,rankPhaseOffsets:rankPhaseOffsets,selectionFilter:selectionFilter,selectionNumber:selectionNumber,plotRegions:plotRegions,clearAnalysisCache:clearAnalysisCache,chartTypeKey:chartTypeKey,rowChartType:rowChartType,boxSummary:boxSummary,rangeSections:rangeSections,phaseLimits:phaseLimits,restoreFavorites:restoreFavorites,isFavorite:isFavorite,sortedChambers:sortedChambers,normalizeSelectionRanges:normalizeSelectionRanges,selectionRangeRuns:selectionRangeRuns,chartGeometry:chartGeometry,yAxisKey:yAxisKey,parseYAxisRange:parseYAxisRange,restoreCustomPhases:restoreCustomPhases,selectionKey:selectionKey,validCustomPhase:validCustomPhase,phaseCatalog:phaseCatalog,positiveSteps:positiveSteps,value:value,phaseValue:phaseValue,stepRange:stepRange,thin:thin,refPoints:refPoints,rowsFor:rowsFor,selectedGroups:selectedGroups,prepare:prepare},state:state};
})(window);
