"""Exercise real overview orchestration with bounded chamber snapshots and revision changes."""
from pathlib import Path
# Reuse the existing DOM/API harness, replace only its scenarios and mock responses.
base = Path('tests/check_overview_manual_query_ui.py').read_text()
exec(compile(base[:base.index("checks=r'''")], '<overview-harness>', 'exec'))
setup += r'''
var revision='r1',visibilityUpdates=0,fixtureEquipment='EQ_A',holdChamber='',releaseChamber=null,failChamber='';window.EquipmentDashboard={equipment:function(){return fixtureEquipment;}};
window.fetch=async function(url,opts){
 calls.push(String(url));
 function response(data){return {ok:true,json:async()=>JSON.parse(JSON.stringify(data)),text:async()=>JSON.stringify(data)};}
 if(url.split('?')[0]==='/api/overview/revision')return response({revision:revision});
 if(url.startsWith('/api/overview/options'))return response({model_id:'m',recipes:['A','B'],chambers:['dsv1','dsv2']});
 var params=new URL(url,location.href).searchParams,selected=params.get('partition_chamber')||params.get('chambers'),parts={dsv1:{total:2,good:1,bad:1,na:0,caution:1,warn:0,crit:0},dsv2:{total:3,good:1,bad:2,na:1,caution:0,warn:1,crit:1}};
 if(url.startsWith('/api/overview?')){
  if(params.get('partition_chamber')===failChamber)return {ok:false,json:async()=>({detail:'fixture failure'})};
  if(params.get('partition_chamber')===holdChamber)await new Promise(resolve=>releaseChamber=resolve);
  var included=selected==='__NONE__'?[]:selected?selected.split(','):['dsv1','dsv2'];
  var visibleParts=Object.fromEntries(Object.entries(parts).filter(([ch])=>included.includes(ch)));
  return response({bounds:['2026-11-01T00:00:00','2026-11-20T00:00:00'],summary:{total:included.reduce((n,ch)=>n+(parts[ch]||{}).total||0,0)},hour:{total:1},hour_chambers:Object.entries(parts).map(([ch,p])=>({chamber:ch,total:p.total,ng:p.bad})),chamber_summaries:visibleParts,hour_summaries:visibleParts,recipes:['A','B'],lanes:Object.entries(parts).map(([ch,p])=>({chamber:ch,cells:[{total:included.includes(ch)?p.total:0,bad:included.includes(ch)?p.bad:0}]}))});
 }
 if(url.startsWith('/api/scatter?'))return response({model_id:'m',points:['dsv1','dsv2'].filter(ch=>!selected||selected.split(',').includes(ch)).map(ch=>({wafer_id:(params.get('equipment')||'')+'w-'+ch,tool:params.get('equipment'),chamber:ch,ts:'2026-11-02T12:00:00',ratio:1.5}))});
 throw Error('unexpected API '+url);
};
var cachedDraw=drawScatter;drawScatter=function(box,data,opts){box._data=data;cachedDraw(box,data,opts);box._applyChambers=function(){visibilityUpdates++;box.dataset.visible=data.points.filter(overviewChamberIncluded).map(p=>p.chamber).join(',');};};
'''
checks = r'''
(async function(){
 function cardCalls(ch){return calls.filter(u=>u.startsWith('/api/overview?')&&(!ch||new URL(u,location.href).searchParams.get('partition_chamber')===ch));}
 await queryOverviewPeriod();CHK_CH.dsv1=true;CHK_CH.dsv2=false;CHK_RC.A=true;renderChecks();onCheckChange();await waitFor(()=>OV&&OVERVIEW_QUERY_READY);
 ok(cardCalls().length===1&&cardCalls('dsv1').length===1&&plots===0,'first selected chamber is queried independently without a scatter prefetch');
 var first=cardCalls('dsv1').length;holdChamber='dsv2';CHK_CH.dsv2=true;renderChecks();onCheckChange();await waitFor(()=>releaseChamber);
 ok(document.querySelectorAll('#lanes [data-chamber="dsv1"] .wtbucket').length===1&&cardCalls('dsv1').length===first,'adding a slow chamber keeps existing cards and does not refetch the ready chamber');
 var pending=OVERVIEW_CARD_STORES.base.jobs.get('dsv2');CHK_CH.dsv2=false;renderChecks();onCheckChange();
 ok(pending.control.signal.aborted&&!document.querySelector('#lanes [data-chamber="dsv2"] .wtbucket'),'unchecking a pending chamber cancels its request and removes its cards synchronously');
 await waitFor(()=>OV&&OV.summary.total===2&&OVERVIEW_QUERY_READY);ok(cardCalls('dsv1').length===first,'remaining chamber is ready without waiting for the removed request');
 holdChamber='';releaseChamber();await tick();await tick();ok(!document.querySelector('#lanes [data-chamber="dsv2"] .wtbucket'),'late removed-chamber response cannot bring its cards back');
 CHK_CH.dsv2=true;renderChecks();onCheckChange();await waitFor(()=>OV&&OV.summary.total===5);
 ok(OV.summary.bad===3&&OV.hour.badRate===60&&cardCalls('dsv1').length===first,'independent chamber summaries merge without double counting');
 var count=cardCalls().length;CHK_CH.dsv1=false;renderChecks();onCheckChange();
 ok(!document.querySelector('#lanes [data-chamber="dsv1"] .wtbucket')&&document.querySelector('#lanes [data-chamber="dsv2"] .wtbucket'),'removal blanks only the unchecked chamber immediately');
 await waitFor(()=>OV&&OV.summary.total===3);await new Promise(r=>setTimeout(r,300));ok(cardCalls().length===count,'removing a chamber does not refetch another chamber');
 CHK_CH.dsv1=true;renderChecks();onCheckChange();await waitFor(()=>OV&&OV.summary.total===5);await new Promise(r=>setTimeout(r,300));ok(cardCalls().length===count,'rechecking a fresh chamber uses its own cached cards');
 revision='r2';onCheckChange();await waitFor(()=>cardCalls().length>count&&OVERVIEW_CARD_STORES.base&&OVERVIEW_CARD_STORES.base.revision==='r2'&&OVERVIEW_QUERY_READY);
 ok(cardCalls().slice(-2).every(u=>!!new URL(u,location.href).searchParams.get('partition_chamber')),'reinspection revision refreshes each selected chamber separately');
 count=cardCalls().length;CHK_RC.B=true;renderChecks();onCheckChange();await waitFor(()=>cardCalls().length>=count+2&&OVERVIEW_QUERY_READY);
 ok(!calls.some(u=>u.startsWith('/api/scatter?')),'recipe edits refresh card parts without background scatter work');
 count=cardCalls().length;OVERVIEW_CARD_STORES.base.parts.get('dsv1').created=Date.now()-61000;onCheckChange();await waitFor(()=>cardCalls().length>count&&OVERVIEW_QUERY_READY);ok(cardCalls().length===count+1,'only the expired chamber part is fetched again');
 failChamber='dsv2';OVERVIEW_CARD_STORES.base.parts.get('dsv2').created=Date.now()-61000;var firstCalls=cardCalls('dsv1').length;onCheckChange();await waitFor(()=>OV&&OV.summary.total===2&&OV.chamber_errors.length===1);
 ok(document.querySelector('#lanes [data-chamber="dsv1"] .wtbucket')&&!document.querySelector('#lanes [data-chamber="dsv2"] .wtbucket'),'one chamber failure leaves another chamber card visible');
 failChamber='';onCheckChange();await waitFor(()=>OV&&OV.summary.total===5);ok(cardCalls('dsv1').length===firstCalls,'retrying the failed chamber does not refetch the successful chamber');
 ok(cardCalls().every(u=>new URL(u,location.href).searchParams.get('equipment')==='EQ_A'),'each foreground chamber request retains equipment scope');
 count=cardCalls().length;CHK_RC.B=false;renderChecks();onCheckChange();await waitFor(()=>OVERVIEW_QUERY_READY&&window._overviewPaintedQuery===overviewQueryKey());
 ok(cardCalls().length===count,'returning to a completed recipe selection reuses its bounded bucket cache');
 CHK_RC.B=true;renderChecks();onCheckChange();await waitFor(()=>OVERVIEW_QUERY_READY&&window._overviewPaintedQuery===overviewQueryKey());
 ok(cardCalls().length===count,'switching back also reuses the finished query without recalculating cards');
 ok(calls.filter(u=>u.startsWith('/api/overview/revision')).every(u=>new URL(u,location.href).searchParams.get('equipment')==='EQ_A'),'cache freshness checks retain selected equipment scope');
 fixtureEquipment='EQ_B';resetOverviewOptions();invalidateOverviewQuery(true);await queryOverviewPeriod();CHK_CH.dsv1=true;CHK_CH.dsv2=false;CHK_RC.A=true;renderChecks();onCheckChange();await waitFor(()=>OV&&OVERVIEW_QUERY_READY);
 ok(OVERVIEW_CARD_STORES.base.key.includes('equipment=EQ_B')&&new URL(cardCalls().slice(-1)[0],location.href).searchParams.get('partition_chamber')==='dsv1','equipment changes use separate chamber caches');
 CHK_CH.dsv1=false;renderChecks();onCheckChange();ok(!OV&&!OVERVIEW_QUERY_READY&&document.getElementById('drawScatterBtn').disabled,'last deselection clears cards immediately');
 ok(calls.every(u=>!u.includes('delete')&&!u.includes('clear')),'chamber requests never delete stored history');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks,cardRequests:cardCalls().length})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,calls:calls})}));
'''
exec(compile(base[base.index("html='<!doctype"):], '<overview-browser-runner>', 'exec'))
