"""Box-unit changes retain selections and reuse bounded, revision-checked snapshots."""
from pathlib import Path
original=Path('tests/check_overview_chamber_cache_ui.py').read_text()
exec(compile(original[:original.index("checks = r'''")],'<bucket-harness>','exec'))
checks=r'''
(async function(){
 function cardCalls(){return calls.filter(u=>u.startsWith('/api/overview?'));}
 function ready(scale){return OVERVIEW_QUERY_READY&&window._overviewPaintedQuery&&new URLSearchParams(window._overviewPaintedQuery).get('scale')===scale;}
 await queryOverviewPeriod();CHK_CH.dsv1=true;CHK_CH.dsv2=true;CHK_RC.A=true;renderChecks();onCheckChange();await waitFor(()=>OV&&ready('day'));
 var options=calls.filter(u=>u.startsWith('/api/overview/options')).length,count=cardCalls().length;
 document.querySelector('#scaleSeg [data-scale=week]').click();await waitFor(()=>ready('week'));
 ok(cardCalls().length===count+2,'new box unit requests each selected chamber exactly once');
 ok(CHK_CH.dsv1&&CHK_CH.dsv2&&CHK_RC.A&&plots===0,'box changes preserve options and do not regenerate scatter plots');
 count=cardCalls().length;document.querySelector('#scaleSeg [data-scale=day]').click();await waitFor(()=>ready('day'));await tick();
 ok(cardCalls().length===count,'returning to a fresh unit reuses cached cards without HTTP aggregation');
 document.querySelector('#scaleSeg [data-scale=month]').click();await waitFor(()=>ready('month'));
 ok(document.getElementById('monthStartControls').style.display==='flex','monthly controls appear without a separate option query');
 count=cardCalls().length;monthStartMode='custom';monthStartDay=13;await refreshOverviewBuckets();await waitFor(()=>ready('month'));
 ok(cardCalls().length===count+2,'custom month boundaries have an independent cache key');
 monthStartMode='default';await refreshOverviewBuckets();await waitFor(()=>ready('month'));
 ok(cardCalls().length===count+2,'returning to default month boundaries reuses the right snapshot');
 ok(calls.filter(u=>u.startsWith('/api/overview/options')).length===options,'box changes never requery the period options');
 ok(OVERVIEW_BUCKET_BYTES<=OVERVIEW_CACHE_MAX_BYTES/4&&OVERVIEW_BUCKET_RESULTS.size<=6,'unit snapshots obey byte and entry budgets');
 revision='r2';count=cardCalls().length;curScale='day';await refreshOverviewBuckets();await waitFor(()=>ready('day'));
 ok(cardCalls().length>count,'new inspection revision rejects old unit snapshots');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks,cardRequests:cardCalls().length})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,calls:calls})}));
'''
exec(compile(base[base.index("html='<!doctype"):],'<bucket-browser-runner>','exec'))
