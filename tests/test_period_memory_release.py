"""Changing dates drops the old view before awaiting the new period's metadata."""
from tests.test_all_sensor_disk_cache import page, prepare_all


def test_new_period_releases_resident_and_svg_before_revision_response(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] svg')
    page.evaluate('''()=>{
      window.oldCache=FullAnalysis.state.source._stepTimingRows;
      window.oldOwners=Array.from(FullAnalysis.state.renderedRows.values());
      window.oldSvg=document.querySelector('.fa-row svg');
      const base=window.fetch;window.releaseRevision=null;
      window.fetch=async(url,opts)=>url==='/api/full-analysis/revision'?await new Promise(resolve=>releaseRevision=async()=>resolve(await base(url,opts))):base(url,opts);
      document.querySelector('.fa-from').value=local(Date.parse(waferHistory[0].ts)+60000);
      document.querySelector('.fa-query').click();
    }''')
    page.wait_for_function('releaseRevision!==null')
    assert page.evaluate('Object.keys(oldCache).length')==0
    assert page.evaluate('!oldSvg.isConnected')
    assert page.evaluate('oldOwners.every(r=>r.display===null&&r.segments.length===0&&r.pointMap.size===0)')
    assert page.evaluate('FullAnalysis.state.queryCache.size')==0
    assert page.evaluate('FullAnalysis.state.backgroundQuery===null')
    assert not page.evaluate('FullAnalysis.state.loaded')
    page.evaluate('releaseRevision();void 0')
    page.wait_for_function('FullAnalysis.state.loaded&&!FullAnalysis.state.pendingQuery')
    assert page.evaluate('FullAnalysis.state.display.current.length')>0


def test_disk_reads_project_only_selected_sensors_and_use_small_hydration_batches(page):
    prepare_all(page)
    assert page.evaluate('''async()=>{
      const s=FullAnalysis.state,u=FullAnalysis.utils;
      const full=await u.readSummaryDisk(s.source,s.model,waferHistory.slice(0,1));
      const selected=await u.readSummaryDisk(s.source,s.model,waferHistory.slice(0,1),['T_950']);
      return Object.keys(full[0].sensor_metrics.mean).length>1&&
        JSON.stringify(Object.keys(selected[0].sensor_metrics.mean))==='["T_950"]'&&
        u.memoryBytes(selected)<u.memoryBytes(full);
    }''')
    page.evaluate('''async()=>{
      const s=FullAnalysis.state,u=FullAnalysis.utils;
      u.releaseAnalysisRows(true,false);
      // releaseAnalysisRows clears measurements, not the persistent disk scope.
      window.hydrationGets=0;window.hydrationLargest=0;
      const base=IDBDatabase.prototype.transaction;
      IDBDatabase.prototype.transaction=function(...args){const tx=base.apply(this,args);
        if(args[0]==='rows'&&args[1]==='readonly'){
          let count=0;const store=tx.objectStore('rows'),get=store.get.bind(store);
          store.get=function(...keys){hydrationGets++;hydrationLargest=Math.max(hydrationLargest,++count);return get(...keys);};
        }return tx;
      };
      await u.hydrateSummaryDisk(waferHistory,s.source,s.model,['T_950'],()=>true);
      IDBDatabase.prototype.transaction=base;
    }''')
    assert page.evaluate('hydrationGets')==48
    assert page.evaluate('hydrationLargest')<=8
    assert page.evaluate("Object.values(FullAnalysis.state.source._stepTimingRows).every(r=>Object.keys(r.sensor_metrics.mean).join() === 'T_950')")


def test_cancel_aborts_inflight_disk_transaction_and_returns_no_old_rows(page):
    prepare_all(page)
    assert page.evaluate('''async()=>{
      const s=FullAnalysis.state,u=FullAnalysis.utils,controller=new AbortController();
      const base=IDBDatabase.prototype.transaction;let interrupted=false;
      IDBDatabase.prototype.transaction=function(...args){const tx=base.apply(this,args);
        if(args[0]==='rows'&&args[1]==='readonly'){
          const store=tx.objectStore('rows'),get=store.get.bind(store);let once=false;
          store.get=function(...keys){const req=get(...keys);if(!once){once=true;queueMicrotask(()=>{interrupted=true;controller.abort();});}return req;};
        }return tx;
      };
      try{return (await u.readSummaryDisk(s.source,s.model,waferHistory,['T_950'],controller.signal)).length===0&&interrupted;}
      finally{IDBDatabase.prototype.transaction=base;}
    }''')


def test_background_full_sensor_batches_start_small_and_remain_bounded(page):
    prepare_all(page)
    batches=page.evaluate('requests.filter(r=>!r.summary_sensors).map(r=>r.wafers.length)')
    assert batches and batches[0]==4
    assert max(batches)<=16
    assert sum(batches)==48
