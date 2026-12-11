"""Partial summary coverage and cooperative background cache filling."""
import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
class FullAnalysisPriorityTests(unittest.TestCase):
    def test_idle_prefetch_merges_cancels_and_yields_to_visible_charts(self):
        module=Path('src/app/static/full_analysis.js').read_text()
        helpers=module[module.index('function completeSummary('):module.index('function validCustomPhase(')]
        setup=r'''
var tasks=new Map(),serial=0,renderQueue=new Set(),state={rowRetryAt:new Map()},calls=[],release=null,delayed=false,wrong=false;
var w={requestIdleCallback:cb=>{tasks.set(++serial,cb);return serial;},cancelIdleCallback:id=>tasks.delete(id)};
function unique(a){return Array.from(new Set(a));}function key(p){return JSON.stringify([p.date,p.wafer_id]);}function stamp(p){return p.date;}
function controller(){var listeners=new Set();return {signal:{aborted:false,addEventListener:(n,fn)=>listeners.add(fn),removeEventListener:(n,fn)=>listeners.delete(fn)},abort:function(){this.signal.aborted=true;Array.from(listeners).forEach(fn=>fn());}};}
function row(sensors){return {date:'2026-11-19',wid:'w',sensor_metrics:{mean:{P:{1:2},T:{1:5}},min:{},std:{},count:{P:{1:1},T:{1:1}}},peaks:{P:{1:2},T:{1:5}},step_timing:{steps:{}},valve_phases:{version:2},...(sensors?{summary_sensors:sensors}:{})};}
async function fetchTrendBatch(source,model,kind,batch){calls.push(batch);if(delayed)await new Promise(r=>release=r);return {model_id:wrong?'other':model,wafers:batch.map(p=>({...row(),wid:p.wid}))};}
function ok(v,m){if(!v)throw Error(m);}function runIdle(){var task=tasks.entries().next().value;ok(!!task,'idle scheduled');tasks.delete(task[0]);task[1]();}async function tick(){for(var i=0;i<8;i++)await Promise.resolve();}
'''
        checks=r'''
(async function(){
 var points=[{date:'2026-11-19',wafer_id:'w'}],cache={},source={_stepTimingRows:cache},c=controller();state.source=source;state.controller=c;
 var partial=row(['P']);delete partial.sensor_metrics.mean.T;partial._differencePairs=['pair'];partial.sensor_metrics.mean.__difference__={1:7};cache[key(points[0])]=partial;
 ok(completeSummary(partial,['P'])&&!completeSummary(partial,['T'])&&!completeSummary(partial),'partial coverage never counts as full');
 var joined=mergeSummary(partial,row(['T']));ok(completeSummary(joined,['P','T'])&&!completeSummary(joined),'coverage accumulates across option changes');
 prefetchSummaries(points,source,'m',c);var job=state.backgroundQuery;
 ok(job.active&&calls.length===0,'returns before background requests');renderQueue.add('visible');runIdle();await tick();ok(calls.length===0&&tasks.size===1,'visible chart work takes priority');
 renderQueue.clear();delayed=true;runIdle();await tick();ok(calls.length===1&&job.active,'one low priority request at a time');c.abort();release();await job.promise;
 ok(!job.active&&cache[key(points[0])]===partial,'late aborted response cannot replace cache');
 delayed=false;c=controller();state.controller=c;prefetchSummaries(points,source,'m',c);job=state.backgroundQuery;runIdle();await job.promise;
 ok(!job.active&&job.completed===1&&!job.error&&completeSummary(cache[key(points[0])]),'background full statistics eventually complete');
 ok(cache[key(points[0])].sensor_metrics.mean.__difference__[1]===7&&cache[key(points[0])]._differencePairs[0]==='pair','full rows preserve paired-difference measurements');
 cache[key(points[0])]=partial;c=controller();state.controller=c;prefetchSummaries(points,source,'m',c);job=state.backgroundQuery;c.abort();await job.promise;ok(tasks.size===0&&!job.active,'abort cancels pending idle callback');
 wrong=true;c=controller();state.controller=c;prefetchSummaries(points,source,'m',c);job=state.backgroundQuery;runIdle();await job.promise;
 ok(!!job.error&&cache[key(points[0])]===partial,'different model never contaminates cache');
 wrong=false;c=controller();state.controller=c;prefetchSummaries(points,source,'m',c);job=state.backgroundQuery;
 cancelForegroundQuery(true);ok(!c.signal.aborted&&job.active&&tasks.size===1,'cold sensor changes keep existing background work alive');
 var nextController=controller();state.controller=nextController;var reused=prefetchSummaries(points.slice(),source,'m',nextController);
 ok(reused===job&&tasks.size===1&&!c.signal.aborted,'same period resumes the original warm queue instead of starting over');
 runIdle();await job.promise;ok(completeSummary(cache[key(points[0])])&&!job.error,'warming completes even after the foreground controller changes');
 cache[key(points[0])]=partial;c=controller();state.controller=c;prefetchSummaries(points,source,'m',c);job=state.backgroundQuery;
 nextController=controller();state.controller=nextController;cancelForegroundQuery(false);await job.promise;
 ok(c.signal.aborted&&nextController.signal.aborted&&!job.active&&tasks.size===0,'explicit query restart cancels both foreground and background owners');

 cache[key(points[0])]=row();cache.other=row();var beforeTrim=JSON.stringify(cache[key(points[0])]);var originalRow=cache[key(points[0])];
 trimSummaryCache(cache,points,['P']);ok(Object.keys(cache).length===1&&Object.keys(cache[key(points[0])].sensor_metrics.mean).join()==='P'&&completeSummary(cache[key(points[0])],['P'])&&!completeSummary(cache[key(points[0])],['T']),'cache trimming keeps only requested wafer/sensor coverage');
 ok(JSON.stringify(originalRow)===beforeTrim,'cache trimming never changes source measurements');
 cache[key(points[0])]=row(['P']);trimSummaryCache(cache,points,['T']);ok(!completeSummary(cache[key(points[0])],['T']),'trimming cannot pretend an unrequested sensor is already loaded');
 cache[key(points[0])]=row();cache.other=row();var retained=JSON.stringify(cache[key(points[0])]);trimSummaryCache(cache,points,null);ok(Object.keys(cache).length===1&&JSON.stringify(cache[key(points[0])])===retained&&completeSummary(cache[key(points[0])],['T','P']),'period-only pruning retains warmed channels and full coverage');
 state.backgroundBudgetBytes=1;var beforeBudget=calls.length;c=controller();state.controller=c;
 var budgetJob=prefetchSummaries(points,source,'m',c);runIdle();await budgetJob.promise;
 ok(budgetJob.limited&&budgetJob.phase==='budget'&&calls.length===beforeBudget,'background warming stops before requesting data when resident budget is full');
 ok(budgetJob.points.length===0&&budgetJob.source===null&&budgetJob.controller===null,'completed budget-limited job keeps only lightweight status');
 print('PASS background priority, coverage, merge and cancellation');
})().then(()=>imports.mainloop.quit('test')).catch(e=>{printerr(e.stack);imports.system.exit(1)});imports.mainloop.run('test');
'''
        result=subprocess.run(['gjs','-c',setup+helpers+checks],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
