"""Density outlier ranking uses complete phase measurements and isolated recipe populations."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
class PhaseClusterPreviewTests(unittest.TestCase):
    def run_js(self, checks):
        source = Path('src/app/static/full_analysis.js').read_text()
        index = Path('src/app/static/index.html').read_text()
        shared = index[index.index('function trendSensorArea('):index.index('function trendSensorCompare(')]
        shared += index[index.index('function curationSensorPriority('):index.index('function curationSensorAreas(')]
        setup = '''
var window={},sessionStorage={getItem:()=>null};
function sensorTrendEquipment(p){return p.tool;}
const GLib=imports.gi.GLib;
function setTimeout(fn,ms){return GLib.timeout_add(GLib.PRIORITY_DEFAULT,ms,()=>{fn();return GLib.SOURCE_REMOVE;});}
function ok(v,m){if(!v)throw Error(m);}
'''
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder)/'cluster.js'
            script.write_text(setup+shared+source+'\nvar u=window.FullAnalysis.utils;\n'+checks)
            result = subprocess.run(['gjs',str(script)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_density_clusters_and_noise_are_not_score_thresholds(self):
        self.run_js('''
var original=[100,10,10,10,10,10,-100,10],copy=JSON.stringify(original),r=u.clusterOutliers(original);
ok(r.eligible&&r.outliers.slice().sort((a,b)=>a-b).join()==='0,6','both high and low isolated points are noise');
ok(JSON.stringify(original)===copy,'input measurements remain unchanged');
ok(u.clusterOutliers(Array(20).fill(0)).eligible&&!u.clusterOutliers(Array(20).fill(0)).outliers.length,'constant zero is a valid cluster');
ok(!u.clusterOutliers([1,2,3,4]).eligible,'fewer than five observations are excluded');
ok(!u.clusterOutliers([0,100,200,300,400]).eligible,'absence of a dense cluster is not counted as every wafer anomalous');
var multi=u.clusterOutliers(Array(10).fill(10).concat(Array(10).fill(20),[100]));
ok(multi.eligible&&multi.outliers.join()==='20','several dense clusters are valid and only noise is counted');
var sparse=u.clusterOutliers(Array(20).fill(10).concat([100,200,300,null,Infinity,NaN]));
ok(sparse.count===23&&sparse.outliers.length===3,'all valid observations participate and missing values are excluded');
''')

    def test_small_value_differences_are_not_cluster_noise(self):
        self.run_js('''
var near=u.clusterOutliers(Array(20).fill(100).concat([99.5,100.5,101]));
ok(near.eligible&&!near.outliers.length&&near.epsilon>=1,'sub-percent variation joins the dense population');
var separated=u.clusterOutliers(Array(20).fill(100).concat([99.5,100.5,105]));
ok(separated.outliers.join()==='22','materially separated wafer still counts as noise');
ok(!u.clusterOutliers(Array(20).fill(-100).concat([-100.5,-99.5])).outliers.length,'negative sensors use absolute median for the tolerance');
ok(!u.clusterOutliers(Array(20).fill(.002).concat([.002001])).outliers.length,'small-unit sensors use proportional tolerance');
ok(!u.clusterOutliers(Array(20).fill(0).concat([1e-10])).outliers.length,'near-zero numerical jitter is ignored');
ok(u.chamberLabel('dsv1')==='DSV1'&&u.chamberLabel('DsV12')==='DSV12','chamber display uses consistent uppercase');
''')

    def test_ranking_uses_full_counts_and_recipe_isolation(self):
        self.run_js('''
var points=[],cache={};
for(var i=0;i<220;i++){
 var p={tool:'EQ_A',chamber:'dsv1',recipe:'A',wafer_id:'w'+i,ts:new Date(1700000000000+i*1000).toISOString()};points.push(p);
 var metrics={mean:{},count:{}};
 ['S_A','S_B','S_C','S_D'].forEach((sensor,j)=>{var value=i<3-j?100*(i+1):10;metrics.mean[sensor]={1:value,2:value};metrics.count[sensor]={1:1,2:3};});
 cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]={sensor_metrics:metrics,valve_phases:{version:2,status:'ok',steps:{supply:[1],process:[2]}}};
}
var phase=['supply','가압','#00f'],candidate=u.clusterCandidate(points,cache,'S_A',phase);
ok(candidate.count===3&&candidate.assessed===220,'outlier count uses every valid wafer rather than plotted samples');
ok(u.compareClusters({count:4,assessed:100},{count:3,assessed:5})<0,'absolute number ranks before percentage');
var mixed=points.slice(0,3).map(p=>Object.assign({},p,{recipe:'SMALL'})).concat(points.slice(3));
var isolated=u.clusterCandidate(mixed,cache,'S_A',phase);
ok(isolated.count===0&&isolated.assessed===217&&isolated.excluded===3,'small recipe populations are excluded rather than compared to another recipe');
const loop=new GLib.MainLoop(null,false);
u.rankPhaseClusters(points,cache,['S_A','S_B','S_C','S_D'],[phase,['process','공정','#0f0']]).then(result=>{
 ok(result.top.length===3&&result.top.map(c=>c.count).join()==='3,3,2','top three tuples are ranked by complete outlier counts');
 ok(result.top.every(c=>c.equipment==='EQ_A'&&c.chamber==='dsv1'),'equipment and chamber identities remain attached to each result');
 loop.quit();
},e=>{printerr(e.stack);imports.system.exit(1);});loop.run();
''')

    def test_phase_related_sensors_rank_before_larger_unrelated_counts(self):
        self.run_js('''
function candidate(sensor,phase,count){return {sensor:sensor,phase:[phase,phase],count:count,assessed:100,equipment:'EQ_A',chamber:'dsv1'};}
var pairs=[['supply','p_005_PV','t_003_PV'],['wait','d_001_PV','p_005_PV'],['process','p_008_PV','p_005_PV'],['discharge','t_003_PV','d_001_PV']];
pairs.forEach(function(pair){var related=candidate(pair[1],pair[0],1),unrelated=candidate(pair[2],pair[0],20);ok(u.compareClusters(related,unrelated)<0,'stage related sensor outranks larger unrelated noise count');});
ok(u.compareClusters(candidate('p_005_PV','supply',3),candidate('h_005_PV','supply',2))<0,'related sensors still rank by complete count');
ok(u.compareClusters(candidate('t_003_PV','custom_1',3),candidate('p_005_PV','custom_1',2))<0,'custom phases retain count order without inventing a sensor assignment');
var points=[],cache={};
for(var i=0;i<30;i++){
 var p={tool:'EQ_A',chamber:'dsv1',recipe:'R',wafer_id:String(i),ts:new Date(1700000000000+i*1000).toISOString()};points.push(p);
 var metrics={mean:{},count:{}};['p_005_PV','t_003_PV','Unrelated'].forEach(function(sensor,j){metrics.mean[sensor]={1:i<j+1?100*(i+1):10};metrics.count[sensor]={1:1};});
 cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]={sensor_metrics:metrics,valve_phases:{version:2,status:'ok',steps:{supply:[1],discharge:[1]}}};
}
const loop=new GLib.MainLoop(null,false);
u.rankPhaseClusters(points,cache,['p_005_PV','t_003_PV','Unrelated'],[['supply','가압'],['discharge','배출']]).then(result=>{
 ok(result.top.map(c=>c.sensor+':'+c.phase[0]).join()==='t_003_PV:discharge,p_005_PV:supply,Unrelated:discharge','top three retain related candidates ahead of higher count unrelated candidates');loop.quit();
},e=>{printerr(e.stack);imports.system.exit(1);});loop.run();
''')

    def test_missing_phase_data_and_cancellation(self):
        self.run_js('''
var points=Array.from({length:10},(_,i)=>({tool:'A',chamber:'dsv1',recipe:'R',wafer_id:String(i),ts:'2026-01-01T00:00:00Z'}));
var candidate=u.clusterCandidate(points,{},'S',['supply','가압','#00f']);
ok(!candidate.count&&!candidate.assessed&&candidate.excluded===10,'missing phase measurements do not become zero values or outliers');
const loop=new GLib.MainLoop(null,false);
u.rankPhaseClusters(points,{},['S'],[['supply','가압','#00f']],{aborted:true}).then(()=>{printerr('cancelled analysis resolved');imports.system.exit(1);},e=>{ok(e.message.includes('취소'),'superseded analysis stops');loop.quit();});loop.run();
''')
