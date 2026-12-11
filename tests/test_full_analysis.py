"""Measured full-analysis calculations, REF scope and self-contained exports."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from src.app.export_html import build_export_html


class FullAnalysisTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_custom_phases_are_isolated_by_build_without_deleting_old_values(self):
        module = Path('src/app/static/full_analysis.js').read_text()
        script = r'''
var window={},sessionStorage={getItem:()=>null},stored={};
var phase={id:'custom_saved',name:'저장 단계',from:1,to:2};
stored['semes-full-analysis-custom-phases-v1']=JSON.stringify([phase]);
stored['semes-full-analysis-custom-phases-v2:install:old']=JSON.stringify([phase]);
var localStorage={getItem:k=>stored[k]||null};
'''+module+r'''
var app=window.FullAnalysis;
function ok(v,m){if(!v)throw Error(m);}
app.utils.restoreCustomPhases('install:new');
ok(!app.state.customPhases.length,'new build must not import legacy or previous-build definitions');
ok(!app.state.phases.some(id=>id.startsWith('custom_')),'old custom phases are not left selected');
stored[app.state.customStorageKey]=JSON.stringify([phase]);
app.utils.restoreCustomPhases('install:new');
ok(app.state.customPhases.length===1,'same build restores saved definitions');
app.utils.restoreCustomPhases('install:next');
ok(!app.state.customPhases.length,'subsequent build starts with no custom phases');
ok(stored['semes-full-analysis-custom-phases-v1']&&stored['semes-full-analysis-custom-phases-v2:install:old'],'older stored data is preserved outside the active build');
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'phase-build-scope.js'
            path.write_text(script)
            result = subprocess.run(['gjs', str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_offline_custom_phase_scope_tracks_ui_build(self):
        first = build_export_html('<script></script>', [], {}, {})
        same = build_export_html('<script></script>', [{'wafer_id': 'other'}], {}, {})
        changed = build_export_html('<script>/* new UI */</script>', [], {}, {})
        def scope(document):
            return re.search(r'"ui_build_scope": "([^"]+)"', document).group(1)
        self.assertEqual(scope(first), scope(same))
        self.assertNotEqual(scope(first), scope(changed))

    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_import_keeps_disjoint_analysis_and_reference_membership(self):
        module = Path('src/app/static/full_analysis.js').read_text()
        script = r'''
var window={},stored={};var sessionStorage={getItem:k=>stored[k]||null,setItem:(k,v)=>{stored[k]=v;},removeItem:k=>{delete stored[k];}};
function sensorTrendEquipment(p){return p.tool;}
'''+module+r'''
function ok(v,m){if(!v)throw Error(m);}
var app=window.FullAnalysis,u=app.utils;
var history=Array.from({length:10},(_,i)=>({tool:'EQ_A',chamber:'dsv1',recipe:'R',wafer_id:'w'+i,ts:new Date(Date.UTC(2026,0,1)+i*1000+123).toISOString()}));
var selected=[history[0],history[1],history[8],history[9]],refs=[history[2],history[3],history[6],history[7]];
var ranges=[[Date.parse(history[8].ts),Date.parse(history[9].ts)],[Date.parse(history[0].ts),Date.parse(history[1].ts)]];
ok(app.setSelection({analysis:{points:selected,timeSegments:ranges},reference:{points:refs.concat(refs.map(p=>Object.assign({},p,{tool:'FOREIGN'})))}},'same-model'),'both valid selections accepted before mounting');
ok(app.state.selection.waferKeys.length===4&&app.state.selection.from===selected[0].ts&&app.state.selection.to===selected[3].ts,'analysis preserves exact membership and millisecond endpoints');
ok(app.getRef().groups.length===1&&app.getRef().groups[0].equipment==='EQ_A','comparison keeps the same eligible scope as range analysis');
ok(app.state.selection.ranges.length===2&&app.state.selection.rangeByWafer[u.selectionKey(history[0])]===1&&app.state.selection.rangeByWafer[u.selectionKey(history[9])]===2,'range order and exact wafer membership are preserved independently of input order');
var matches=u.selectionFilter(app.state.selection),otherChamber=history.map(p=>Object.assign({},p,{chamber:'dsv2'})),otherRecipe=history.map(p=>Object.assign({},p,{recipe:'OTHER'})),otherEquipment=history.map(p=>Object.assign({},p,{tool:'EQ_B'}));
ok(history.filter(matches).map(p=>p.wafer_id).join()==='w0,w1,w8,w9','original cohort retains exact selected membership');
[otherChamber,otherRecipe,otherEquipment].forEach(function(points){ok(points.filter(matches).map(p=>p.wafer_id).join()==='w0,w1,w8,w9','new scope follows the original disjoint time ranges without filling the gap');});
ok(!matches(Object.assign({},history[0],{wafer_id:'unselected'})),'new wafer in original scope is not silently added');
var invalidState=app.state.selection;ok(!app.setSelection({analysis:{points:selected,timeSegments:[[Date.parse(history[0].ts),Date.parse(history[1].ts)]]}},'same-model')&&app.state.selection===invalidState,'incomplete range metadata cannot replace a valid transfer');
ok(u.normalizeSelectionRanges([[0,10],[5,20],[20,30]],[]).length===1,'overlapping or touching intervals merge into one boundary group');
ok(app.state.equipments.join()==='EQ_A'&&app.state.equipmentChambers.EQ_A.join()==='dsv1'&&app.state.recipe==='R','scope initialized from analysis rather than comparison');
var mixed=history.concat(history.map(p=>Object.assign({},p,{tool:'OTHER'})),history.map(p=>Object.assign({},p,{recipe:'OTHER'})));
ok(u.refPoints(mixed,app.getRef()).map(p=>p.wafer_id).join()==='w2,w3,w6,w7','exact reference excludes gaps and simultaneous foreign scope');
ok(u.refPoints(mixed,JSON.parse(stored['semes-full-analysis-ref-v1'])).length===4,'session REF preserves exact membership');
var previous=app.state.selection;ok(!app.setSelection({analysis:{points:[]},reference:{points:refs}},'same-model')&&app.state.selection===previous,'empty analysis cannot overwrite valid transfer');
app.clearSelection(false);ok(!app.state.selection&&app.getRef(),'analysis connection can be released without deleting REF');
app.saveRef({from:refs[0].ts,to:refs[3].ts,groups:[{equipment:'EQ_A',chambers:['dsv1']}],recipes:['R']},'same-model');
ok(u.refPoints(mixed,app.getRef()).length===6,'manual REF without membership still uses its full period');
ok(app.setSelection({analysis:{points:selected}},'same-model')&&!app.getRef(),'no-reference transfer clears stale REF and keeps exact analysis membership');
ok(app.state.selection.ranges.length===1,'old imports without range metadata never guess boundaries from time gaps');
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'selection-transfer.js'
            path.write_text(script+'\nvoid 0;')
            result = subprocess.run(['gjs', str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_custom_phase_restoration_and_complete_range_statistics(self):
        module = Path('src/app/static/full_analysis.js').read_text()
        setup = r'''
var window={},sessionStorage={getItem:()=>null};
var saved=[{id:'custom_saved',name:'직접 지정',from:1,to:2},
 {id:'custom_saved',name:'중복 ID',from:3,to:4},
 {id:'custom_zero',name:'스텝 0',from:0,to:2},
 {id:'custom_fraction',name:'소수',from:1.5,to:2},
 {id:'custom_huge',name:'과도한 범위',from:1,to:10001},
 {id:'process',name:'기본 ID 덮어쓰기',from:1,to:2}];
var localStorage={getItem:()=>JSON.stringify(saved)};
'''
        checks = r'''
function ok(v,m){if(!v)throw Error(m);}
var a=window.FullAnalysis,u=a.utils;
u.restoreCustomPhases('fixture-build');
ok(a.state.customPhases.length===1&&a.state.phases.includes('custom_saved'),'valid saved range restored, invalid or duplicate definitions excluded');
ok(!u.validCustomPhase({id:'custom_x',name:' ',from:1,to:2}),'empty name rejected');
ok(!u.validCustomPhase({id:'custom_x',name:'x',from:2,to:1}),'reverse range rejected');
var typeState=window.FullAnalysis.state,typeScope={model:'A',selectionRanges:[[0,10],[20,30]]};
ok(u.chartTypeKey(typeScope,'S',1)!==u.chartTypeKey(typeScope,'S',2)&&u.chartTypeKey(typeScope,'S',1)!==u.chartTypeKey(typeScope,'T',1),'individual chart types are isolated by sensor and range');
ok(u.chartTypeKey(typeScope,'S',1)!==u.chartTypeKey({model:'B',selectionRanges:[[0,10]]},'S',1)&&u.chartTypeKey(typeScope,'S',1)!==u.chartTypeKey({model:'A',selectionRanges:[[1,11]]},'S',1),'model and interval changes cannot inherit another graph override');
typeState.chartType='box';typeState.chartTypes.set(u.chartTypeKey(typeScope,'S',1),'scatter');ok(u.rowChartType(typeScope,'S',1)==='scatter'&&u.rowChartType(typeScope,'S',2)==='box'&&u.rowChartType(typeScope,'T',1)==='box','one graph can return to scatter while all other graphs stay boxed');typeState.chartTypes.clear();typeState.chartType='scatter';
var distribution=[100,4,1,3,2],box=u.boxSummary(distribution);
ok(JSON.stringify(box)===JSON.stringify({count:5,min:1,max:100,q1:2,median:3,q3:4,lower:1,upper:4,outsideCount:1}),'box quartiles and Tukey whiskers use all valid observations');
ok(distribution.join()==='100,4,1,3,2','box statistics never reorder source values');
var pair=u.boxSummary([-2,2]);ok(pair.q1===-1&&pair.median===0&&pair.q3===1&&pair.lower===-2&&pair.upper===2,'quartiles interpolate evenly between adjacent values');
var singleton=u.boxSummary([0,null,NaN,Infinity,undefined,'3']);ok(singleton.count===1&&singleton.q1===0&&singleton.median===0&&singleton.q3===0&&singleton.lower===0&&singleton.upper===0,'zero and singleton observations remain valid without fabricated missing values');
ok(u.boxSummary([])===null&&u.boxSummary([null,NaN])===null,'empty distributions do not create boxes');
var constant=u.boxSummary([5,5,5,5]);ok(constant.outsideCount===0&&constant.lower===5&&constant.upper===5,'constant distributions remain visible with zero IQR');
var row={valve_phases:{version:2,status:'missing'},
 sensor_metrics:{mean:{S:{1:4,2:10}},min:{S:{1:1,2:-5}},std:{S:{1:2,2:4}},count:{S:{1:1,2:3}}},
 peaks:{S:{1:8,2:20}},step_timing:{steps:{1:{seconds:5},2:{seconds:7}}}};
var phase=u.phaseCatalog().find(p=>p[0]==='custom_saved');
ok(u.positiveSteps(row,phase).join()==='1,2','manual range includes both boundaries without automatic phase mapping');
ok(!u.positiveSteps(row,'process').length,'manual selection does not invent automatic mapping');
ok(u.phaseValue(row,'S',phase,'mean')===8.5,'manual mean weights measured samples');
ok(Math.abs(u.phaseValue(row,'S',phase,'std')-Math.sqrt(19.75))<1e-9,'manual pooled population deviation');
ok(u.phaseValue(row,'S',phase,'min')===-5&&u.phaseValue(row,'S',phase,'max')===20,'manual extrema cover full range');
ok(u.phaseValue(row,'__duration__',phase,'mean')===12,'manual duration sums all specified steps');
a.state.customPhases[0].from=2;
ok(u.phaseValue(row,'S',phase,'mean')===8.5&&u.phaseValue(row,'S','custom_saved','mean')===10,'range snapshot stays stable when current definition changes');
row.sensor_metrics.count.S[2]=null;ok(u.phaseValue(row,'S',phase,'mean')===null,'missing count never produces partial or unweighted mean');
row.sensor_metrics.count.S[2]=3;row.sensor_metrics.mean.S[2]=null;
ok(u.phaseValue(row,'S',phase,'mean')===null,'missing step mean never becomes partial range mean');
row.step_timing.steps[2].seconds=null;ok(u.phaseValue(row,'__duration__',phase,'mean')===null,'missing step duration never becomes partial sum');
ok(u.phaseValue(null,'S',phase,'mean')===null,'missing archive remains unavailable');
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'custom-phases.js'
            path.write_text(setup+module+checks+'\nvoid 0;')
            result = subprocess.run(['gjs', str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_sensor_axis_ranges_and_measurement_only_preparation(self):
        module = Path('src/app/static/full_analysis.js').read_text()
        setup = "var window={},sessionStorage={getItem:()=>null};function sensorTrendEquipment(p){return p.tool;}"
        checks = r'''
function ok(v,m){if(!v)throw Error(m);}
var app=window.FullAnalysis,u=app.utils;
[280,620,1440].forEach(width=>[1,2,4,20].forEach(phases=>[1,6,24].forEach(count=>{
 var sets=Array.from({length:count},(_,i)=>({ref:i%2===1,segment:{equipment:i<count/2?'A':'B'}})),g=u.chartGeometry(width,phases,sets,'overview');
 ok(Math.abs(g.width-width)<1e-6&&g.chamber>0&&g.axis>0,'overview fits every phase/chamber/reference combination without negative widths');
})));
var sets=Array.from({length:12},()=>({ref:false,segment:{equipment:'A'}}));
ok(u.chartGeometry(620,4,sets,'fit').chamber>=300&&u.chartGeometry(620,4,sets,'detail').chamber===300,'normal scroll layouts retain readable columns');
ok(u.parseYAxisRange('','')===null,'empty inputs restore automatic scaling');
var range=u.parseYAxisRange('-5','12.5');ok(range.min===-5&&range.max===12.5,'negative and fractional bounds supported');
[['','1'],['0',''],['5','5'],['10','-10'],['NaN','1'],['-Infinity','1'],['-1e308','1e308']].forEach(pair=>{var rejected=false;try{u.parseYAxisRange(pair[0],pair[1]);}catch(e){rejected=true;}ok(rejected,'invalid axis range rejected '+pair);});
var d={model:'first'},k=u.yAxisKey(d,'S','mean');app.state.yAxes.set(k,range);
ok(app.state.yAxes.get(u.yAxisKey(d,'S','mean'))===range,'same model, sensor and statistic retain their range');
ok(!app.state.yAxes.has(u.yAxisKey(d,'other','mean'))&&!app.state.yAxes.has(u.yAxisKey(d,'S','max'))&&!app.state.yAxes.has(u.yAxisKey({model:'second'},'S','mean')),'sensor, statistic and model ranges are independent');
var points=Array.from({length:220},(_,i)=>({tool:'EQ',chamber:'dsv1',recipe:'R',wafer_id:'w'+i,ts:new Date(1700000000000+i*1000).toISOString(),ratio:i===117?100:.1})),cache={};
points.forEach((p,i)=>cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]={valve_phases:{version:2,status:'ok',steps:{process:[1]}},sensor_metrics:{mean:{S:{1:i===117?1000:10}}}});
var display={current:points,reference:points.slice(0,6),useRef:true,equipments:['EQ'],equipmentChambers:{EQ:['dsv1']},cache:cache};
var before=JSON.stringify(cache),row=u.rowsFor(display,['S'])[0],prep=u.prepare(row,display,'mean',['process']);
ok(!('anomalies' in prep),'full analysis does not compute average deviation');
var analysisSet=prep.sets.find(s=>!s.ref),referenceSet=prep.sets.find(s=>s.ref);
ok(analysisSet.sample.length===220&&analysisSet.sample.map(p=>p.wafer_id).join()===u.thin(points,320).points.map(p=>p.wafer_id).join(),'all measured wafers below the 320 limit are retained');
ok(referenceSet.sample.length===6,'reference measured values remain available');
ok(JSON.stringify(cache)===before,'axis and display preparation preserve measured data');
var boundaries=[[Date.parse(points[0].ts),Date.parse(points[116].ts)],[Date.parse(points[117].ts),Date.parse(points[117].ts)],[Date.parse(points[118].ts),Date.parse(points[219].ts)]];
ok(app.setSelection({analysis:{points:points,timeSegments:boundaries}},'first'),'three ranges transfer');
var imported=Object.assign({},display,{selectionRanges:app.state.selection.ranges,rangeByWafer:app.state.selection.rangeByWafer}),sampled=u.prepare(u.rowsFor(imported,['S'])[0],imported,'mean',['process']);
[0,116,117,118,219].forEach(i=>ok(sampled.sets.find(s=>!s.ref).sample.includes(points[i]),'sampling retains every range endpoint including one-wafer range'));
ok(u.selectionRangeRuns(sampled.sets.find(s=>!s.ref).sample,imported.rangeByWafer).map(r=>r.number).join()==='1,2,3','all range transitions survive sampling');
ok(u.selectionRangeRuns(points.filter((p,i)=>i<117||i>117),imported.rangeByWafer).map(r=>r.number).join()==='1,3','a chamber without a middle range keeps original range labels');
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'axis-ranges.js'
            path.write_text(setup+module+checks+'\nvoid 0;')
            result = subprocess.run(['gjs', str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_offline_export_embeds_full_analysis_module(self):
        source = Path('src/app/static/index.html').read_text()
        html = build_export_html(source, [], {}, {})
        self.assertIn('id="view-full-analysis"', html)
        self.assertNotIn('src="/static/full_analysis.js"', html)
        self.assertIn('w.FullAnalysis=', html)
        self.assertIn('공정 단계별 분석 레시피 선택', html)
        self.assertNotIn('전체분석', html)
        self.assertNotIn('전체 분석', html)

    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_offline_metadata_preserves_equipment_and_saved_composite(self):
        wafers = [dict(wafer_id='record', ts='2026-11-05T12:00:00', tool='EQ_EXPLICIT',
                       equipment='EQ_EXPLICIT', chamber='dsv1', recipe='A', ratio=.2,
                       score_components={'integrated': {'ratio': 2., 'stored_result': True}})]
        html = build_export_html('<script></script>', wafers, {}, {'model_id': 'fixture'})
        script = re.search(r'<script>([\s\S]*?)</script>', html).group(1)
        setup = "var window={},document={addEventListener:function(){}};const loop=new imports.gi.GLib.MainLoop(null,false);"
        check = """
window.fetch('/api/scatter?chamber=all').then(r=>r.json()).then(data=>{
 var p=data.points[0];if(p.tool!=='EQ_EXPLICIT'||p.score_components.integrated.ratio!==2)
  throw Error('offline analysis lost equipment scope or saved composite verdict');
 loop.quit();}).catch(e=>{printerr(e.stack);imports.system.exit(1);});loop.run();
"""
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'offline.js';path.write_text(setup+script+check)
            result=subprocess.run(['gjs',str(path)],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    @unittest.skipUnless(shutil.which('gjs'), 'requires SpiderMonkey')
    def test_measured_phase_values_scope_and_sampling(self):
        html = Path('src/app/static/index.html').read_text()
        helpers = html[html.index('var INTEGRATED_SCORE_MODE='):html.index('var SC_SENSOR_VIEW_STATE=')]
        module = Path('src/app/static/full_analysis.js').read_text()
        checks = r'''
var u=window.FullAnalysis.utils;
function ok(v,m){if(!v)throw Error(m);}
var row={valve_phases:{version:2,status:'ok',steps:{process:[0,1,1,-1,2.5]}},
 sensor_metrics:{mean:{T_950:{1:10}},min:{T_950:{1:-2}},std:{T_950:{1:0}}},
 peaks:{T_950:{1:14}},step_timing:{steps:{1:{seconds:0}}}};
ok(u.positiveSteps(row,'process').join()==='1','only actual positive integral steps');
ok(u.positiveSteps({valve_phases:{version:2,status:'missing'}},'process').length===0,'no invented phase mapping');
[['mean',10],['min',-2],['std',0],['max',14]].forEach(x=>ok(u.value(row,'T_950',1,x[0])===x[1],'exact '+x[0]));
ok(u.value(row,'__duration__',1,'max')===0,'zero-second duration remains valid');
ok(u.value(row,'T_950',2,'mean')===null&&u.value(row,'unknown',1,'mean')===null,'missing measurements remain missing');
var phaseRow={valve_phases:{version:2,status:'ok',steps:{process:[1,2]}},sensor_metrics:{mean:{T_950:{1:10,2:20}},min:{T_950:{1:1,2:-2}},std:{T_950:{1:2,2:3}},count:{T_950:{1:3,2:2}}},peaks:{T_950:{1:14,2:25}},step_timing:{steps:{1:{seconds:5},2:{seconds:7}}}};
ok(u.phaseValue(phaseRow,'T_950','process','mean')===14,'phase mean weights measured samples rather than step means');
ok(Math.abs(u.phaseValue(phaseRow,'T_950','process','std')-Math.sqrt(30))<1e-9,'pooled population deviation includes between-step variance');
ok(u.phaseValue(phaseRow,'T_950','process','min')===-2&&u.phaseValue(phaseRow,'T_950','process','max')===25,'phase extrema use all steps');
ok(u.phaseValue(phaseRow,'__duration__','process','mean')===12,'phase duration sums actual seconds');
ok(u.stepRange([1,2,4,6,7])==='스텝 1–2, 4, 6–7','step labels preserve noncontiguous ranges');
phaseRow.sensor_metrics.count.T_950[2]=null;ok(u.phaseValue(phaseRow,'T_950','process','mean')===null,'missing counts never become unweighted step mean');
phaseRow.sensor_metrics.mean.T_950[2]=null;ok(u.phaseValue(phaseRow,'T_950','process','mean')===null,'missing step never produces partial phase mean');
phaseRow.step_timing.steps[2].seconds=null;ok(u.phaseValue(phaseRow,'__duration__','process','mean')===null,'partial duration remains missing');
ok(u.phaseValue(row,'T_950','wait','mean')===null,'unknown phase remains missing');
var many=Array.from({length:220},(_,i)=>({tool:'EQ_A',chamber:'dsv1',recipe:'A',wafer_id:'w'+i,ts:new Date(1700000000000+i*1000).toISOString(),ratio:i>=200?2:.2}));
var sample=u.thin(many,160);ok(sample.points.length===160&&sample.points[0]===many[0]&&sample.points[159]===many[219],'sampling preserves time order and both endpoints');
ok(u.thin(many.map(p=>Object.assign({},p,{ratio:100})),160).points.map(p=>p.wafer_id).join()===sample.points.map(p=>p.wafer_id).join(),'sampling is independent of anomaly scores');
var reference={from:many[0].ts,to:many[2].ts,groups:[{equipment:'EQ_A',chambers:['dsv1']}],recipes:['A']};
ok(u.refPoints(many,reference).length===3,'REF includes both endpoints');
ok(!u.refPoints(many.map(p=>Object.assign({},p,{recipe:'B'})),reference).length,'REF recipe scope');
var points=many.slice(0,6),cache={};points.forEach((p,i)=>{cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]={valve_phases:{version:2,status:'ok',steps:{supply:[1],process:[1]}},sensor_metrics:{mean:{T_950:{1:i===5?100:10}}}};p.ratio=i===5?2:.2;});
var display={equipments:['EQ_A','EQ_B'],equipmentChambers:{EQ_A:['dsv1','dsv2'],EQ_B:['dsv2','dsv1']},current:points,reference:points.slice(0,5),useRef:true,ref:{},cache:cache};
var rows=u.rowsFor(display,['T_950']);ok(rows.length===1&&rows[0].segments.length===4,'all equipment and chambers share one sensor row');
ok(rows[0].segments.map(s=>s.equipment+':'+s.label).join()==='EQ_A:dsv1,EQ_A:dsv2,EQ_B:dsv1,EQ_B:dsv2','equipment order preserved and chambers sorted');
ok(rows[0].segments.every(s=>s.points.every(p=>p.tool===s.equipment&&p.chamber===s.label)),'chambers with same name never mix equipment data');
var ordered=u.rowsFor(display,['T_950','P_950']);ok(ordered.map(r=>r.sensor).join()==='T_950,P_950','row per selected sensor independent of equipment count');
var empty=Object.assign({},display,{equipmentChambers:{EQ_A:['dsv1','dsv2'],EQ_B:[]}});ok(u.rowsFor(empty,['T_950'])[0].segments.length===2,'empty chamber selection removes equipment columns');
ok(u.rowsFor(Object.assign({},display,{equipments:[]}),['T_950']).length===0,'no equipment selected means no graph');
var reversed=Object.assign({},display,{equipments:['EQ_B','EQ_A']});ok(u.rowsFor(reversed,['T_950'])[0].segments.map(s=>s.equipment).join()==='EQ_B,EQ_B,EQ_A,EQ_A','equipment selection order controls horizontal layout');
ok(u.sortedChambers(['DSV10','DSV2','DSV1','DSV2']).join()==='DSV1,DSV2,DSV10','chambers use natural numeric sorting and deduplication');
var snapshot={groups:[{equipment:'EQ_B',chambers:['DSV10','DSV2','DSV1']},{equipment:'EQ_A',chambers:['dsv2','dsv1']}]};
ok(u.selectedGroups(snapshot).map(g=>g.equipment+':'+g.chambers.join('/')).join()==='EQ_B:DSV1/DSV2/DSV10,EQ_A:dsv1/dsv2','saved query groups also sort chambers while preserving equipment order');
ok(snapshot.groups[0].chambers.join()==='DSV10,DSV2,DSV1'&&display.equipmentChambers.EQ_B.join()==='dsv2,dsv1','sorting leaves input groups and chamber arrays unchanged');
var sameName=Object.assign({},display,{reference:points.map(p=>Object.assign({},p,{tool:'EQ_B'}))});ok(u.rowsFor(sameName,['T_950'])[0].segments[0].refMissing&&!u.rowsFor(sameName,['T_950'])[0].segments[0].ref.length,'same chamber name on another equipment never substitutes REF');
ok(rows[0].segments[1].refMissing&&!rows[0].segments[1].ref.length,'missing REF chamber stays empty with explicit notice');
ok(rows[0].segments.every(s=>s.ref.every(p=>p.tool===s.equipment&&p.chamber===s.label)),'REF always matches both equipment and chamber');
var dsv3=Object.assign({},display,{equipmentChambers:{EQ_A:['dsv3']},equipments:['EQ_A']});ok(!u.rowsFor(dsv3,['T_950'])[0].segments[0].ref.length,'DSV1 REF never appears in DSV3');
var rangeDisplay=Object.assign({},display,{current:[points[0],points[1],points[4],points[5]],selectionRanges:[[Date.parse(points[0].ts),Date.parse(points[1].ts)],[Date.parse(points[4].ts),Date.parse(points[5].ts)]],rangeByWafer:{}});
rangeDisplay.current.forEach(function(p,i){rangeDisplay.rangeByWafer[u.selectionKey(p)]=i<2?1:2;});
var sections=u.rangeSections(rangeDisplay);
ok(sections.length===2&&sections[0].number===1&&sections[1].number===2,'exact imported intervals have separately numbered sections');
ok(sections[0].display.current.map(p=>p.wafer_id).join()===points.slice(0,2).map(p=>p.wafer_id).join()&&sections[1].display.current.map(p=>p.wafer_id).join()===points.slice(4,6).map(p=>p.wafer_id).join(),'section membership never adds intermediate unselected wafers');
ok(sections.every(s=>s.display.reference===display.reference)&&rangeDisplay.current.length===4,'section projection retains shared REF without mutating selected cohort');
ok(u.rangeSections(display)[0].display===display,'ordinary period queries keep original layout');
var emptyRange=u.rangeSections(Object.assign({},rangeDisplay,{selectionRanges:rangeDisplay.selectionRanges.concat([[Date.parse(points[5].ts)+1000,Date.parse(points[5].ts)+2000]])}));ok(emptyRange.length===3&&emptyRange[2].number===3&&!emptyRange[2].display.current.length,'empty intervals retain their original section number without inventing wafers');

var fallback=u.rangeSections(Object.assign({},rangeDisplay,{rangeByWafer:{}}));ok(fallback[0].display.current.length===2&&fallback[1].display.current.length===2,'legacy metadata groups only existing selected wafers by their exact intervals');
var grouped=u.prepare(u.rowsFor(rangeDisplay,['T_950'])[0],rangeDisplay,'mean',['supply']);var regions=u.plotRegions(grouped.sets.find(s=>!s.ref),10,300);
ok(regions.length===2&&regions[0].left===10&&regions[1].left===160&&regions.every(r=>r.width===150),'same-graph range slots have aligned boundaries');
ok(regions[0].points.length===2&&regions[1].points.length===2&&regions.every(r=>r.sample.length===2),'range regions keep both full observations and sampled membership separate');
ok(u.plotRegions(grouped.sets.find(s=>s.ref),10,300).length===1,'REF remains a single comparison region');
[2,3,5].forEach(function(count){var segment={equipment:'EQ_A'},sets=[{ref:false,segment:segment,rangeGroups:Array.from({length:count},()=>({}))},{ref:true,segment:segment}];
 [620,2000].forEach(function(available){var g=u.chartGeometry(available,1,sets,'fit'),oldAnalysis=Math.max(300,(available-82)/2);ok(Math.abs(g.widths[0]-oldAnalysis)<1e-6,'automatic layout keeps original analysis width');ok(Math.abs(g.widths[0]/count-g.widths[1])<1e-6,'every selected interval and REF have equal width');ok(Math.abs(g.width-(82+g.widths[0]+g.widths[1]))<1e-6,'total geometry accounts for narrower REF');});
 [280,620,2000].forEach(function(available){[1,4,20].forEach(function(phases){var overview=u.chartGeometry(available,phases,sets,'overview');ok(Math.abs(overview.width-available)<1e-6,'overview continues to fit the viewport');ok(Math.abs(overview.widths[0]/count-overview.widths[1])<1e-6,'overview REF equals a single interval rather than all intervals combined');});});
 var detail=u.chartGeometry(620,4,sets,'detail');ok(Math.abs(detail.widths[0]/count-detail.widths[1])<1e-6,'detail layout keeps individual interval and REF widths equal');
});

var prep=u.prepare(rows[0],display,'mean',['supply','process']);
var memoState=window.FullAnalysis.state,memoBefore=memoState.cacheStats.phaseMisses,memoHits=memoState.cacheStats.phaseHits;
u.prepare(rows[0],display,'mean',['supply','process']);ok(memoState.cacheStats.phaseMisses===memoBefore&&memoState.cacheStats.phaseHits>memoHits,'repeated preparation reuses cached phase statistics');
var replacedCache=Object.assign({},cache),firstKey=JSON.stringify([points[0].ts.slice(0,10),points[0].wafer_id]);replacedCache[firstKey]=JSON.parse(JSON.stringify(cache[firstKey]));replacedCache[firstKey].sensor_metrics.mean.T_950[1]=999;
var updatedPrep=u.prepare(rows[0],Object.assign({},display,{cache:replacedCache}),'mean',['supply','process']);ok(updatedPrep.sets[0].values.get(firstKey).process===999&&prep.sets[0].values.get(firstKey).process===10,'replaced archive summaries cannot reuse stale memoized statistics');

ok(prep.sets[0].values.get(JSON.stringify([points[0].ts.slice(0,10),points[0].wafer_id])).process===10,'prepared phase values use measured summary');
ok(!('anomalies' in prep)&&prep.sets.find(s=>!s.ref).sample.length===points.length,'full analysis only prepares measured values without outlier classification');
window.FullAnalysis.saveRef({from:points[0].ts,to:points[2].ts,points:points.slice(0,3)},'model');
ok(window.FullAnalysis.getRef().groups[0].equipment==='EQ_A','Overview selection saves REF scope');
window.FullAnalysis.saveRef({from:points[3].ts,to:points[4].ts,points:points.slice(3,5)},'model');
ok(window.FullAnalysis.getRef().from===points[3].ts,'single REF replaced');
ok(storage['semes-full-analysis-ref-v1'],'REF uses session storage');
window.FullAnalysis.clearRef();ok(!window.FullAnalysis.getRef()&&!storage['semes-full-analysis-ref-v1'],'REF clear');
'''
        setup = '''var window={},SC_RULE=null,storage={};var sessionStorage={getItem:k=>storage[k]||null,setItem:(k,v)=>{storage[k]=v;},removeItem:k=>{delete storage[k];}};function sensorTrendEquipment(p){return p.tool;}function dispFirstOn(){return true;}'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checks.js'
            path.write_text(setup+helpers+module+checks+'\nvoid 0;')
            result = subprocess.run(['gjs', str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)


class ValveScopeRevisionTests(unittest.TestCase):
    def test_scope_change_invalidates_browser_revision(self):
        import ast
        import hashlib
        import json
        import os
        import threading
        from unittest.mock import patch
        tree = ast.parse(Path('src/app/server.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'api_full_analysis_revision')
        node.decorator_list = []
        scope = dict(os=os, hashlib=hashlib, json=json, IDENTITY='test',
                     _hist_index_ensure=lambda: None, _HIST_LOCK=threading.RLock(), _HIST_IDX={'epoch': 1, 'revision': 1},
                     _model_id=lambda: 'model', _view_model_id=lambda: 'model', api_sensors=lambda: ['sensor'], _recipe_mult_sig=lambda: 'same', _score_mode=lambda: 'same')
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<revision>', 'exec'), scope)
        with patch('src.app.sensor_differences.VALVE_PHASE_SCOPE', 'legacy_all_recorded_valves'):
            previous = scope['api_full_analysis_revision']()
        current = scope['api_full_analysis_revision']()
        self.assertEqual(previous['model_id'], current['model_id'])
        self.assertNotEqual(previous['revision'], current['revision'])
