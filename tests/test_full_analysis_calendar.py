"""Calendar selections use time unions without relaxing imported wafer membership."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which('gjs'),'requires SpiderMonkey')
class CalendarAnalysisTests(unittest.TestCase):
    def test_union_boundaries_new_scopes_and_import_isolation(self):
        module=Path('src/app/static/full_analysis.js').read_text()
        script="var window={},sessionStorage={getItem:()=>null};function sensorTrendEquipment(p){return p.tool;}\n"+module+r'''
var app=window.FullAnalysis,u=app.utils;function ok(v,m){if(!v)throw Error(m);}
function wafer(i,tool='EQ_A',chamber='dsv1',recipe='R'){return {tool,chamber,recipe,wafer_id:'w'+i,ts:new Date(1700000000000+i*1000).toISOString()};}
var points=Array.from({length:10},(_,i)=>wafer(i)),at=i=>Date.parse(points[i].ts);
var ranges=u.normalizeSelectionRanges([[at(8),at(9)],[at(1),at(2)],[at(1),at(2)]],[]);
ok(ranges.length===2&&ranges[0][0]===at(1)&&ranges[1][1]===at(9),'periods sorted and duplicate intervals merged');
var selection={kind:'calendar',ranges,waferKeys:[]},filter=u.selectionFilter(selection);
ok(points.filter(filter).map(p=>p.wafer_id).join()==='w1,w2,w8,w9','inclusive boundaries and excluded middle gap');
ok(filter(wafer(1,'EQ_B','dsv3','NEW'))&&!filter(wafer(5,'EQ_B','dsv3','NEW')),'adding equipment chamber or recipe retains the time union');
var cache={};points.forEach((p,i)=>cache[JSON.stringify([p.ts.slice(0,10),p.wafer_id])]={valve_phases:{version:2,status:'ok',steps:{process:[1]}},sensor_metrics:{mean:{S:{1:i}},count:{S:{1:1}}}});
var independent={independentRanges:true,selectionRanges:[[at(0),at(9)],[at(1),at(2)],[at(1),at(2)]],current:points,reference:[],useRef:false,equipments:['EQ_A'],equipmentChambers:{EQ_A:['dsv1']},cache};
var sections=u.rangeSections(independent);ok(sections.map(s=>s.display.current.length).join()==='10,2,2','nested and identical intervals remain distinct sections');
var prepared=u.prepare(u.rowsFor(independent,['S'])[0],independent,'mean',['process']);
ok(prepared.sets[0].rangeGroups.map(g=>g.sample.length).join()==='10,2,2'&&prepared.sets[0].rangeGroups.every(g=>g.sample.includes(points[1])),'shared wafer is sampled separately in all of its periods');

app.state.calendarRanges=ranges;app.state.calendarDirty=true;
ok(app.setSelection({analysis:{points:[points[1],points[8]],timeSegments:ranges}},'m'),'Overview import remains supported');
ok(!app.state.calendarRanges.length&&!app.state.calendarDirty,'Overview import resets calendar drafts');
var imported=u.selectionFilter(app.state.selection),extra={...points[1],wafer_id:'extra'};
ok(imported(points[1])&&!imported(extra),'Overview exact wafer membership is not converted into a calendar filter');
app.clearSelection(false);ok(!app.state.selection&&!app.state.calendarRanges.length,'clear removes both selection modes');
'''
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'calendar.js';path.write_text(script)
            result=subprocess.run(['gjs',str(path)],text=True,capture_output=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
