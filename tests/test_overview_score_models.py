"""Card counts use the exact calibrated score contract of the four scatter modes."""
import ast
from src.app.equipment_models import EquipmentEngineRouter
from src.app.equipment_dashboard import equipment_id,equipment_rows
import datetime as dt
from pathlib import Path
from types import SimpleNamespace
import copy
import numpy as np
import pytest


def fixture_api(rows):
    tree = ast.parse(Path('src/app/server.py').read_text())
    names = {'_parse_ts', '_bucket_bounds', '_range_window', 'api_overview', '_recent_chamber_status', '_overview_model_rows', '_disp_band', '_overview_candidates','_overview_shared_input','_OverviewInput'}
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    for fn in functions:
        fn.decorator_list = []
    ns = dict(equipment_id=equipment_id,equipment_rows=equipment_rows,_overview_versions=lambda:{},_AGG_TTL=20.,_relive_rows=lambda rows:rows,_raw_history_for_current_model=lambda equipment_ids=None:rows,_equipment_aux_versions=lambda rows:{},row_equipment=lambda row:row.get('equipment',''),dt=dt, np=np, Dict=dict, Query=lambda default, **kw: default,
        HTTPException=__import__('fastapi').HTTPException,
        _history_for_current_model=lambda equipment_ids=None: rows,
        _agg_cached=lambda *a: None, _agg_store=lambda *a: a[-1],
        _recipe_display=lambda r: r, _chamber_key=lambda r: r['chamber'],
        _display_rule=lambda: {'bands': {'warn': 2, 'crit': 3}}, CHAMBERS=['dsv1','dsv2'],
        chamber_overview=lambda **kw: {'chambers': []}, _chamber_level=lambda *a: 'normal',
        _WRITABLE=Path('/tmp'), _auxiliary_config=lambda: {},
        ISCORE=SimpleNamespace(status_versions=lambda *a: {}, current_components=lambda r,v: r.get('score_components',{})),
        _hist_ratio=lambda r: r.get('ratio_thr',0))
    import threading,sys
    ns.update(sys=sys,_indexed_history=lambda:{}, _overview_input_signature=lambda snapshot,params:params, _HIST_LOCK=threading.RLock(), _OVERVIEW_INPUT_LOCKS=(threading.RLock(),))
    exec(compile(ast.Module(body=functions,type_ignores=[]),'<overview-models>','exec'),ns)
    return ns


def component(value=None, **kw):
    return dict(available=True, scaling_applied=True, normalized_ratio=value, **kw)


def row(wid='w1', chamber='dsv1', **components):
    return dict(wafer_id=wid,chamber=chamber,recipe='A',ts=dt.datetime.now().isoformat(timespec='seconds'),
                verdict='OK',band='ok',score_components=components)


def overview(ns,mode):
    return ns['api_overview'](rng='all',scale='day',score_model=mode)


def test_four_models_and_boundary_match_scatter():
    rows=[row(tcn=component(.5),cylinder=component(1),step_time=component(.9)),
          row('w2',tcn=component(1),cylinder=component(.1),step_time=component(1.01))]
    ns=fixture_api(rows)
    for mode,bad in [('integrated',1),('tcn',1),('cylinder',0),('step_time',1)]:
        d=overview(ns,mode)
        assert d['summary']['bad']==d['hour']['bad']==bad
        assert d['lanes'][0]['cells'][0]['bad']==bad
        assert d['hour_chambers'][0]['ng']==bad
        assert d['score_model']==mode
        assert d['summary']['total']==2


def test_missing_normalization_never_counts_as_good_or_raw_tcn_fallback():
    rows=[row(tcn=dict(available=True,ratio=99),cylinder=component(.4)),row('missing')]
    ns=fixture_api(rows)
    d=overview(ns,'tcn')
    assert d['summary']['total']==d['hour']['total']==0
    assert d['summary']['na']==d['hour']['na']==2
    d=overview(ns,'integrated')
    assert d['summary']['total']==1 and d['summary']['bad']==0 and d['summary']['na']==1


def test_infinite_and_stale_uncalibrated_components():
    rows=[row(cylinder=component(normalized_ratio_infinite=True)),
          row('w2',cylinder=dict(available=True,normalized_ratio=99,scaling_applied=False))]
    d=overview(fixture_api(rows),'cylinder')
    assert d['hour']['bad']==1 and d['hour']['crit']==1 and d['hour']['na']==1
    assert np.isfinite(d['hour_chambers'][0]['max_ratio'])


def test_model_selection_keeps_filters_latest_identity_and_source_rows():
    first=row('w',tcn=component(2));first['ts']=(dt.datetime.now()-dt.timedelta(minutes=1)).isoformat()
    rows=[first,row('w',tcn=component(.2)),row('other','dsv2',tcn=component(2))]
    before=copy.deepcopy(rows);ns=fixture_api(rows)
    d=ns['api_overview'](rng='all',scale='day',chambers='dsv1',score_model='tcn')
    assert d['summary']['total']==1 and d['summary']['bad']==0
    assert rows==before
    assert ns['api_overview'](rng='all',chambers='__NONE__',score_model='integrated')['summary']['total']==0


def test_original_endpoint_contract_unchanged_and_invalid_mode_rejected():
    ns=fixture_api([row(tcn=component(2))])
    assert overview(ns,'original')['summary']['bad']==0
    with pytest.raises(ns['HTTPException']) as error:
        overview(ns,'unknown')
    assert error.value.status_code==400


def test_nan_boolean_unavailable_do_not_enter_denominator():
    rows=[row(str(i),tcn=c) for i,c in enumerate([component(float('nan')),component(True),dict(component(4),available=False)])]
    d=overview(fixture_api(rows),'tcn')
    assert d['summary']['total']==0 and d['summary']['na']==3


def test_exported_html_recounts_each_model_with_real_fetch_adapter(tmp_path):
    import re
    import shutil
    import subprocess
    from src.app.export_html import build_export_html
    if not shutil.which('gjs'):
        pytest.skip('requires gjs')
    source=Path('src/app/static/index.html').read_text()
    js=source[source.index('var INTEGRATED_SCORE_MODE='):source.index('var SC_SENSOR_VIEW_STATE=')]
    js+=source[source.index('function scatterModelPoint('):source.index('function scatterModelMissing(')]
    rows=[row(tcn=component(.5),cylinder=component(1),step_time=component(.9)),
          row('w2',tcn=component(1),cylinder=component(.1),step_time=component(1.01)),row('missing')]
    now=dt.datetime.now().isoformat(timespec='seconds')
    html=build_export_html('<script></script>',rows,{},dict(now=now,recipes=['A']))
    adapter='\n'.join(re.findall(r'<script[^>]*>([\s\S]*?)</script>',html))
    harness=r'''
const loop=new imports.gi.GLib.MainLoop(null,false);
var window=globalThis,document={addEventListener:function(){}},flr2=x=>Math.floor(x*100)/100;
'''+js+adapter+r'''
(async function(){
 for(var pair of [['integrated',1],['tcn',1],['cylinder',0],['step_time',1]]){
  var d=await (await window.fetch('/api/overview?range=all&scale=day&score_model='+pair[0])).json();
  if(d.summary.bad!==pair[1]||d.summary.total!==2||d.summary.na!==1||d.hour.bad!==pair[1]||d.hour_chambers[0].ng!==pair[1]||d.hour_chambers[0].score_model!==pair[0])throw Error('export model count mismatch '+pair[0]+' '+JSON.stringify(d));
 }
})().then(()=>loop.quit(),e=>{printerr(e.stack);imports.system.exit(1);});loop.run();
'''
    path=tmp_path/'cards.js';path.write_text(harness)
    result=subprocess.run(['gjs',str(path)],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr


def test_initial_option_metadata_never_calibrates_or_aggregates():
    tree=ast.parse(Path('src/app/server.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='api_overview_options');fn.decorator_list=[]
    rows=[dict(model='m',recipe='A',chamber='dsv1',ts='2026-11-01T00:00:00'),dict(model='other',recipe='B',chamber='dsv3',ts='2026-11-01T00:00:00'),dict(model='m',recipe='A',chamber='dsv2',ts='2026-11-01T00:00:00')]
    ns=dict(EquipmentEngineRouter=EquipmentEngineRouter,ENGINE=object(),_view_model_id=lambda:'m',_read_history=lambda:rows,_model_id=lambda:'m',_archive_model_matches=lambda saved,current:saved==current,
            _recipe_display=lambda r:r,CHAMBERS=['dsv1','dsv2'],Query=lambda value,**kw:value,
            dt=dt,_parse_ts=lambda value:dt.datetime.fromisoformat(value),
            _range_window=lambda *args:(dt.datetime(1970,1,1),dt.datetime(2100,1,1)),_chamber_key=lambda row:row['chamber'],
            _overview_options_cache_key=lambda *args:None)
    ns['_raw_history_for_current_model']=lambda: rows if not any(row.get('model') for row in rows) else [row for row in rows if row.get('model')=='m']
    # Deliberately no model/normalization/statistics dependencies in this namespace.
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<option-metadata>','exec'),ns)
    result=ns['api_overview_options']()
    assert result==dict(model_id='m',chambers=['dsv1','dsv2'],recipes=['A'],count=2)
    rows[:]=[dict(recipe='C',chamber='dsv1',ts='2026-11-01T00:00:00')]
    assert ns['api_overview_options']()['recipes']==['C']


@pytest.mark.parametrize('mode', ['original', 'integrated', 'tcn', 'cylinder', 'step_time'])
def test_chamber_snapshot_totals_match_independent_filtered_query(mode):
    rows = [row('normal', 'dsv1', tcn=component(.4), cylinder=component(.2), step_time=component(.8)),
            row('bad', 'dsv2', tcn=component(2), cylinder=component(3), step_time=component(1.5)),
            row('missing', 'dsv2')]
    ns = fixture_api(rows)
    snapshot = ns['api_overview'](rng='all', scale='day', score_model=mode)
    for chamber in ('dsv1', 'dsv2'):
        filtered = ns['api_overview'](rng='all', scale='day', chambers=chamber, score_model=mode)
        for key in ('total', 'good', 'bad', 'na', 'caution', 'warn', 'crit', 'thr_from_history', 'unassigned'):
            assert snapshot['chamber_summaries'][chamber][key] == filtered['summary'][key]
        for key in ('total', 'good', 'bad', 'na', 'caution', 'warn', 'crit', 'unassigned'):
            assert snapshot['hour_summaries'][chamber][key] == filtered['hour'][key]
