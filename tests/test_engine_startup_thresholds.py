"""Regressions for Win7 threshold metadata and simultaneous startup model loading."""
import ast
import json
import math
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from src.config import IOConfig
from src.wafer_score_override import artifact_override
from src.app import launcher, desktop


def namespace():
    tree = ast.parse(Path('src/app/server.py').read_text())
    ns = dict(json=json, math=math, IOConfig=IOConfig, replace=replace, artifact_override=artifact_override)
    names = {'_is_num', '_recipe_thr_map', '_find_threshold', '_find_recipe_thresholds', '_detect_score_norm'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_THR_META_KEYS' for t in n.targets)]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Engine')
    nodes.append(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_build_cfg'))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<threshold-contract>', 'exec'), ns)
    return ns


META = dict(score_topk=0, raw_error_limit_floor_ratio=1e-6, tx_before=0, tx_after=0,
            threshold_sigma_probability=.9995347418419289,
            threshold_sigma_probability_percent=99.95347418419288)


@pytest.mark.parametrize('threshold', [4.52582423307841, 4.185097989892419])
@pytest.mark.parametrize('schema', ['val_threshold', 'best_threshold', 'explicit_recipe_map'])
def test_logged_metadata_does_not_create_fake_recipe_thresholds(tmp_path, threshold, schema):
    detail = dict(global_threshold=threshold, **META)
    if schema == 'val_threshold':
        best = dict(val=dict(threshold=detail))
    elif schema == 'best_threshold':
        best = dict(threshold=detail)
    else:
        best = dict(val=dict(threshold_raw=threshold, threshold_by_recipe=META))
    (tmp_path/'search_best.json').write_text(json.dumps(dict(best=best)))
    ns = namespace(); engine = SimpleNamespace(art=tmp_path, artifact=None)
    ns['_build_cfg'](engine)
    assert engine.thresholds == {}
    assert engine.threshold_mode == 'global'
    assert engine.threshold == threshold and engine.threshold_warning is None


def test_metadata_without_a_real_threshold_still_reports_missing_threshold(tmp_path):
    (tmp_path/'search_best.json').write_text(json.dumps(dict(best=dict(val=dict(threshold=META)))))
    ns = namespace(); engine = SimpleNamespace(art=tmp_path, artifact=None)
    ns['_build_cfg'](engine)
    assert engine.thresholds == {} and engine.threshold is None and engine.threshold_warning


def test_real_recipe_thresholds_survive_metadata_filtering():
    ns = namespace()
    mixed = dict(META, **{'29a': 1.5, '521': 2.0, 'EQ_CUSTOM_RECIPE': 3.0,
                         'threshold_sigma_future': 3.5, 'score_future': 9., '29bool': True,
                         'invalid_inf': float('inf'), 'invalid_nan': float('nan')})
    expected = {'29a': 1.5, '521': 2., 'EQ_CUSTOM_RECIPE': 3.}
    assert ns['_recipe_thr_map'](mixed) == expected
    assert ns['_find_recipe_thresholds']({'nested': {'threshold_by_recipe': mixed}}) == expected


def test_metadata_only_legacy_map_does_not_hide_real_nested_recipes():
    ns = namespace()
    assert ns['_find_recipe_thresholds']({'threshold_by_recipe': META,
        'best': {'val': {'threshold_by_recipe': {'29a': 4.2}}}}) == {'29a': 4.2}


def test_autopilot_waits_for_manual_model_application():
    tree=ast.parse(Path('src/app/server.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AutoPilot')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_loop')
    scans=[]
    def forbidden():raise AssertionError('automatic load')
    engine=SimpleNamespace(ready=False,load=forbidden,reload=forbidden)
    from src.app.equipment_models import EquipmentEngineRouter
    ns=dict(EquipmentEngineRouter=EquipmentEngineRouter,INSPECTION_CONTROL=SimpleNamespace(running=lambda:False),ENGINE=engine,WATCH_INTERVAL=0,InspectAborted=BaseException,
            _set_progress=lambda *a,**k:None,traceback=SimpleNamespace(print_exc=forbidden))
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<manual-model>','exec'),ns)
    for ready in (False,True):
        engine.ready=ready;waits=iter([False,True])
        auto=SimpleNamespace(_stop=SimpleNamespace(wait=lambda interval:next(waits)),enabled=True,
                             _retention=lambda:None,_check_rollover=lambda:None,
                             _dispatch_equipment_scans=lambda:scans.append('scan'))
        ns['_loop'](auto)
    assert scans==['scan']


def test_launcher_waits_only_for_lightweight_server_endpoint():
    with patch.object(launcher, '_wait_ready', return_value=False) as wait:
        launcher._open_browser_when_ready('http://127.0.0.1:8000')
    wait.assert_called_once_with('http://127.0.0.1:8000/api/ping-app')
    source = Path(desktop.__file__).read_text()
    assert '_wait_ready(base + "/api/ping-app")' in source
    assert '_wait_ready(base + "/api/status")' not in source
