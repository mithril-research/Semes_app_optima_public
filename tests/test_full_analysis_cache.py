"""Freshness tokens must detect same-count replacement and completed NPZ publication."""
import ast
import datetime as dt
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
from test_reinspection_history_refresh import history_namespace, record


def load(names, namespace):
    tree = ast.parse(Path('src/app/server.py').read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<cache-api>', 'exec'), namespace)
    return namespace


def revision_namespace():
    ns = history_namespace()
    ns.update(hashlib=hashlib, json=json, os=os, IDENTITY={'build_id': 'fixture'},
              api_sensors=lambda: {'recon_sensors': ['S'], 'input_sensors': ['S'], 'io': []},
              _recipe_mult_sig=lambda: 'recipes', _score_mode=lambda: 'raw')
    return load({'api_full_analysis_revision', '_hist_index_reset'}, ns)


def test_revision_reuses_snapshot_without_loading_scatter_or_archive():
    ns = revision_namespace()
    def forbidden(*a, **k):
        raise AssertionError('freshness check must not load full scatter or measurements')
    ns.update(api_scatter=forbidden, _read_history=forbidden, _load_archive=forbidden)
    before = ns['api_full_analysis_revision']()
    assert ns['api_full_analysis_revision']() == before
    assert before['sensors']['recon_sensors'] == ['S']


def test_revision_changes_after_same_count_reinspection_and_reset():
    ns = revision_namespace()
    ns['_append_history']([record('current', .5)])
    first = ns['api_full_analysis_revision']()['revision']
    ns['_append_history']([record('current', 2.)])
    assert len(ns['_HIST_IDX']['rows']) == 1
    assert ns['api_full_analysis_revision']()['revision'] != first
    changed = ns['api_full_analysis_revision']()['revision']
    ns['_hist_index_reset']()
    assert not ns['_HIST_IDX']['rows']
    assert ns['api_full_analysis_revision']()['revision'] != changed


def test_revision_changes_when_model_catalog_config_or_server_changes():
    ns = revision_namespace()
    last = ns['api_full_analysis_revision']()['revision']
    for changes in [dict(_model_id=lambda: 'new-model'),
                    dict(api_sensors=lambda: {'recon_sensors': ['new']}),
                    dict(_recipe_mult_sig=lambda: 'new-recipes'),
                    dict(_score_mode=lambda: 'new-mode')]:
        ns.update(changes)
        current = ns['api_full_analysis_revision']()['revision']
        assert current != last
        last = current
    ns['_HIST_IDX']['epoch'] = 'new-server-instance'
    assert ns['api_full_analysis_revision']()['revision'] != last


def test_npz_publish_increments_revision_after_file_replacement(tmp_path):
    ns = revision_namespace()
    ns.update(Path=Path, Dict=dict, np=np)
    load({'_atomic_savez'}, ns)
    path = tmp_path/'wafer.npz'
    before = ns['api_full_analysis_revision']()['revision']
    ns['_atomic_savez'](path, {'actual': np.array([1, 2])})
    published = ns['api_full_analysis_revision']()['revision']
    assert published != before
    ns['_atomic_savez'](path, {'actual': np.array([8, 9])})
    assert ns['api_full_analysis_revision']()['revision'] != published
    with np.load(path) as data:
        assert data['actual'].tolist() == [8, 9]


def test_retention_pruning_invalidates_once_only_when_rows_drop():
    ns = revision_namespace()
    ns.update(dt=dt, _archive_retention_days=lambda: 10)
    load({'_prune_history'}, ns)
    ns['_HIST_IDX']['rows'] = {('2000-01-01', 'old', 'm'): {'model': 'm'}}
    before = ns['api_full_analysis_revision']()['revision']
    assert ns['_prune_history']() == 1
    after = ns['api_full_analysis_revision']()['revision']
    assert after != before
    assert ns['_prune_history']() == 0
    assert ns['api_full_analysis_revision']()['revision'] == after


def test_revision_changes_when_phase_mismatch_tolerance_changes(monkeypatch):
    import src.app.sensor_differences as phases
    ns = revision_namespace()
    before = ns['api_full_analysis_revision']()['revision']
    monkeypatch.setattr(phases, 'VALVE_PHASE_MARGIN', 3)
    assert ns['api_full_analysis_revision']()['revision'] != before


def test_physical_sensor_catalog_survives_restart_and_is_scoped_to_model():
    from test_model_history_retention import ModelHistoryRetentionTests
    case = ModelHistoryRetentionTests()
    case.setUp()
    try:
        ns = case.ns
        load({'api_sensors', '_hist_index_reset'}, ns)
        names = ['P_test', 'Physical_Only', 'd_001_PV']
        # Archive publication updates the compact schema index immediately.
        case.save(1)
        day = case.base/'archive'/'2026-10-19'
        path = day/'schema.npz'
        metadata = dict(model='m@A', wafer_id='schema', date='2026-10-19',
                        trend_sensor_cols=names, sensor_cols=['P_test'])
        ns['_atomic_savez'](path, {'meta_json': np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)})
        assert ns['api_sensors']()['all_sensors'] == sorted(names)
        # Changing models cannot leak the other model's physical sensor catalog.
        case.mid = 'm@B'
        assert ns['api_sensors']()['all_sensors'] == []
        case.mid = 'm@A'
        # Restart rebuild reads only existing archive metadata, not signal arrays.
        ns['_HIST_IDX'].update(built=False, sensor_catalog={})
        ns['_hist_index_ensure']()
        assert ns['api_sensors']()['all_sensors'] == sorted(names)
        ns['_hist_index_reset']()
        assert ns['api_sensors']()['all_sensors'] == []
    finally:
        case.doCleanups()


def test_sensor_catalog_keeps_other_chambers_when_one_has_no_input_schema():
    from types import SimpleNamespace
    from src.app.equipment_models import EquipmentEngineRouter
    ns = dict(EquipmentEngineRouter=EquipmentEngineRouter,ENGINE=SimpleNamespace(model=None, root=SimpleNamespace(chamber_engines={
        'a': SimpleNamespace(model=SimpleNamespace(sensor_cols=['S1'], input_sensor_cols=['S1', 'S2'])),
        'b': SimpleNamespace(model=SimpleNamespace(sensor_cols=['S3']))})),
        _load_app_config=lambda: {}, _hist_index_ensure=lambda: None,
        _model_id=lambda: 'm', _HIST_LOCK=threading.Lock(), _HIST_IDX={})
    load({'api_sensors'}, ns)
    result = ns['api_sensors']()
    assert result['recon_sensors'] == ['S1', 'S3']
    assert result['input_sensors'] == ['S1', 'S2']
