"""Score-contract compatibility, ordering, archives and exactly-once weighting."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.score_sensor_weights import (KIND, load_profile, profile_from_contract, unit_profile,
                                     apply_weights, aggregate_level, validate_source_profile)
from src.app.app_sensor_scores import load_reference, score_matrix, sensor_scores, AppScoreUnavailable
from src.app.chamber_models import ChamberArtifact, artifact_digest, canonical_artifacts

SENSORS = ['h_010_PV', 'p_005_PV', 'h_0221_PV', 'h_0191_PV']


def contract(sensors=SENSORS, values=None):
    values = values or [1., .8, .8, .8]
    return dict(version=1, kind=KIND, sensors=list(sensors), default_weight=1.,
                weights={s: v for s, v in zip(sensors, values) if v != 1},
                resolved_sensor_weights=dict(zip(sensors, values)))


def reference(root, doc=None):
    doc = doc or contract()
    (root/'score_sensor_weights.json').write_text(json.dumps(doc))
    folder = root/'18_앱점수'; folder.mkdir(exist_ok=True)
    train = np.arange(1, 17, dtype=float).reshape(2, 2, 4) * [1, .8, .8, .8]
    np.savez(folder/'step_sensor_scores.npz', train_ok_scores=train, process_steps=[1, 2], sensors=SENSORS)
    meta = dict(process_steps=[1, 2], sensors=SENSORS, score_topk=0, score_resid_agg='sum',
                score_time_avg=False, score_final_avg=False, matrix_sensor_weighting='applied',
                score_sensor_weight_profile_version=1, score_sensor_weights=doc['resolved_sensor_weights'])
    (folder/'metadata.json').write_text(json.dumps(meta))
    return train, meta


def test_missing_profile_is_exact_legacy_unit_behavior(tmp_path):
    profile = load_profile(tmp_path, SENSORS)
    raw = np.arange(8, dtype=np.float32).reshape(2, 4)
    assert profile == unit_profile(SENSORS)
    assert apply_weights(raw, profile, SENSORS) is raw
    assert aggregate_level(raw, SimpleNamespace()) == float(raw.sum())


@pytest.mark.parametrize('field,value', [
    ('version', 2), ('version', True), ('kind', 'other'), ('default_weight', -1),
    ('default_weight', True), ('default_weight', float('nan')),
    ('sensors', SENSORS[::-1]), ('sensors', [SENSORS[0]]*4),
    ('weights', {'unknown': .8}), ('weights', {SENSORS[0]: '0.8'}),
    ('resolved_sensor_weights', [1, .8]), ('resolved_sensor_weights', [1, -.8, .8, .8]),
    ('resolved_sensor_weights', [1, float('inf'), .8, .8]),
    ('resolved_sensor_weights', [1, 1, 1, 1]),
])
def test_invalid_profile_fails_closed(field, value):
    doc = contract(); doc[field] = value
    with pytest.raises(ValueError): profile_from_contract(doc, SENSORS)


def test_ordered_alias_and_canonical_digest():
    a = contract(); b = copy.deepcopy(a)
    b['sensor_cols'] = b.pop('sensors'); b['resolved_sensor_weights'] = [1, .8, .8, .8]
    assert profile_from_contract(a, SENSORS) == profile_from_contract(b, SENSORS)
    b['sensor_cols'] = SENSORS[::-1]
    with pytest.raises(ValueError): profile_from_contract(b, SENSORS)
    with pytest.raises(ValueError): profile_from_contract(contract(), SENSORS[::-1])


@pytest.mark.parametrize('backend', ['onnx', 'torch'])
def test_backend_weights_once_before_topk_and_retains_raw_overlay(backend):
    if backend == 'onnx':
        from src.onnx_backend_forecast import OnnxForecastModel as Model
    else:
        pytest.importorskip('torch')
        from src.model_tcn_forecast import TCNForecastModel as Model
    model = Model.__new__(Model)
    model.sensor_cols = SENSORS
    model.score_weight_profile = profile_from_contract(contract(), SENSORS)
    model.cfg = SimpleNamespace(score_agg_enabled=True, resid_agg='sum', wafer_agg='sum', wafer_topk=1,
                                score_time_avg=False, score_final_avg=False)
    model.score_norm = 'none'
    raw = np.array([[10., 11., 2., 3.], [10., 11., 2., 3.]])
    model.residual = lambda rec: raw.copy()
    model._limit_for_record = lambda rec: np.ones_like(raw)
    model._score_keep_mask = lambda rec: np.array([True, True])
    rec = dict(sensors=np.zeros_like(raw), step=np.array([1, 2]))
    expected = raw * [1, .8, .8, .8]
    np.testing.assert_allclose(model.error_level(rec), expected)
    np.testing.assert_allclose(model.error_level(rec), expected)  # cache/read is not reweighted
    np.testing.assert_array_equal(model.z_residual(rec), raw)
    assert model._score_record(rec) == 20.  # unweighted top-k would wrongly choose P, producing 17.6
    model.score_weight_profile = profile_from_contract(contract(values=[1., .5, .8, .8]), SENSORS)
    np.testing.assert_allclose(model.error_level(rec), raw * [1, .5, .8, .8])


def test_reference_matrix_already_weighted_and_current_raw_applied_once(tmp_path):
    train, meta = reference(tmp_path)
    ref = load_reference(tmp_path)
    np.testing.assert_array_equal(ref[0], train)
    raw = np.array([[10., 11., 2., 3.], [10., 11., 2., 3.]])
    matrix = score_matrix(raw, [1, 2], SENSORS, ref[1], SENSORS, ref[3])
    np.testing.assert_allclose(matrix, raw * [1, .8, .8, .8])
    source = dict(score_sensor_weight_profile=ref[3]['_sensor_weight_profile'], level_sensor_weighting='applied')
    np.testing.assert_array_equal(score_matrix(matrix, [1, 2], SENSORS, ref[1], SENSORS, ref[3], source), matrix)
    topmeta = dict(ref[3], score_topk=1)
    top = score_matrix(raw, [1, 2], SENSORS, ref[1], SENSORS, topmeta)
    np.testing.assert_array_equal(top[:, 0], [10, 10]); assert (top[:, 1:] == 0).all()
    scores = sensor_scores(tmp_path, matrix, [1, 2], SENSORS, reference=ref, source_meta=source)
    assert [s['sensor_weight'] for s in scores['sensors']] == [1, .8, .8, .8]
    assert scores['total_score'] == pytest.approx(matrix.sum())
    with pytest.raises(AppScoreUnavailable, match='재추론'):
        sensor_scores(tmp_path, raw, [1, 2], SENSORS, reference=ref, source_meta={})
    wrong = dict(source, score_sensor_weight_profile=unit_profile(SENSORS))
    with pytest.raises(AppScoreUnavailable, match='불일치'):
        sensor_scores(tmp_path, matrix, [1, 2], SENSORS, reference=ref, source_meta=wrong)


@pytest.mark.parametrize('field,value', [('matrix_sensor_weighting', 'raw'),
    ('score_sensor_weight_profile_version', 2), ('score_sensor_weights', [1, 1, 1, 1])])
def test_weighted_training_metadata_must_match_profile(tmp_path, field, value):
    _, meta = reference(tmp_path); meta[field] = value
    (tmp_path/'18_앱점수'/'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(AppScoreUnavailable): load_reference(tmp_path)


def test_chamber_identity_and_canonical_copy_include_profile(tmp_path):
    for name in ('a.onnx', 'a.npz', 'search_best.json'): (tmp_path/name).write_bytes(b'fixture')
    spec = ChamberArtifact('dsv1', tmp_path/'a.onnx', tmp_path/'a.npz', tmp_path/'search_best.json')
    before = artifact_digest({'dsv1': spec})
    (tmp_path/'score_sensor_weights.json').write_text(json.dumps(contract()))
    after = artifact_digest({'dsv1': spec}); assert before != after
    with canonical_artifacts(spec) as canonical:
        assert load_profile(canonical, SENSORS)['weights'] == [1, .8, .8, .8]
    (tmp_path/'score_sensor_weights.json').write_text(json.dumps(contract(values=[1, .7, .8, .8])))
    assert artifact_digest({'dsv1': spec}) != after


def test_saved_detail_with_matching_sigma_does_not_reload_reference(tmp_path):
    tree = ast.parse(Path('src/app/server.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_archive_app_sensor_scores')
    saved = dict(available=True, method='train_ok_step_sensor_sigma', sigma=3.5, sensors=[dict(sensor=SENSORS[1], sensor_weight=.8, ratio=1.2)], total_score=17.6)
    ns = dict(ENGINE=SimpleNamespace(art=tmp_path, artifact=None, threshold_mode='global'), _load_archive=lambda *a: dict(meta=dict(app_sensor_scores=saved)))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<saved-detail>', 'exec'), ns)
    assert ns['_archive_app_sensor_scores']('date', 'wid') is saved


def test_saved_normalized_tcn_does_not_borrow_current_scaling():
    from src.app.score_scaling import decorate
    profile = profile_from_contract(contract(), SENSORS)
    saved = dict(available=True, ratio=1.2, raw_ratio=1.2, normalized_ratio=1.4, scaling_applied=True,
                 score_sensor_weight_profile=profile)
    components = dict(tcn=saved, step_time=dict(available=False), cylinder=dict(available=False))
    out = decorate(components, dict(tcn_weight_profile=unit_profile(SENSORS)), {})
    assert out['tcn']['ratio'] == 1.2 and out['tcn']['normalized_ratio'] == 1.4 and out['tcn']['scaling_applied']
    assert out['tcn']['current_model_status'] == 'different'
    assert 'current_model_status' not in saved


def test_score_cache_signature_uses_profile_contents_even_with_identical_stat(tmp_path):
    import os
    tree = ast.parse(Path('src/app/server.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_model_sig')
    ns = dict(Path=Path, hashlib=hashlib, json=json, _load_app_config=lambda: {}, _WRITABLE=tmp_path,
              ISCORE=SimpleNamespace(versions=lambda *args: {}))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<score-cache-identity>', 'exec'), ns)
    path = tmp_path/'score_sensor_weights.json'; path.write_text('{"weight":0.8}')
    before = ns['_model_sig'](tmp_path); st = path.stat()
    path.write_text('{"weight":0.7}'); os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert before and before != ns['_model_sig'](tmp_path)


def test_offline_export_keeps_weighted_matrix_and_tooltip_weights(tmp_path):
    import shutil, subprocess
    if not shutil.which('gjs'): pytest.skip('requires gjs')
    from src.app.app_sensor_scores import OfflineScoreExport
    from src.app.export_html import _MOCK_TMPL
    reference(tmp_path)
    raw = np.array([[10., 11., 2., 3.], [10., 11., 2., 3.]])
    export = OfflineScoreExport(); export.add('2026-11-20/w', tmp_path, raw, [1, 2], SENSORS)
    payload = export.payload()
    assert payload['wafers']['2026-11-20/w']['matrix'] == pytest.approx((raw * [1, .8, .8, .8]).reshape(-1))
    mock = _MOCK_TMPL.replace('__WAFERS__', '[]').replace('__DETAIL__', '{}').replace('__CFG__', json.dumps(dict(model_id='m', offline_scores=payload))).replace('<script>', '').replace('</script>', '')
    check = r"""
const loop=new imports.gi.GLib.MainLoop(null,false);
window.fetch('/api/archive/2026-11-20/w/sensors-app-score?selection='+encodeURIComponent(JSON.stringify({steps:[1,2],sensors:SENSORS}))).then(r=>r.json()).then(result=>{
 if(!result.available||JSON.stringify(result.sensors.map(s=>s.sensor_weight))!=='[1,0.8,0.8,0.8]')throw Error('offline weight metadata');
 if(Math.abs(result.total_score-45.6)>1e-10)throw Error('offline weighted score');
 loop.quit();
}).catch(e=>{printerr(e.stack);imports.system.exit(1);});loop.run();
""".replace('SENSORS', json.dumps(SENSORS))
    script = tmp_path/'offline.js'; script.write_text('var window={},document={addEventListener:function(){}};'+mock+check)
    result = subprocess.run(['gjs', str(script)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
