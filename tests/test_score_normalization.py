"""Display scaling, loaded-TCN routing and immutable archived-result regression."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from src.app import integrated_scores as scoring
from src.app import score_scaling as scaling
from test_integrated_scores import make_step, make_cylinder, sample, scaling_info


def contract(input_score='threshold_ratio', lower=.4, **changes):
    value = scaling_info()['combined_score_scaling']
    value.update(input_score=input_score, lower_anchor=lower, denominator=1-lower)
    value.update(changes)
    return value


def score_file(root, groups=None):
    root.mkdir(parents=True, exist_ok=True)
    (root/'score_scaling.json').write_text(json.dumps({'groups': groups or {
        'all': {'combined_score_scaling': contract()}}}))


def config(root, mode='per_chamber'):
    tcn = root/'tcn'; tcn.mkdir(exist_ok=True)
    score_file(tcn)
    return {'_auxiliary_mode': mode, '_tcn_roots': {'DSV2': str(tcn)},
            '_tcn_threshold_modes': {'DSV2': 'global'}, '_tcn_model_identity': 'same-model',
            '_tcn_model_aliases': ['same-model']}


def packages(root, mode='per_chamber', leaf=None):
    if leaf is None:
        leaf = 'DSV2' if mode == 'per_chamber' else '통합모델'
    step = root/'보조모델/스텝시간'/leaf; cylinder = root/'보조모델/실린더'/leaf
    make_step(step); make_cylinder(cylinder)
    score_file(step)
    meta = json.loads((cylinder/'golden_meta.json').read_text())
    meta['models']['all']['combined_score_scaling'] = contract('max_threshold_ratio')
    (cylinder/'golden_meta.json').write_text(json.dumps(meta))
    return step, cylinder


@pytest.mark.parametrize('input_score', ['threshold_ratio', 'max_threshold_ratio'])
@pytest.mark.parametrize('raw, expected', [(.4, 0), (0, 0), (.1, 0), (1, 1), (1.6, 2), (2.8, 4)])
def test_shared_anchors(input_score, raw, expected):
    assert scaling.scale(raw, contract(input_score), input_score) == pytest.approx(expected)


@pytest.mark.parametrize('changes', [dict(denominator=0), dict(denominator=.7), dict(source='test'),
    dict(method='other'), dict(clip_above=True), dict(clip_below_zero=False), dict(lower_anchor=float('nan')),
    dict(input_score='raw'), dict(threshold_anchor=2), dict(output_threshold=2)])
def test_invalid_contract_never_enters_comparison(changes):
    with pytest.raises(ValueError):
        scaling.scale(1.2, contract(**changes), 'threshold_ratio')


def test_tcn_recipe_and_global_contract_selection(tmp_path):
    score_file(tmp_path, {'all': {'combined_score_scaling': contract(lower=.2)},
                          'A': {'combined_score_scaling': contract(lower=.5)}})
    c = {'tcn': {'available': True, 'score': .8, 'threshold': 1., 'ratio': .8},
         'step_time': scoring.unavailable('missing'), 'cylinder': scoring.unavailable('missing')}
    def normalized(mode, recipe):
        return scaling.decorate(c, {'normalization': {'tcn': scaling.context(tmp_path, 'tcn', mode)}},
                                 {'recipe': recipe}, fresh=True)['tcn']
    assert normalized('global', 'A')['normalized_ratio'] == pytest.approx(.75)
    assert normalized('per_recipe', 'A')['normalized_ratio'] == pytest.approx(.6)
    assert normalized('per_recipe', 'unknown')['normalized_ratio'] == pytest.approx(.75)
    bad = {'all': {'combined_score_scaling': contract()}, 'A': {'combined_score_scaling': contract(denominator=0)}}
    score_file(tmp_path, bad)
    assert not normalized('per_recipe', 'A')['scaling_applied']
    assert normalized('per_recipe', 'A')['ratio'] == .8


@pytest.mark.parametrize('mode,leaf', [('integrated', ''), ('integrated', '통합모델'), ('per_chamber', 'DSV2')])
def test_both_auxiliaries_follow_explicit_tcn_mode(tmp_path, monkeypatch, mode, leaf):
    step, cyl = packages(tmp_path, mode, leaf)
    cfg = config(tmp_path, mode)
    assert scoring.paths(tmp_path, cfg, 'DSV2') == (step, cyl)
    assert scoring.cylinder_candidates(tmp_path, cfg, 'DSV2') == [cyl]
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    c = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), {'chamber': 'DSV2', 'recipe': '29a',
                        'score_raw': .8, 'threshold_raw': 1., 'ratio_thr': .8}, tmp_path, cfg)
    assert c['step_time']['available'] and c['cylinder']['available']
    assert all(c[k]['scaling_applied'] for k in ('tcn', 'step_time', 'cylinder'))
    assert all(c[k]['selection_mode'] == mode for k in ('tcn', 'step_time', 'cylinder'))
    assert c['normalized_integrated']['ratio'] == max(c[k]['normalized_ratio'] for k in ('tcn', 'step_time', 'cylinder'))
    assert c['tcn']['ratio'] == .8  # unchanged source ratio


def test_direct_shared_packages_take_precedence_over_legacy(tmp_path):
    direct = packages(tmp_path, 'integrated', '')
    packages(tmp_path, 'integrated')
    cfg = config(tmp_path, 'integrated')
    assert scoring.paths(tmp_path, cfg, 'DSV2') == direct
    assert scoring.cylinder_candidates(tmp_path, cfg, 'DSV2') == [direct[1]]
    for chamber in ('DSV1', 'DSV3', 'DSV4', 'DSV5', 'DSV6'):
        assert scoring.paths(tmp_path, cfg, chamber) == direct


@pytest.mark.parametrize('setting', ['config', 'environment'])
def test_custom_shared_roots_use_direct_metadata(tmp_path, monkeypatch, setting):
    step = tmp_path/'custom_step'; cyl = tmp_path/'custom_cylinder'
    make_step(step); make_cylinder(cyl)
    cfg = config(tmp_path, 'integrated')
    if setting == 'config':
        cfg.update(step_time_artifacts_root='custom_step', cylinder_artifacts_root='custom_cylinder')
    else:
        monkeypatch.setenv('IO_STEP_TIME_ARTIFACTS_ROOT', str(step))
        monkeypatch.setenv('IO_CYLINDER_ARTIFACTS_ROOT', str(cyl))
    assert scoring.paths(tmp_path, cfg, 'DSV2') == (step, cyl)


def test_direct_shared_roots_do_not_replace_chamber_packages(tmp_path):
    packages(tmp_path, 'integrated', '')
    chamber = packages(tmp_path, 'per_chamber')
    assert scoring.paths(tmp_path, config(tmp_path), 'DSV2') == chamber


@pytest.mark.parametrize('mode,opposite', [('integrated', 'per_chamber'), ('per_chamber', 'integrated')])
def test_no_opposite_mode_fallback(tmp_path, monkeypatch, mode, opposite):
    packages(tmp_path, opposite)
    cfg = config(tmp_path, mode)
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    c = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), {'chamber': 'DSV2', 'score_raw': .8,
                        'threshold_raw': 1, 'ratio_thr': .8}, tmp_path, cfg)
    assert not c['step_time']['available'] and not c['cylinder']['available']
    assert c['normalized_integrated']['available_models'] == ['tcn']
    expected = '모델 없음' if mode == 'integrated' else 'DSV2'
    assert expected in c['step_time']['reason'] and expected in c['cylinder']['reason']


def test_scaling_updates_display_without_inference_or_archive_writes(tmp_path, monkeypatch):
    step, cyl = packages(tmp_path)
    cfg = config(tmp_path)
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    source = Path('WUK370A_PMCUNIT8_29a.csv')
    record = {'chamber': 'DSV2', 'recipe': '29a', 'model': 'same-model', 'score_raw': .8,
              'threshold_raw': 1., 'ratio_thr': .8}
    record['score_components'] = scoring.inspect(source, record, tmp_path, cfg)
    before_record = copy.deepcopy(record)
    archive = tmp_path/'saved.npz'; np.savez(archive, meta_json=json.dumps(record))
    before_bytes = archive.read_bytes()
    ids = (scoring.artifact_digest(step), scoring.component_version(step, 'step_time'),
           scoring.cylinder_routing_version([cyl]), scoring.inference_digest(cyl), scoring.component_version(cyl, 'cylinder'), scoring.artifact_digest(cyl))
    before = scoring.current_components(record, scoring.versions(tmp_path, cfg)['DSV2'])
    score_file(step, {'all': {'combined_score_scaling': contract(lower=.2)}})
    score_file(tmp_path/'tcn', {'all': {'combined_score_scaling': contract(lower=.2)}})
    meta = json.loads((cyl/'golden_meta.json').read_text())
    meta['models']['all']['combined_score_scaling'] = contract('max_threshold_ratio', lower=.2)
    (cyl/'golden_meta.json').write_text(json.dumps(meta))
    monkeypatch.setattr(scoring, 'step_time_score', lambda *a: pytest.fail('no reinference'))
    monkeypatch.setattr(scoring, 'cylinder_score', lambda *a: pytest.fail('no reinference'))
    after = scoring.current_components(record, scoring.versions(tmp_path, cfg)['DSV2'])
    assert scoring.artifact_digest(step) == ids[0] and scoring.component_version(step, 'step_time') == ids[1]
    assert scoring.inference_digest(cyl) == ids[3]
    assert scoring.cylinder_routing_version([cyl]) == ids[2]
    assert scoring.component_version(cyl, 'cylinder') == ids[4]
    assert scoring.artifact_digest(cyl) == ids[5]
    for kind in ('tcn', 'step_time', 'cylinder'):
        assert after[kind]['scaling_applied']
        assert after[kind]['scaling_digest'] != before[kind]['scaling_digest']
        assert after[kind]['ratio'] == record['score_components'][kind]['ratio']
    assert before['tcn']['normalized_ratio'] != after['tcn']['normalized_ratio']
    assert record == before_record and archive.read_bytes() == before_bytes
    assert after['step_time']['step_details'] == record['score_components']['step_time']['step_details']
    assert after['cylinder']['step_sensor_details'] == record['score_components']['cylinder']['step_sensor_details']


def test_legacy_archive_needs_raw_fields_identity_and_mode(tmp_path):
    step, cyl = packages(tmp_path)
    cfg = config(tmp_path)
    record = {'model': 'same-model', 'recipe': 'A', 'score_raw': .8, 'threshold_raw': 1.,
              'score_components': {'step_time': {'available': True, 'score': .8, 'threshold': 1.,
                  'ratio': .8, 'group': 'all', 'artifact_digest': scoring.artifact_digest(step)},
                  'integrated': {'ratio': 99., 'source_model': 'step_time'}}}
    original = copy.deepcopy(record)
    current = scoring.versions(tmp_path, cfg)['DSV2']
    projected = scoring.current_components(record, current)
    assert projected['step_time']['scaling_applied'] and projected['tcn']['scaling_applied']
    assert projected['normalized_integrated']['ratio'] == pytest.approx(2/3)
    assert projected['integrated']['ratio'] == 99 and record == original
    del record['score_components']['step_time']['threshold']
    assert not scoring.current_components(record, current)['step_time']['scaling_applied']
    record['model'] = 'different-model'
    assert not scoring.current_components(record, current)['tcn']['scaling_applied']
    record = copy.deepcopy(original); record['score_components']['step_time']['selection_mode'] = 'integrated'
    assert not scoring.current_components(record, current)['step_time']['scaling_applied']


def test_missing_or_bad_scaling_keeps_raw_models_available(tmp_path, monkeypatch):
    step, cyl = packages(tmp_path); cfg = config(tmp_path)
    (step/'score_scaling.json').unlink()
    meta = json.loads((cyl/'golden_meta.json').read_text())
    meta['models']['all']['combined_score_scaling']['denominator'] = 0
    (cyl/'golden_meta.json').write_text(json.dumps(meta))
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    c = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), {'chamber': 'DSV2', 'score_raw': .8,
                        'threshold_raw': 1., 'ratio_thr': .8}, tmp_path, cfg)
    assert c['step_time']['available'] and c['cylinder']['available']
    assert not c['step_time']['scaling_applied'] and not c['cylinder']['scaling_applied']
    assert c['normalized_integrated']['available_models'] == ['tcn']
    assert '정규화' in c['cylinder']['normalization_reason']


def test_server_routing_uses_loaded_tcn_state():
    tree = ast.parse(Path('src/app/server.py').read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_auxiliary_config')
    engine = SimpleNamespace(art=Path('/tcn/shared'), threshold_mode='global', chamber_engines={})
    router = SimpleNamespace(root=engine)
    ns = dict(ENGINE=router, _load_app_config=lambda: {}, _model_id=lambda: 'identity', _legacy_model_id=lambda: 'old')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<routing>', 'exec'), ns)
    assert ns['_auxiliary_config']()['_auxiliary_mode'] == 'integrated'
    engine.chamber_engines = {'dsv2': SimpleNamespace(art=Path('/tcn/DSV2'), threshold_mode='per_recipe')}
    cfg = ns['_auxiliary_config']()
    assert cfg['_auxiliary_mode'] == 'per_chamber'
    assert cfg['_tcn_roots'] == {'DSV2': '/tcn/DSV2'}
    assert cfg['_tcn_threshold_modes']['DSV2'] == 'per_recipe'


def test_embedded_scaling_addition_preserves_cylinder_identity(tmp_path):
    make_cylinder(tmp_path/'cylinder')
    root = tmp_path/'cylinder'
    before = (scoring.artifact_digest(root), scoring.component_version(root, 'cylinder'),
              scoring.cylinder_routing_version([root]), scoring.inference_digest(root))
    metadata = root/'golden_meta.json'
    doc = json.loads(metadata.read_text())
    doc['models']['all']['combined_score_scaling'] = contract('max_threshold_ratio')
    metadata.write_text(json.dumps(doc))
    assert before == (scoring.artifact_digest(root), scoring.component_version(root, 'cylinder'),
                      scoring.cylinder_routing_version([root]), scoring.inference_digest(root))
    assert scoring.load_artifacts(root, 'cylinder')['meta']['models']['all']['combined_score_scaling']


def test_bad_aux_metadata_does_not_hide_other_scaling(tmp_path):
    packages(tmp_path); cfg = config(tmp_path)
    (tmp_path/'보조모델/실린더/DSV2/golden_meta.json').write_text('{invalid')
    current = scoring.status_versions(tmp_path, cfg)['DSV2']
    assert current['normalization']['tcn']['groups']['all']
    assert current['normalization']['cylinder']['reason']


def test_tcn_scaling_does_not_change_identity_or_inference_signature(tmp_path):
    import hashlib
    root = SimpleNamespace(bundle_id=None, art=tmp_path, model=SimpleNamespace())
    (tmp_path/'model.pt').write_bytes(b'fixed weights')
    (tmp_path/'search_best.json').write_text('{}')
    ns = dict(ENGINE=SimpleNamespace(root=root), Path=Path, hashlib=hashlib, json=json,
              _legacy_model_id=lambda: 'fixed-legacy', _find_pt=lambda art: art/'model.pt',
              override_identity=lambda value: None, auxiliary_sensor_columns=lambda cfg: [],
              _load_app_config=lambda: {}, _WRITABLE=tmp_path, ISCORE=scoring)
    tree = ast.parse(Path('src/app/server.py').read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_model_id', '_model_sig')]
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<identity>', 'exec'), ns)
    before = (ns['_model_id'](), ns['_model_sig']())
    score_file(tmp_path)
    del root._history_identity
    assert before == (ns['_model_id'](), ns['_model_sig']())
    score_file(tmp_path, {'all': {'combined_score_scaling': contract(lower=.1)}})
    del root._history_identity
    assert before == (ns['_model_id'](), ns['_model_sig']())


def test_cylinder_uses_declared_feature_order(tmp_path):
    root = tmp_path/'cylinder'; make_cylinder(root)
    doc = json.loads((root/'golden_meta.json').read_text())
    names = doc['feature_names'][::-1]
    doc['feature_names'] = names
    (root/'golden_meta.json').write_text(json.dumps(doc))
    s = sample()
    c = scoring.cylinder_score(root, s)
    assert c['feature_names'] == names
    assert [r['sensor'] for r in c['step_sensor_details'][:3]] == names
    expected = scoring.gd.align_sample(s, {1: 4, 2: 4}, False, 'cylinder')[:, ::-1]
    for j, row in enumerate(c['step_sensor_details'][:3]):
        assert row['raw'] == pytest.approx(expected[:4, j])
        assert row['label'] == names[j]+' / ProcessStep 1'


def test_previous_cylinder_content_digest_remains_compatible(tmp_path, monkeypatch):
    step, cyl = packages(tmp_path); cfg = config(tmp_path)
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    result = {'chamber': 'DSV2', 'recipe': '29a', 'model': 'same-model', 'score_raw': .8,
              'threshold_raw': 1., 'ratio_thr': .8}
    result['score_components'] = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), result, tmp_path, cfg)
    c = result['score_components']['cylinder']
    c.pop('inference_digest'); c.pop('selection_mode')
    c['artifact_digest'] = scoring.artifact_digests(cyl)['posix']+':'+scoring.CYLINDER_RATIO_CONTRACT
    c['routing_version'] = 'previous-portable-routing'
    current = scoring.current_components(result, scoring.versions(tmp_path, cfg)['DSV2'])
    assert current['cylinder']['current_model_status'] == 'current'
    assert current['cylinder']['scaling_applied']


def median_contract(center=.3, **changes):
    value = dict(version=2, method='piecewise_median_threshold', source='train_normal',
                 input_score='max_threshold_ratio', lower_anchor=0., output_lower=0.,
                 center_statistic='median', center_anchor=center, center_output=.5,
                 threshold_anchor=1., output_threshold=1., lower_denominator=center,
                 upper_denominator=1-center, clip_below_zero=True, clip_above=False)
    value.update(changes)
    return value


@pytest.mark.parametrize('center', [.01, .3, .5, .9, .999])
@pytest.mark.parametrize('position', ['negative', 'zero', 'lower', 'center', 'upper', 'threshold', 'above', 'inf'])
def test_piecewise_median_anchors_and_verdict(center, position):
    raw, expected = {'negative': (-2, 0), 'zero': (0, 0), 'lower': (center/2, .25),
                     'center': (center, .5), 'upper': ((1+center)/2, .75),
                     'threshold': (1., 1.), 'above': (2-center, 1.5),
                     'inf': (float('inf'), float('inf'))}[position]
    c = median_contract(center)
    actual = scaling.scale(raw, c, 'max_threshold_ratio')
    assert actual == pytest.approx(expected)
    assert (actual >= 1) == (raw >= 1)
    assert scoring.scale_cylinder_ratio(raw, {'combined_score_scaling': c}) == (actual, True)


@pytest.mark.parametrize('changes', [dict(version=1), dict(version=True), dict(center_statistic='mean'),
    dict(center_anchor=0), dict(center_anchor=1), dict(center_anchor=-.1), dict(center_anchor=float('inf')),
    dict(center_output=.6), dict(lower_anchor=.1), dict(output_lower=.1), dict(threshold_anchor=2),
    dict(output_threshold=2), dict(lower_denominator=.5), dict(upper_denominator=.5),
    dict(lower_denominator=0), dict(upper_denominator=0), dict(upper_denominator=float('nan')),
    dict(center_output=True), dict(source='test'), dict(clip_above=True), dict(clip_below_zero=False),
    dict(input_score='threshold_ratio'), dict(method='other')])
def test_piecewise_invalid_contract(changes):
    with pytest.raises(ValueError):
        scaling.scale(float('inf'), median_contract(**changes), 'max_threshold_ratio')


@pytest.mark.parametrize('field', ['version', 'lower_anchor', 'output_lower', 'center_anchor',
    'center_output', 'threshold_anchor', 'output_threshold', 'lower_denominator', 'upper_denominator'])
@pytest.mark.parametrize('invalid', [None, '0.5', True, float('nan'), float('inf')])
def test_piecewise_numeric_fields_must_be_finite_numbers(field, invalid):
    with pytest.raises(ValueError):
        scoring.scale_cylinder_ratio(.7, {'combined_score_scaling': median_contract(**{field: invalid})})


def rewrite_npz(path, additions=None, changes=None):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays.update(additions or {})
    for name, change in (changes or {}).items():
        arrays[name] = change(arrays[name])
    # Different ZIP order and compression cannot affect inference identity.
    np.savez_compressed(path, **dict(reversed(list(arrays.items()))))


def identities(root):
    return scoring.artifact_digest(root), scoring.inference_digest(root), scoring.component_version(root, 'cylinder')


def test_audit_metadata_and_npz_repacking_preserve_inference_identity(tmp_path):
    root = tmp_path/'cylinder'; make_cylinder(root)
    before = identities(root)
    path = root/'golden_meta.json'; doc = json.loads(path.read_text())
    doc['threshold_method'] = 'mad_conformal'; doc['threshold_sigma'] = 3.5
    info = doc['models']['all']
    info.update(combined_score_scaling=median_contract(), threshold_candidates=[1, 2], threshold_method='conformal',
                threshold_sigma=4., shape_threshold_candidates={'mad': 1, 'conformal': 2},
                spike_threshold_candidates=[1, 2], offset_threshold_candidates=[3, 4])
    path.write_text(json.dumps(doc, indent=4))
    stats = root/info['stats_path']
    rewrite_npz(stats, {'combined_score_scaling_version': np.array(2),
        'combined_score_scaling_center_anchor': np.array(.3),
        'train_max_threshold_ratios': np.array([.1, .3, .9]),
        'threshold_conformal': np.array(2.),
        'threshold_robust_sigma': np.array(3.),
        'step_feature_threshold_conformal': np.ones((2, 3)),
        'spike_step_feature_threshold_robust_sigma': np.ones((2, 3))*3.5,
        'offset_step_feature_threshold_robust_median': np.zeros((2, 3)),
        'offset_step_feature_threshold_robust_mad': np.ones((2, 3)),
        'step_feature_robust_median': np.zeros((2, 3)),
        'step_feature_robust_mad': np.ones((2, 3))})
    assert identities(root) == before
    rewrite_npz(stats, {'combined_score_scaling_center_anchor': np.array(.6)})
    assert identities(root) == before


@pytest.mark.parametrize('field', ['threshold', 'spike_threshold', 'offset_threshold'])
def test_final_json_threshold_changes_identity(tmp_path, field):
    root = tmp_path/'cylinder'; make_cylinder(root)
    before = identities(root)
    path = root/'golden_meta.json'; doc = json.loads(path.read_text())
    doc['models']['all'][field] *= 1.2
    path.write_text(json.dumps(doc))
    assert all(a != b for a, b in zip(before, identities(root)))


@pytest.mark.parametrize('field', ['step_feature_thresholds', 'spike_step_feature_thresholds',
                                  'offset_step_feature_thresholds', 'model_golden_raw'])
def test_final_npz_arrays_change_identity(tmp_path, field):
    root = tmp_path/'cylinder'; make_cylinder(root)
    before = identities(root)
    info = json.loads((root/'golden_meta.json').read_text())['models']['all']
    rewrite_npz(root/info['stats_path'], changes={field: lambda values: values+1})
    assert all(a != b for a, b in zip(before, identities(root)))


@pytest.mark.parametrize('mode', ['per_chamber', 'integrated'])
def test_piecewise_reprojection_keeps_history_and_details(tmp_path, monkeypatch, mode):
    step, cyl = packages(tmp_path, mode); cfg = config(tmp_path, mode)
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    record = {'chamber': 'DSV2', 'recipe': '29a', 'model': 'same-model', 'score_raw': .8,
              'threshold_raw': 1., 'ratio_thr': .8}
    record['score_components'] = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), record, tmp_path, cfg)
    archive = tmp_path/'saved.npz'; np.savez(archive, meta_json=json.dumps(record))
    original = copy.deepcopy(record); before_bytes = archive.read_bytes()
    before = identities(cyl)
    meta_path = cyl/'golden_meta.json'; meta = json.loads(meta_path.read_text())
    meta['models']['all'].update(combined_score_scaling=median_contract(), threshold_method='mad',
                                threshold_sigma=3.5, spike_threshold_candidates=[1, 2])
    meta_path.write_text(json.dumps(meta))
    rewrite_npz(cyl/meta['models']['all']['stats_path'], {'train_max_threshold_ratios': np.array([.1, .3])})
    monkeypatch.setattr(scoring, 'step_time_score', lambda *a: pytest.fail('no reinference'))
    monkeypatch.setattr(scoring, 'cylinder_score', lambda *a: pytest.fail('no reinference'))
    projected = scoring.current_components(record, scoring.versions(tmp_path, cfg)['DSV2'])
    c = projected['cylinder']; saved = original['score_components']['cylinder']
    assert c['current_model_status'] == 'current' and c['scaling_applied'] and c['scaling_version'] == 2
    assert c['normalized_ratio'] == pytest.approx(scaling.scale(saved['raw_ratio'], median_contract(), 'max_threshold_ratio'))
    assert c['raw_score'] == saved['raw_score'] and c['raw_ratio'] == saved['raw_ratio']
    assert c['scaling_digest'] != saved['scaling_digest'] and c['inference_digest'] == saved['inference_digest']
    assert c['step_sensor_details'] == saved['step_sensor_details']
    assert projected['step_time']['step_details'] == original['score_components']['step_time']['step_details']
    assert before == identities(cyl) and record == original and archive.read_bytes() == before_bytes


@pytest.mark.parametrize('bad', [None, [], 'invalid', {'method': 'other'}, median_contract(center_anchor=1)])
def test_bad_piecewise_contract_keeps_raw_inference(tmp_path, bad):
    root = tmp_path/'cylinder'; make_cylinder(root)
    baseline = scoring.cylinder_score(root, sample())
    path = root/'golden_meta.json'; doc = json.loads(path.read_text())
    doc['models']['all']['combined_score_scaling'] = bad; path.write_text(json.dumps(doc))
    actual = scoring.cylinder_score(root, sample())
    assert actual['available'] and not actual['scaling_applied'] and actual['normalization_reason']
    assert actual['raw_ratio'] == baseline['raw_ratio'] and actual['ratio'] == baseline['ratio']
    assert actual['step_sensor_details'] == baseline['step_sensor_details']


@pytest.mark.parametrize('mode', ['per_chamber', 'integrated'])
@pytest.mark.parametrize('chamber', ['DSV1', 'DSV2', 'DSV3', 'DSV4', 'DSV5', 'DSV6'])
def test_all_chambers_and_shared_model_use_median_contract(tmp_path, monkeypatch, mode, chamber):
    step, cyl = packages(tmp_path, mode)
    if mode == 'per_chamber' and chamber != 'DSV2':
        step.rename(step.parent/chamber); cyl.rename(cyl.parent/chamber)
        step, cyl = step.parent/chamber, cyl.parent/chamber
    cfg = config(tmp_path, mode)
    path = cyl/'golden_meta.json'; meta = json.loads(path.read_text())
    meta['models']['all']['combined_score_scaling'] = median_contract()
    path.write_text(json.dumps(meta))
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    c = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'),
                        {'chamber': chamber, 'recipe': '29a', 'ratio_thr': .8}, tmp_path, cfg)['cylinder']
    assert c['available'] and c['scaling_applied'] and c['scaling_version'] == 2
    assert c['normalized_ratio'] == pytest.approx(scaling.scale(c['raw_ratio'], median_contract(), 'max_threshold_ratio'))
    assert c['raw_score'] == c['raw_ratio'] and c['inference_digest'] == scoring.inference_digest(cyl)
    assert c['scaling_digest'] and c['step_sensor_details']


def test_previous_portable_canonical_archive_still_matches(tmp_path, monkeypatch):
    step, cyl = packages(tmp_path); cfg = config(tmp_path)
    monkeypatch.setattr(scoring.sd, 'read_process_file', lambda path: sample().frame)
    record = {'chamber': 'DSV2', 'recipe': '29a', 'model': 'same-model', 'score_raw': .8,
              'threshold_raw': 1., 'ratio_thr': .8}
    record['score_components'] = scoring.inspect(Path('WUK370A_PMCUNIT8_29a.csv'), record, tmp_path, cfg)
    for kind, path in [('step_time', step), ('cylinder', cyl)]:
        c = record['score_components'][kind]
        c['artifact_digest'] = scoring.artifact_digests(path)['canonical_v2'] + (':'+scoring.CYLINDER_RATIO_CONTRACT if kind == 'cylinder' else '')
        c['inference_digest'] = 'previous-byte-digest'
        c['routing_version'] = 'previous-routing'
    projected = scoring.current_components(record, scoring.versions(tmp_path, cfg)['DSV2'])
    assert all(projected[k]['current_model_status'] == 'current' and projected[k]['scaling_applied'] for k in ('step_time', 'cylinder'))


@pytest.mark.parametrize('center', [.01, .3, .5, .9, .999])
def test_piecewise_float_rounding_preserves_threshold_sides(center):
    below, above = float(np.nextafter(1., 0.)), float(np.nextafter(1., 2.))
    assert scaling.scale(below, median_contract(center), 'max_threshold_ratio') < 1
    assert scaling.scale(1., median_contract(center), 'max_threshold_ratio') == 1
    assert scaling.scale(above, median_contract(center), 'max_threshold_ratio') > 1
    approximate = median_contract(center, lower_denominator=center*(1+1e-8), upper_denominator=(1-center)*(1+1e-8))
    assert scaling.scale(center, approximate, 'max_threshold_ratio') == .5
    assert scaling.scale(1., approximate, 'max_threshold_ratio') == 1
