"""StepTime v0.4 and Golden v0.23 deployed inference/storage contracts."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.app import integrated_scores as scoring
from src.app.auxiliary import step_data as sd, golden_scoring as gs
from src.app.sensor_differences import PHASE_VALVES, valve_phase_steps
from test_integrated_scores import make_step, make_cylinder, sample


def stage_sample():
    steps = np.repeat(np.arange(1, 9), 10)
    frame = pd.DataFrame({'Date': ['2026-11-13'] * len(steps),
                          'Time': [(pd.Timestamp('2026-11-13') + pd.Timedelta(seconds=i)).strftime('%H:%M:%S') for i in range(len(steps))],
                          'ProcessStep': steps})
    for valve in PHASE_VALVES:
        frame[valve] = 0.
    frame.loc[frame.ProcessStep.isin([1, 2]), '9000002'] = 1.
    frame.loc[frame.ProcessStep.isin([3, 4]), '9000009'] = 1.
    frame.loc[frame.ProcessStep.isin([5, 6]), '9000004'] = 1.
    frame.loc[frame.ProcessStep == 7, ['9000011', '9000012']] = 1.
    frame.loc[frame.ProcessStep == 8, '9000013'] = 1.
    return SimpleNamespace(equipment='EQ', chamber='PMCUNIT7', recipe='29a', frame=frame)


def make_stage(root, order=('process', 'supply', 'discharge', 'wait'), definition=None):
    import joblib
    from sklearn.ensemble import IsolationForest
    root.mkdir(parents=True, exist_ok=True)
    train = np.asarray([[18+i*.02, 19+i*.01, 20-i*.02, 21+i*.01] for i in range(40)], np.float32)[:, :len(order)]
    model = IsolationForest(n_estimators=10, random_state=5).fit(train)
    joblib.dump(model, root/'model.joblib')
    np.savez(root/'stats.npz', normal_median=np.median(train, axis=0), normal_scale=np.ones(len(order)),
             normal_q25=np.percentile(train, 25, axis=0), normal_q75=np.percentile(train, 75, axis=0))
    info = {'analysis_unit': 'process_stage', 'stages': list(order), 'threshold': .6,
            'model_path': 'model.joblib', 'stats_path': 'stats.npz'}
    meta = {'analysis_unit': 'process_stage', 'group_by': 'all', 'models': {'all': info},
            'process_stage_definition': definition or {'version': 2, 'boundary_source': 'per_wafer_valve_io'}}
    (root/'step_time_meta.json').write_text(json.dumps(meta))
    return model, meta


def test_stage_inference_attribution_and_stored_schema(tmp_path):
    model, meta = make_stage(tmp_path)
    s = stage_sample()
    result = scoring.step_time_score(tmp_path, s)
    assert result['analysis_unit'] == 'process_stage' and result['stage_definition_version'] == 2
    assert 'step_details' not in result
    assert result['artifact_digest'] and result['inference_digest'] and result['raw_ratio'] == result['ratio']
    assert result['anomaly_score'] == result['score']
    assert [d['stage'] for d in result['stage_details']] == meta['models']['all']['stages']
    x = np.asarray([[20, 20, 20, 20]], np.float32)
    assert result['score'] == pytest.approx(-model.score_samples(x)[0])
    medians = np.load(tmp_path/'stats.npz')['normal_median']
    for i, detail in enumerate(result['stage_details']):
        assert detail['label'] == sd.PROCESS_STAGE_LABELS[detail['stage']]
        assert detail['actual'] == 20 and detail['start_step'] == min(detail['steps']) and detail['end_step'] == max(detail['steps'])
        assert detail['steps'] == {'supply': [1, 2], 'wait': [3, 4], 'process': [5, 6], 'discharge': [7, 8]}[detail['stage']]
        counter = x.copy(); counter[0, i] = medians[i]
        assert detail['contribution'] == pytest.approx(result['score']+model.score_samples(counter)[0])
        assert detail['robust_deviation'] == pytest.approx(abs(20-medians[i]))
        assert all(k in detail for k in ('median', 'q25', 'q75'))
    # A different wafer of the same recipe has its own valve boundary.
    changed = stage_sample(); changed.frame.loc[changed.frame.ProcessStep == 2, ['9000002', '9000009']] = [0, 1]
    alternate = scoring.step_time_score(tmp_path, changed)
    assert next(d for d in alternate['stage_details'] if d['stage'] == 'supply')['actual'] == 10
    assert next(d for d in alternate['stage_details'] if d['stage'] == 'wait')['actual'] == 30
    alternate_x = np.asarray([[20, 10, 20, 30]], np.float32)
    assert alternate['score'] == pytest.approx(-model.score_samples(alternate_x)[0])
    for i, detail in enumerate(alternate['stage_details']):
        counter = alternate_x.copy(); counter[0, i] = medians[i]
        assert detail['contribution'] == pytest.approx(alternate['score'] + model.score_samples(counter)[0])


def test_legacy_missing_analysis_unit_is_step_and_numerically_identical(tmp_path):
    make_step(tmp_path/'model')
    before = scoring.step_time_score(tmp_path/'model', sample())
    assert before['analysis_unit'] == 'process_step' and 'stage_details' not in before
    path = tmp_path/'model/step_time_meta.json'; meta = json.loads(path.read_text())
    meta['analysis_unit'] = 'process_step'; meta['models']['all']['analysis_unit'] = 'process_step'
    path.write_text(json.dumps(meta))
    after = scoring.step_time_score(tmp_path/'model', sample())
    assert before['step_details'] == after['step_details']
    assert before['score'] == after['score'] and before['ratio'] == after['ratio']


@pytest.mark.parametrize('phase', ['wait', 'discharge'])
@pytest.mark.parametrize('misses', [5, 6])
def test_original_sample_mismatch_boundary_matches_analysis(phase, misses):
    frame = stage_sample().frame
    selected = frame.index[frame.ProcessStep.isin([3, 4])] if phase == 'wait' else frame.index[frame.ProcessStep == 7]
    if phase == 'wait':
        for step in (3, 4):
            frame.loc[frame.index[frame.ProcessStep == step][:misses], '9000002'] = 1.
    else:
        frame.loc[selected[:misses], '9000012'] = 0.
    archive = {'step': frame.ProcessStep.to_numpy(), 'rca_io': frame[list(PHASE_VALVES)].to_numpy(), 'meta': {'rca_io_cols': list(PHASE_VALVES)}}
    expected = valve_phase_steps(archive)
    if misses == 5:
        durations, steps, _ = sd.extract_process_stage_durations(frame)
        assert steps == expected['steps'] and all(v == 20 for v in durations.values())
    else:
        assert expected['status'] == 'unavailable'
        with pytest.raises(ValueError): sd.extract_process_stage_durations(frame)


def corrupt(frame, case):
    if case == 'extra_valve': frame['4000099'] = 1
    elif case == 'missing': frame.drop(columns=['9000002'], inplace=True)
    elif case == 'duplicate': frame['IO_9000009_duplicate'] = frame['9000009']
    elif case == 'nan': frame.loc[0, '9000002'] = np.nan
    elif case == 'negative': frame.loc[0, '9000002'] = -1
    elif case == 'repeat': frame.loc[len(frame)-1, 'ProcessStep'] = 1
    elif case == 'discontinuous':
        frame.loc[frame.ProcessStep == 4, ['9000009', '9000002']] = [0, 1]
        frame.loc[frame.ProcessStep == 6, ['9000009', '9000004']] = [1, 0]
    elif case == 'reversed': frame.loc[frame.ProcessStep == 1, ['9000011', '9000012']] = 1
    return frame


@pytest.mark.parametrize('case', ['missing', 'duplicate', 'nan', 'negative', 'repeat', 'discontinuous', 'reversed'])
def test_bad_boundaries_only_disable_steptime(tmp_path, monkeypatch, case):
    root = tmp_path/'model'; make_stage(root)
    s = stage_sample(); corrupt(s.frame, case)
    monkeypatch.setattr(scoring, 'paths', lambda *args: (root, root))
    monkeypatch.setattr(scoring, 'status_versions', lambda *args: {})
    monkeypatch.setattr(scoring, 'cylinder_candidates', lambda *args: [root])
    monkeypatch.setattr(scoring, 'cylinder_package', lambda *args: root)
    monkeypatch.setattr(scoring, 'cylinder_score', lambda *args: {'available': True, 'ratio': .8})
    monkeypatch.setattr(sd, 'read_process_file', lambda *args, **kwargs: s.frame)
    result = scoring.inspect(tmp_path/'wafer.log', {'chamber': 'DSV1', 'ratio_thr': .9}, tmp_path, {})
    assert not result['step_time']['available'] and result['step_time']['reason']
    assert result['tcn']['available'] and result['cylinder']['available']
    assert result['integrated']['ratio'] == .9


def test_invalid_steps_ignored_on_original_grid_and_reader(tmp_path):
    frame = stage_sample().frame
    extra = frame.iloc[:5].copy(); extra.ProcessStep = [0, -1, 3.5, np.inf, np.nan]
    extra['9000009'] = 1
    mixed = pd.concat([extra, frame], ignore_index=True)
    expected = sd.extract_process_stage_durations(frame)
    assert sd.extract_process_stage_durations(mixed) == expected
    path = tmp_path/'wafer.csv'; mixed.to_csv(path, index=False)
    parsed = sd.read_process_file(path, analysis_unit='process_stage')
    assert sd.extract_process_stage_durations(parsed) == expected


def manual_definition():
    return {'version': 2, 'boundary_source': 'manual_inclusive_ranges',
            'manual_ranges': dict(supply=[1, 2], wait=[3, 4], process=[5, 6], discharge=[7, 8])}


def test_manual_ranges_use_saved_inclusive_boundaries_without_io(tmp_path):
    _, meta = make_stage(tmp_path, definition=manual_definition())
    s = stage_sample(); s.frame.drop(columns=list(PHASE_VALVES), inplace=True)
    result = scoring.step_time_score(tmp_path, s)
    assert [d['steps'] for d in result['stage_details']] == [[5, 6], [1, 2], [7, 8], [3, 4]]
    assert result['stage_source'] == 'manual_inclusive_ranges'
    for missing in [1, 2, 5, 8]:
        bad = SimpleNamespace(**vars(s)); bad.frame = s.frame[s.frame.ProcessStep != missing]
        with pytest.raises(ValueError): scoring.step_time_score(tmp_path, bad)
    # Reject reversed order and duplicated/overlapping artifact ranges.
    s.frame = s.frame.sort_values('ProcessStep', ascending=False)
    with pytest.raises(ValueError): scoring.step_time_score(tmp_path, s)
    definition = manual_definition(); definition['manual_ranges']['wait'] = [2, 4]
    with pytest.raises(ValueError): sd.extract_process_stage_durations(stage_sample().frame, definition=definition)
    # Missing interior step in a wider manual range is not silently accepted.
    definition = manual_definition(); definition['manual_ranges']['supply'] = [1, 3]; definition['manual_ranges']['wait'] = [4, 4]
    with pytest.raises(ValueError): sd.extract_process_stage_durations(stage_sample().frame.query('ProcessStep != 2'), definition=definition)


@pytest.mark.parametrize('mode', ['integrated', 'per_chamber'])
def test_deployed_routing_supports_both_stage_and_step(tmp_path, mode):
    config = {'_auxiliary_mode': mode}
    root, _ = scoring.paths(tmp_path, config, 'DSV1')
    make_stage(root)
    source = tmp_path/'PMCUNIT7_29a.csv'; stage_sample().frame.to_csv(source, index=False)
    result = scoring.inspect(source, {'chamber': 'DSV1', 'ratio_thr': .5}, tmp_path, config)
    assert result['step_time']['available'] and result['step_time']['analysis_unit'] == 'process_stage'
    assert result['step_time']['inference_digest']
    assert 'normalization_reason' in result['step_time']


def test_saved_unit_details_immutable_and_summary_not_rebuilt(tmp_path):
    make_stage(tmp_path/'stage'); make_step(tmp_path/'step')
    stage = scoring.step_time_score(tmp_path/'stage', stage_sample())
    step = scoring.step_time_score(tmp_path/'step', sample()); step.pop('analysis_unit')
    for saved, current_root in [(stage, tmp_path/'step'), (step, tmp_path/'stage')]:
        original = copy.deepcopy(saved)
        current = {'step_time': scoring.artifact_digest(current_root), 'legacy_step_time': ['different']}
        result = scoring.current_components({'ratio_thr': .3, 'score_components': {'step_time': saved}}, current)
        unit = 'process_stage' if 'stage_details' in saved else 'process_step'
        field = 'stage_details' if unit == 'process_stage' else 'step_details'
        assert result['step_time']['analysis_unit'] == unit
        assert result['step_time'][field] == original[field] and saved == original
        assert result['step_time']['stored_result'] and result['step_time']['current_model_status'] == 'different'
        compact = scoring.summary(result)
        assert compact['step_time']['analysis_unit'] == unit and field not in compact['step_time']
        summary_only = scoring.current_components({'ratio_thr': .3, 'score_components': compact}, current)
        assert 'step_details' not in summary_only['step_time'] and 'stage_details' not in summary_only['step_time']
    detail_only = scoring.archived({'score_components': {'step_time': {'analysis_unit': 'process_stage', 'stage_details': stage['stage_details']}}})
    assert detail_only['step_time']['stored_result']


@pytest.mark.parametrize('field', ['analysis_unit', 'process_stage_definition', 'stages', 'spike_min_raw_deviation'])
def test_inference_identity_includes_new_contract_fields(tmp_path, field):
    path = tmp_path/'step_time_meta.json'
    doc = {'models': {'all': {}}}; path.write_text(json.dumps(doc))
    first = scoring.artifact_digest(tmp_path), scoring.inference_digest(tmp_path)
    if field in ('stages', 'spike_min_raw_deviation'): doc['models']['all'][field] = ['supply', 'wait', 'process', 'discharge'] if field == 'stages' else .15
    else: doc[field] = 'process_stage' if field == 'analysis_unit' else manual_definition()
    path.write_text(json.dumps(doc))
    assert first[0] != scoring.artifact_digest(tmp_path) and first[1] != scoring.inference_digest(tmp_path)


@pytest.mark.parametrize('invalid', [-1., float('nan'), float('inf')])
def test_invalid_spike_floor_is_artifact_error(tmp_path, invalid):
    make_cylinder(tmp_path/'cy')
    path = tmp_path/'cy/golden_meta.json'; meta = json.loads(path.read_text()); meta['models']['all']['spike_min_raw_deviation'] = invalid; path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='spike_min_raw_deviation'): scoring.cylinder_score(tmp_path/'cy', sample())
    with pytest.raises(ValueError, match='min_raw_deviation'): gs.original_grid_spike_scores(np.zeros((2, 1)), np.ones(2), {'1': [0, 2]}, np.zeros((2, 1)), np.ones((2, 1)), min_raw_deviation=invalid)


def test_spike_raw_floor_exact_boundary_topk_mask_and_peak():
    x = np.asarray([[.15, -.15, .15], [.150001, -.150001, .14], [0, 0, 0]], np.float32)
    kwargs = dict(process_steps=np.ones(3), step_offsets={'1': [0, 3]}, model_golden_scaled=np.zeros((3, 3)), error_scale=np.full((3, 3), .01))
    result = gs.original_grid_spike_scores(x, **kwargs, min_raw_deviation=.15)
    assert result.matrix[0, 0] > 0 and result.matrix[0, 1] > 0 and result.matrix[0, 2] == 0
    assert result.peak_raw_deviations[0, 2] == 0
    assert result.peak_original_indices[0, 0] == 1
    only_boundary = gs.original_grid_spike_scores(x[:1], **{**kwargs, 'process_steps': [1], 'step_offsets': {'1': [0, 1]}, 'model_golden_scaled': np.zeros((1, 3)), 'error_scale': np.ones((1, 3))}, min_raw_deviation=.15)
    assert np.all(only_boundary.matrix == 0) and np.all(only_boundary.peak_raw_deviations == 0)
    topk = gs.original_grid_spike_scores(x, **kwargs, top_k=3, min_raw_deviation=.15)
    assert topk.matrix[0, 0] == pytest.approx(result.matrix[0, 0]/3)
    mask = np.ones_like(x, bool); mask[1] = False
    masked = gs.original_grid_spike_scores(x, **kwargs, transient_mask=mask, min_raw_deviation=.15)
    assert np.all(masked.matrix == 0) and np.all(masked.peak_raw_deviations == 0)
    # Apply the floor AFTER removing learned center and sustained offset.
    offset_values = np.asarray([[.125, -.125, 0], [.25, -.25, .125], [0, 0, 0]], np.float32)
    uncentered = gs.original_grid_spike_scores(offset_values, **kwargs, min_raw_deviation=.15)
    centered = gs.original_grid_spike_scores(offset_values+2, **kwargs, residual_center=np.full((3, 3), .5), baseline_offsets=np.full((1, 3), 1.5), min_raw_deviation=.15)
    np.testing.assert_array_equal(centered.matrix, uncentered.matrix)
    legacy = gs.original_grid_spike_scores(x, **kwargs)
    zero = gs.original_grid_spike_scores(x, **kwargs, min_raw_deviation=0.)
    np.testing.assert_array_equal(legacy.matrix, zero.matrix)


@pytest.mark.parametrize('mode', ['legacy', 'offset_aware_mad', 'duration_aware_offset_mad', 'duration_classified_offset_mad'])
def test_all_cylinder_spike_paths_receive_floor_without_changing_shape_offset(tmp_path, monkeypatch, mode):
    root = tmp_path/'cy'; make_cylinder(root, mode)
    original = scoring.cylinder_score(root, sample())
    assert original['spike_min_raw_deviation'] == 0
    path = root/'golden_meta.json'; meta = json.loads(path.read_text()); meta['models']['all']['spike_min_raw_deviation'] = .15; path.write_text(json.dumps(meta))
    calls = []; real = gs.original_grid_spike_scores
    def track(*args, **kwargs):
        calls.append(kwargs.get('min_raw_deviation'))
        return real(*args, **kwargs)
    monkeypatch.setattr(gs, 'original_grid_spike_scores', track)
    result = scoring.cylinder_score(root, sample())
    assert calls == [.15] * (2 if mode == 'duration_classified_offset_mad' else 1)
    assert result['shape_ratio'] == original['shape_ratio']
    if 'offset_ratio' in original: assert result['offset_ratio'] == original['offset_ratio']


def test_group_unit_overrides_top_level_and_missing_top_level_supported(tmp_path):
    root = tmp_path/'model'; make_stage(root)
    path = root/'step_time_meta.json'; meta = json.loads(path.read_text())
    meta.pop('analysis_unit'); path.write_text(json.dumps(meta))
    assert scoring.step_time_score(root, stage_sample())['analysis_unit'] == 'process_stage'
    meta['analysis_unit'] = 'process_step'; path.write_text(json.dumps(meta))
    assert scoring.step_time_score(root, stage_sample())['analysis_unit'] == 'process_stage'


def test_filtered_spike_peak_raw_deviation_is_saved(tmp_path):
    root = tmp_path/'cylinder'; make_cylinder(root)
    path = root/'golden_meta.json'; meta = json.loads(path.read_text())
    meta['models']['all']['spike_min_raw_deviation'] = 100
    path.write_text(json.dumps(meta))
    result = scoring.cylinder_score(root, sample())
    assert result['spike_ratio'] == 0 and result['shape_ratio'] > 0
    assert all(d['spike_peak_raw_deviation'] == 0 and d['spike_peak_cell_score'] == 0 for d in result['step_sensor_details'])


def test_changed_cylinder_floor_does_not_replace_historical_details(tmp_path):
    root = tmp_path/'cy'; make_cylinder(root)
    old = scoring.cylinder_score(root, sample())
    saved = {'ratio_thr': .4, 'score_components': {'cylinder': old}}
    snapshot = copy.deepcopy(saved)
    path = root/'golden_meta.json'; meta = json.loads(path.read_text()); meta['models']['all']['spike_min_raw_deviation'] = .15; path.write_text(json.dumps(meta))
    current = {'cylinder': 'changed', 'legacy_cylinder': ['changed']}
    displayed = scoring.current_components(saved, current)['cylinder']
    assert displayed['step_sensor_details'] == old['step_sensor_details']
    assert displayed['raw_ratio'] == old['raw_ratio'] and displayed['ratio'] == old['ratio']
    assert displayed['current_model_status'] == 'different' and saved == snapshot


@pytest.mark.parametrize('columns', [
    ['4000099'], ['9000015-9000018'], ['4000105~4000108'],
    ['4000105', '4000106', '4000107', '4000108'], ['4000099', 'extra_4000099'],
])
@pytest.mark.parametrize('value', [1., np.nan, np.inf, -1., 'OPEN'])
def test_only_required_valves_participate_in_stage_inference(tmp_path, columns, value):
    root = tmp_path/'model'; make_stage(root, definition={
        'version': 2, 'boundary_source': 'per_wafer_valve_io', 'valve_scope': 'required_valves_only'})
    s = stage_sample(); baseline = scoring.step_time_score(root, s)
    for name in columns: s.frame[name] = value
    result = scoring.step_time_score(root, s)
    assert result['stage_details'] == baseline['stage_details'] and result['score'] == baseline['score']
    archive = {'step': s.frame.ProcessStep.to_numpy(), 'rca_io': s.frame[list(PHASE_VALVES)+columns].to_numpy(),
               'meta': {'rca_io_cols': list(PHASE_VALVES)+columns}}
    detected = valve_phase_steps(archive)
    assert detected['status'] == 'ok' and detected['steps']['wait'] == [3, 4]
    assert detected['valve_scope'] == 'required_valves_only'


def test_required_blocker_diagnostics_ignore_nonrequired_valves():
    frame = stage_sample().frame
    frame.loc[frame.ProcessStep.isin([3, 4]), '9000002'] = 1
    frame['4000099'] = 1
    frame['9000015-9000018'] = 1
    frame['4000105'] = np.inf
    with pytest.raises(ValueError) as error: sd.extract_process_stage_durations(frame)
    message = str(error.value)
    assert '대기 경계 없음' in message and '방해밸브=9000002(10)' in message
    assert '4000099' not in message and '4000105' not in message
    assert '불일치=10' in message
    frame['9000002'] = 0
    frame['9000012'] = 0
    with pytest.raises(ValueError) as error: sd.extract_process_stage_durations(frame)
    assert '배출 경계 없음' in str(error.value) and '동시일치=0' in str(error.value)


def test_explicit_valve_scope_contract_cannot_silently_use_a_different_rule():
    definition = {'version': 2, 'valve_scope': 'required_valves_only'}
    s = stage_sample(); s.frame['4000099'] = 1
    assert sd.extract_process_stage_durations(s.frame, definition=definition)[1]['wait'] == [3, 4]
    definition['valve_scope'] = 'all_recorded_valves'
    with pytest.raises(ValueError, match='valve_scope'): sd.extract_process_stage_durations(s.frame, definition=definition)


def test_required_valve_scope_leaves_process_step_inference_unchanged(tmp_path):
    make_step(tmp_path/'model'); s = sample()
    before = scoring.step_time_score(tmp_path/'model', s)
    for code in ('9000002', '9000009', '4000099', '9000015-9000018'): s.frame[code] = 1
    after = scoring.step_time_score(tmp_path/'model', s)
    assert before['score'] == after['score'] and before['step_details'] == after['step_details']


@pytest.mark.parametrize('order', [('supply', 'process'), ('process', 'supply'), ('wait',)])
def test_selected_stage_model_preserves_artifact_vector_and_only_selected_details(tmp_path, order):
    model, meta = make_stage(tmp_path, order=order)
    meta['models']['all']['model_stages'] = list(order)
    (tmp_path/'step_time_meta.json').write_text(json.dumps(meta))
    wafer = stage_sample()
    wafer.frame.loc[wafer.frame.ProcessStep == 2, ['9000002', '9000009']] = [0, 1]
    result = scoring.step_time_score(tmp_path, wafer)
    durations = {'supply': 10, 'wait': 30, 'process': 20, 'discharge': 20}
    assert result['model_stages'] == list(order)
    assert [d['stage'] for d in result['stage_details']] == list(order)
    assert result['score'] == pytest.approx(-model.score_samples(np.asarray([[durations[k] for k in order]], np.float32))[0])
    assert [d['actual'] for d in result['stage_details']] == [durations[k] for k in order]
    assert 'step_details' not in result
    wafer.frame['9000009'] = 0  # non-model WAIT boundary remains necessary
    with pytest.raises(ValueError): scoring.step_time_score(tmp_path, wafer)


@pytest.mark.parametrize('stages', [[], ['supply', 'supply'], ['unknown'], 'supply', [1], None])
def test_invalid_selected_stage_contract_is_rejected(tmp_path, stages):
    _, meta = make_stage(tmp_path)
    meta['models']['all']['model_stages'] = stages
    (tmp_path/'step_time_meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='단계 구성 오류'): scoring.step_time_score(tmp_path, stage_sample())


def test_absent_stage_lists_fall_back_to_four_stage_legacy_model(tmp_path):
    _, meta = make_stage(tmp_path, order=tuple(sd.PROCESS_STAGE_KEYS))
    del meta['models']['all']['stages']
    (tmp_path/'step_time_meta.json').write_text(json.dumps(meta))
    result = scoring.step_time_score(tmp_path, stage_sample())
    assert result['model_stages'] == list(sd.PROCESS_STAGE_KEYS)
    assert len(result['stage_details']) == 4
