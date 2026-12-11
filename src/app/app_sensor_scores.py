"""Train-OK ProcessStep × sensor calibration for anomaly-detail bars.

Matrix rules match IO-Recon-TCN 98afe91 _app_score_matrix_from_level.
Diagnostic sigma ratios stay separate from verified inspection-threshold contributions.
"""
import json
import math
from pathlib import Path
import numpy as np
from src import sensor_names as SN
from src.wafer_score_override import effective_wafer_score
from src.score_sensor_weights import load_profile, apply_weights, _resolved, validate_source_profile


class AppScoreUnavailable(ValueError):
    pass


def model_sensor_sigma(model_dir, recipe=None, config=None, per_recipe=None):
    """Use the applied model's saved k, never its requested training option."""
    path = Path(config) if config is not None else Path(model_dir) / 'search_best.json'
    if not path.exists():
        path = Path(model_dir) / 'best_search.json'
    try:
        root = json.loads(path.read_text(encoding='utf-8-sig'))
        best = root.get('best') or {}
        val = best.get('val') or {}
        nested = val.get('threshold')
        sources = [val] + ([nested] if isinstance(nested, dict) else [])
        def valid(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        if per_recipe is None:
            per_recipe = any(isinstance(src.get('threshold_by_recipe'), dict) for src in [val, best, root]) or any(isinstance(src.get('threshold_sigma_by_recipe'), dict) for src in sources)
        if per_recipe:
            for src in sources:
                mapping = src.get('threshold_sigma_by_recipe')
                value = mapping.get(str(recipe)) if isinstance(mapping, dict) else None
                if valid(value):
                    return float(value)
        for src in sources:
            value = src.get('threshold_sigma')
            if valid(value):
                return float(value)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return 3.5


def inspection_tcn(archive):
    """Read the recorded decision, never recalibrate it from a current model."""
    meta = archive['meta']
    c = (meta.get('score_components') or {}).get('tcn') or {}
    score = c.get('raw_score', c.get('score'))
    threshold = c.get('threshold')
    if score is None: score = meta.get('score_raw')
    if threshold is None: threshold = meta.get('threshold_raw')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in (score, threshold)) or threshold <= 1e-12 or score < 0:
        raise AppScoreUnavailable('검사 당시 웨이퍼 원점수 또는 임계값이 없습니다.')
    return float(score), float(threshold)


def contribution_matrix(archive):
    """Verify additivity against the archived total before exposing any subset."""
    meta = archive['meta']; score, threshold = inspection_tcn(archive)
    if meta.get('score_overridden'):
        raise AppScoreUnavailable('강제 점수는 센서 기여분으로 분해할 수 없습니다.')
    settings = meta.get('tcn_score_settings') or {}
    norm = settings.get('score_norm')
    nonadditive = settings.get('score_agg_enabled') and (
        settings.get('resid_agg') != 'sum' or settings.get('wafer_agg') != 'sum' or settings.get('wafer_topk'))
    if norm not in ('none', 'time', 'final') or nonadditive:
        raise AppScoreUnavailable('검사 당시 센서 합산 점수 설정을 확인할 수 없습니다.')
    columns = meta.get('sensor_cols') or []
    if (meta.get('score_sensor_weight_profile') or {}).get('version') and meta.get('level_sensor_weighting') != 'applied':
        raise AppScoreUnavailable('검사 당시 센서 가중치 적용 상태를 확인할 수 없습니다.')
    if archive.get('app_score_level') is None:
        raise AppScoreUnavailable('이전 검사에 센서 기여분 계산용 점수가 없습니다.')
    level = np.asarray(archive['app_score_level'], dtype=np.float64); step = np.asarray(archive['step'])
    if (level.ndim != 2 or step.shape != (len(level),) or not columns or len(set(columns)) != len(columns)
            or level.shape[1] != len(columns) or not np.isfinite(level).all()
            or not np.isfinite(step).all() or not np.equal(step, step.astype(int)).all()):
        raise AppScoreUnavailable('보관 센서·스텝 점수 배열을 확인할 수 없습니다.')
    denominator = meta.get('n_tp') if norm in ('time', 'final') else 1
    if not isinstance(denominator, (int, np.integer)) or isinstance(denominator, bool) or not 0 < denominator <= len(level):
        raise AppScoreUnavailable('검사 당시 유효 타임포인트 수가 없습니다.')
    steps = sorted(set(int(v) for v in step if v != 0))
    matrix = np.asarray([np.maximum(level[step == st], 0).sum(axis=0)/denominator for st in steps])
    if not steps or not math.isclose(float(matrix.sum()), score, rel_tol=1e-6, abs_tol=5.1e-7):
        raise AppScoreUnavailable('보관 센서 점수 합계와 검사 당시 웨이퍼 원점수가 다릅니다.')
    return matrix, steps, columns, score, threshold


def wafer_sensor_contributions(archive, diagnostics=None, selected_steps=None, selected_sensors=None):
    matrix, steps, columns, score, threshold = contribution_matrix(archive)
    chosen_steps = set(steps if selected_steps is None else selected_steps) - {0}
    chosen_sensors = set(columns if selected_sensors is None else selected_sensors)
    if (not chosen_steps or any(not isinstance(st, (int, np.integer)) or st <= 0 for st in chosen_steps)
            or not chosen_sensors or chosen_sensors-set(columns)):
        raise AppScoreUnavailable('유효한 스텝·센서를 선택하세요.')
    all_steps = set(steps).issubset(chosen_steps)
    all_sensors = set(columns).issubset(chosen_sensors)
    values = matrix[np.isin(steps, list(chosen_steps))].sum(axis=0)
    diagnostic_rows = {row['sensor']: row for row in (diagnostics or {}).get('sensors', [])}
    rows = []
    for index, sensor in enumerate(columns):
        if sensor not in chosen_sensors: continue
        value = float(values[index]); diagnostic = diagnostic_rows.get(sensor, {})
        rows.append(dict(index=index, sensor=sensor, score=value/threshold, ratio=value/threshold,
                         selected_score=value, threshold_raw=threshold,
                         diagnostic_ratio=diagnostic.get('ratio'), diagnostic_threshold=diagnostic.get('threshold_raw')))
    total = score if all_steps and all_sensors else sum(row['selected_score'] for row in rows)
    return dict(available=True, contribution_available=True, method='tcn_wafer_contribution', sensors=rows,
                total_score=total, total_threshold=threshold, total_ratio=total/threshold,
                inspection_score=score, inspection_threshold=threshold, inspection_ratio=score/threshold,
                full_selection=all_steps and all_sensors, available_steps=steps, available_sensors=columns,
                process_steps=[st for st in steps if st in chosen_steps], threshold=1.0,
                score_basis='inspection_original' if all_steps and all_sensors else 'selected_contribution')


def selected_wafer_score(archive, diagnostics=None, steps=None, sensors=None):
    try:
        return wafer_sensor_contributions(archive, diagnostics, steps, sensors)
    except AppScoreUnavailable as exc:
        meta = archive['meta']; columns = meta.get('sensor_cols') or []
        actual_steps = {int(v) for v in np.asarray(archive['step']) if np.isfinite(v) and v != 0}
        full = (steps is None or bool(steps) and 0 not in steps and all(isinstance(st,(int,np.integer)) and st>0 for st in steps) and actual_steps.issubset(set(steps))) and (sensors is None or set(columns)==set(sensors))
        result = dict(diagnostics or {}, total_score=None, total_threshold=None, total_ratio=None, contribution_available=False, contribution_note=str(exc),
                      method='tcn_sensor_diagnostic', score_basis='sensor_diagnostic')
        try:
            score, threshold = inspection_tcn(archive)
            result.update(inspection_score=score, inspection_threshold=threshold, inspection_ratio=score/threshold)
            if full:
                result.update(available=True, method='tcn_original_selection', full_selection=True,
                              total_score=score, total_threshold=threshold, total_ratio=score/threshold,
                              score_basis='inspection_original')
                return result
        except AppScoreUnavailable:
            pass
        if steps is not None or sensors is not None:
            result.update(available=False, sensors=[], total_score=None, total_threshold=None, total_ratio=None, note=str(exc))
        return result


def load_reference(model_dir):
    folder = Path(model_dir) / '18_앱점수'
    try:
        meta = SN.normalize(json.loads((folder / 'metadata.json').read_text(encoding='utf-8-sig')))
        with np.load(folder / 'step_sensor_scores.npz', allow_pickle=True) as data:
            train = np.asarray(data['train_ok_scores'], dtype=np.float64)
            steps = np.asarray(data['process_steps'])
            sensors = [SN.name(x) for x in data['sensors'].tolist()]
    except (OSError, KeyError, ValueError) as exc:
        raise AppScoreUnavailable('모델 폴더의 18_앱점수/step_sensor_scores.npz와 metadata.json을 확인하세요.') from exc
    if steps.ndim != 1 or not np.isfinite(steps).all() or not np.equal(steps, steps.astype(int)).all():
        raise AppScoreUnavailable('앱점수 ProcessStep 목록이 올바르지 않습니다.')
    steps = steps.astype(int)
    if len(set(steps.tolist())) != len(steps) or len(set(sensors)) != len(sensors):
        raise AppScoreUnavailable('앱점수 스텝 또는 센서가 중복됩니다.')
    if train.ndim != 3 or train.shape[1:] != (len(steps), len(sensors)) or train.shape[0] < 2:
        raise AppScoreUnavailable('앱점수 행렬 크기 또는 학습 OK 표본 수(최소 2장)를 확인하세요.')
    if not np.isfinite(train).all() or (train < 0).any():
        raise AppScoreUnavailable('학습 OK 점수에 유효하지 않은 값이 있습니다.')
    if list(meta.get('process_steps', [])) != steps.tolist() or list(meta.get('sensors', [])) != sensors:
        raise AppScoreUnavailable('metadata.json과 NPZ의 스텝/센서 순서가 다릅니다.')
    for key in ('score_topk', 'score_resid_agg', 'score_time_avg', 'score_final_avg'):
        if key not in meta:
            raise AppScoreUnavailable('앱점수 계산 메타 누락: ' + key)
    for key in ('score_time_avg', 'score_final_avg'):
        if not isinstance(meta[key], bool):
            raise AppScoreUnavailable('앱점수 평균 설정이 올바르지 않습니다: ' + key)
    if meta['score_resid_agg'] not in ('sum', 'mean', 'max', 'p99'):
        raise AppScoreUnavailable('지원하지 않는 센서 집계 방식입니다.')
    topk = meta['score_topk']
    if isinstance(topk, bool) or not isinstance(topk, int) or topk < 0:
        raise AppScoreUnavailable('앱점수 top-k 설정이 올바르지 않습니다.')
    try:
        profile = load_profile(model_dir, sensors)
        if profile['version']:
            if meta.get('matrix_sensor_weighting') != 'applied' or meta.get('score_sensor_weight_profile_version') != 1:
                raise ValueError('학습 기준 행렬의 센서 가중치 적용 메타데이터 없음/불일치')
            stored = meta.get('score_sensor_weights')
            if isinstance(stored, dict) and 'resolved_sensor_weights' in stored:
                stored = stored['resolved_sensor_weights']
            if _resolved(stored, sensors) != profile['weights']:
                raise ValueError('학습 기준 행렬과 모델 센서 가중치 불일치')
        elif meta.get('score_sensor_weight_profile_version') or meta.get('matrix_sensor_weighting') == 'applied' and meta.get('score_sensor_weights') and any(v != 1 for v in _resolved(meta['score_sensor_weights'], sensors)):
            raise ValueError('가중 학습 기준 행렬의 score_sensor_weights.json 없음')
        meta['_sensor_weight_profile'] = profile
    except ValueError as exc:
        raise AppScoreUnavailable(str(exc)) from exc
    keep = steps != 0
    if not keep.any():
        raise AppScoreUnavailable('ProcessStep 0을 제외한 학습 스텝이 없습니다.')
    return train[:, keep, :], steps[keep], sensors, meta


def score_matrix(level, step, columns, steps, sensors, meta, source_meta=None):
    level = np.asarray(level, dtype=np.float64)
    step = np.asarray(step)
    if level.ndim != 2 or step.shape != (level.shape[0],) or len(columns) != level.shape[1]:
        raise AppScoreUnavailable('현재 웨이퍼의 점수·스텝·센서 배열 크기가 다릅니다.')
    if len(set(columns)) != len(columns) or set(columns) != set(sensors):
        raise AppScoreUnavailable('검사 당시 센서와 앱점수 기준 센서가 다릅니다. 같은 모델의 자료가 필요합니다.')
    if not np.isfinite(step).all() or not np.equal(step, step.astype(int)).all():
        raise AppScoreUnavailable('웨이퍼 ProcessStep 값이 올바르지 않습니다.')
    step = step.astype(int)
    keep = step != 0
    if not keep.any():
        raise AppScoreUnavailable('ProcessStep 0을 제외한 검사 구간이 없습니다.')
    if set(step[keep].tolist()) - set(steps.tolist()):
        raise AppScoreUnavailable('학습 앱점수 기준에 없는 ProcessStep이 있습니다.')
    level = level[:, [columns.index(s) for s in sensors]].copy()
    profile = meta.get('_sensor_weight_profile')
    if profile:
        try:
            weighting = validate_source_profile(source_meta, profile) if source_meta is not None else 'raw'
            if weighting not in ('raw', 'applied'):
                raise ValueError('보관 점수의 센서 가중치 적용 상태 오류')
            if weighting == 'raw':
                level = apply_weights(level, profile, sensors)
        except ValueError as exc:
            raise AppScoreUnavailable(str(exc)) from exc
    level[~keep] = 0.0
    if not np.isfinite(level).all():
        raise AppScoreUnavailable('보관 점수에 무한대/결측값이 있습니다. 재검사가 필요합니다.')
    level = np.maximum(0.0, level)
    topk = meta['score_topk']
    if 0 < topk < len(sensors):
        agg = meta['score_resid_agg']
        if agg == 'p99':
            per = np.percentile(level, 99.0, axis=0)
        elif agg == 'max':
            per = level.max(axis=0)
        elif agg == 'mean':
            per = level.mean(axis=0)
        else:
            per = level.sum(axis=0)
        selected = np.argsort(per)[::-1][:topk]
        mask = np.ones(len(sensors), dtype=bool)
        mask[selected] = False
        level[:, mask] = 0.0
    denom = max(1, int(keep.sum())) if meta['score_time_avg'] or meta['score_final_avg'] else 1
    return np.stack([level[step == st].sum(axis=0) / denom for st in steps])


def sensor_scores(model_dir, level, step, columns, sigma=3.5, selected_steps=None, reference=None, selected_sensors=None, sensor_basis="sigma", source_meta=None):
    train, steps, sensors, meta = reference if reference is not None else load_reference(model_dir)
    current = score_matrix(level, step, columns, steps, sensors, meta, source_meta)
    mask = np.ones(len(steps), dtype=bool)
    if selected_steps is not None:
        chosen = set(selected_steps) - {0}
        if not chosen:
            raise AppScoreUnavailable('ProcessStep 0을 제외한 스텝을 하나 이상 선택하세요.')
        if chosen - set(steps.tolist()):
            raise AppScoreUnavailable('이 챔버의 학습 기준에 없는 선택 스텝이 있습니다.')
        mask = np.isin(steps, list(chosen))
    sensor_mask = np.ones(len(sensors), dtype=bool)
    if selected_sensors is not None:
        chosen_sensors = set(selected_sensors)
        if not chosen_sensors:
            raise AppScoreUnavailable('센서를 하나 이상 선택하세요.')
        if chosen_sensors - set(sensors):
            raise AppScoreUnavailable('이 챔버의 학습 기준에 없는 선택 센서가 있습니다.')
        sensor_mask = np.isin(sensors, list(chosen_sensors))
    # Build top-k/time-normalized matrices first, then apply the same mask to both sides.
    samples = train[:, mask, :].sum(axis=1)
    mean, std = samples.mean(axis=0), samples.std(axis=0, ddof=0)
    if sensor_basis not in ('sigma', 'train_ok_max'):
        raise AppScoreUnavailable('지원하지 않는 센서 점수 기준입니다.')
    limits = samples.max(axis=0) if sensor_basis == 'train_ok_max' else mean + float(sigma) * std
    values = current[mask].sum(axis=0)
    rows = []
    for j, name in enumerate(sensors):
        if not sensor_mask[j]:
            continue
        limit, value = float(limits[j]), float(values[j])
        ratio = value / limit if math.isfinite(limit) and limit > 1e-12 else None
        rows.append(dict(index=columns.index(name), sensor=name,
                         sensor_weight=(meta.get("_sensor_weight_profile") or {}).get("weights", [1.] * len(sensors))[j],
                         score=min(ratio, 2.0) if ratio is not None else None,
                         ratio=ratio, selected_score=value, threshold_raw=limit,
                         train_mean=float(mean[j]), train_std=float(std[j]),
                         verdict=('NG' if value >= limit else 'OK') if math.isfinite(limit) and limit > 1e-12 else 'NA'))
    total_samples = samples[:, sensor_mask].sum(axis=1)
    total_limit = float(total_samples.mean() + float(sigma) * total_samples.std(ddof=0))
    total_value = float(values[sensor_mask].sum())
    total_ratio = total_value / total_limit if total_limit > 1e-12 else None
    return dict(total_score=total_value, total_threshold=total_limit, total_ratio=total_ratio,
                available=True, score_sensor_weight_profile=meta.get('_sensor_weight_profile'), method='train_ok_step_sensor_sigma', sensor_basis=sensor_basis, sigma=float(sigma),
                std_ddof=0, train_count=len(train), process_steps=steps[mask].tolist(),
                excluded_steps=[0], sensors=rows, threshold=1.0,
                additive_exact_match_expected=bool(meta.get('additive_exact_match_expected', False)))


class OfflineScoreExport:
    """Sufficient statistics preserve arbitrary step/sensor sum calibration offline."""
    def __init__(self):
        self.references = {}
        self.models = {}
        self.wafers = {}

    def add(self, key, model_dir, level, step, columns, record=None, override=None):
        model_key = str(model_dir)
        try:
            if model_key not in self.references:
                self.references[model_key] = load_reference(model_dir)
            reference = self.references[model_key]
            train, steps, sensors, meta = reference
            model_id = str(list(self.references).index(model_key))
            if model_id not in self.models:
                flat = train.reshape(len(train), -1)
                mean = flat.mean(axis=0)
                centered = flat - mean
                self.models[model_id] = dict(steps=steps.tolist(), sensors=sensors,
                    train_scores=flat.tolist(), mean=mean.tolist(), factor=(np.linalg.qr(centered, mode="r") / np.sqrt(len(train))).tolist(),
                    train_count=len(train), score_sensor_weight_profile=meta.get('_sensor_weight_profile'), additive_exact_match_expected=bool(meta.get('additive_exact_match_expected', False)))
            matrix = score_matrix(level, step, columns, steps, sensors, meta, record)
            self.wafers[key] = dict(model=model_id, matrix=matrix.reshape(-1).tolist(), columns=list(columns), sigma=model_sensor_sigma(model_dir, (record or {}).get('recipe')))
            audit = effective_wafer_score(record or {}, 0., 1., override)
            if audit["score_overridden"]:
                self.wafers[key]["override_ratio"] = audit["override_ratio"]
                self.wafers[key]["matched_pattern"] = audit["matched_pattern"]
        except (AppScoreUnavailable, ValueError, KeyError, OSError) as exc:
            self.wafers[key] = dict(missing=str(exc))

        # Decision-based selections do not depend on train-OK diagnostic artifacts.
        entry = self.wafers.setdefault(key, {})
        archive = dict(meta=dict(record or {}, sensor_cols=list(columns)), step=np.asarray(step),
                       app_score_level=None if (record or {}).get('_legacy_score_precision') else np.asarray(level))
        try:
            score, threshold = inspection_tcn(archive)
            entry.update(inspection_score=score, inspection_threshold=threshold,
                         inspection_steps=sorted(set(int(v) for v in step if v != 0)), inspection_sensors=list(columns))
            values, actual_steps, actual_sensors, _, _ = contribution_matrix(archive)
            entry.update(contribution_matrix=values.reshape(-1).tolist(), contribution_steps=actual_steps,
                         contribution_sensors=actual_sensors)
        except AppScoreUnavailable as exc:
            entry['contribution_note'] = str(exc)

    def payload(self):
        return dict(models=self.models, wafers=self.wafers)
