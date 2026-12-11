"""Train-normal display scaling and model-specific verdicts; archived scores stay intact."""
from __future__ import annotations
import copy
import hashlib
import json
import math
import threading
from pathlib import Path
from .runtime_cache import JsonFileCache, JsonResponseCache

_CONTEXT_CACHE = JsonResponseCache(max_bytes=4*1024*1024, max_entries=128)
_CONTEXT_LOCK = threading.RLock()
_CONTEXT_FLIGHTS = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def validate(contract, input_score):
    if not isinstance(contract, dict):
        raise ValueError('정규화 정보 없음')
    required = {'source': 'train_normal', 'input_score': input_score,
                'clip_below_zero': True, 'clip_above': False}
    for name, expected in required.items():
        value = contract.get(name)
        if value != expected or isinstance(expected, bool) and value is not expected:
            raise ValueError('정규화 계약 오류: ' + name)

    def number(name):
        value = contract.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('정규화 계약 오류: ' + name)
        return float(value)

    method = contract.get('method')
    if method == 'piecewise_median_threshold':
        version = number('version')
        lower, output_lower = number('lower_anchor'), number('output_lower')
        center, center_output = number('center_anchor'), number('center_output')
        anchor, output = number('threshold_anchor'), number('output_threshold')
        lower_den, upper_den = number('lower_denominator'), number('upper_denominator')
        if (version != 2 or contract.get('center_statistic') != 'median'
                or lower != 0 or output_lower != 0 or not 0 < center < anchor
                or center_output != .5 or anchor != 1 or output != 1
                or lower_den <= 0 or upper_den <= 0
                or not math.isclose(lower_den, center-lower, rel_tol=1e-6, abs_tol=1e-8)
                or not math.isclose(upper_den, anchor-center, rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError('정규화 계약 오류: median/anchor/denominator')
        return center, lower_den, upper_den
    if method != 'linear_threshold_anchored':
        raise ValueError('정규화 계약 오류: method')
    lower, anchor, denominator, output = map(number, (
        'lower_anchor', 'threshold_anchor', 'denominator', 'output_threshold'))
    if anchor != 1 or output != 1 or denominator <= 0 or not math.isclose(
            denominator, anchor-lower, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError('정규화 계약 오류: anchor/denominator')
    return lower, denominator


def scale(raw_ratio, contract, input_score):
    anchors = validate(contract, input_score)
    if raw_ratio == math.inf:
        return math.inf
    if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, (float, int)) or not math.isfinite(raw_ratio):
        raise ValueError('정규화 원점수 없음')
    if contract['method'] == 'piecewise_median_threshold':
        center = anchors[0]
        raw = max(0., raw_ratio)
        value = .5 * raw/center if raw <= center else .5 + .5 * (raw-center)/(1-center)
        # Floating-point rounding must never move a score across the decision boundary.
        if raw < 1 and value >= 1:
            value = 1.-2.**-53
        elif raw > 1 and value <= 1:
            value = 1.+2.**-52
    else:
        lower, denominator = anchors
        value = max(0., (raw_ratio-lower)/denominator)
    if not math.isfinite(value):
        raise ValueError('정규화 결과 범위 오류')
    return value


def read(path):
    try:
        raw = Path(path).read_bytes()
        obj = json.loads(raw.decode('utf-8-sig'))
        if not isinstance(obj, dict):
            raise ValueError('JSON object required')
        return {'data': obj, 'digest': hashlib.sha256(raw).hexdigest(), 'reason': ''}
    except FileNotFoundError:
        return {'data': {}, 'digest': 'missing', 'reason': '정규화 정보 없음'}
    except (ValueError, OSError, UnicodeError) as exc:
        return {'data': {}, 'digest': 'invalid', 'reason': '정규화 파일 오류: '+str(exc)}


def _context_uncached(root, kind, threshold_mode=None):
    """Small metadata-only snapshot; no inference and no model or state writes."""
    if root is None:
        return {'reason': '모델 없음', 'digest': 'missing', 'groups': {}}
    root = Path(root)
    if kind == 'cylinder':
        doc = read(root/'golden_meta.json')
        groups = doc['data'].get('models', {})
    else:
        doc = read(root/'score_scaling.json')
        groups = doc['data'].get('groups', {})
    if not isinstance(groups, dict):
        groups = {}
    return {'groups': {str(k): v.get('combined_score_scaling') if isinstance(v, dict) else None
                       for k, v in groups.items()},
            'reason': doc['reason'], 'digest': doc['digest'], 'threshold_mode': threshold_mode}


def context(root, kind, threshold_mode=None):
    """Reuse compact metadata; every lookup still checks external file changes."""
    if root is None:
        return _context_uncached(root, kind, threshold_mode)
    path = Path(root)/('golden_meta.json' if kind == 'cylinder' else 'score_scaling.json')
    try:
        signature = JsonFileCache.signature(path)
        key = (kind, threshold_mode, signature)
        hash(key)
    except (OSError, TypeError):
        return _context_uncached(root, kind, threshold_mode)
    while True:
        with _CONTEXT_LOCK:
            cached = _CONTEXT_CACHE.get(key)
            if cached is not None:
                return cached
            event = _CONTEXT_FLIGHTS.get(key)
            if event is None:
                event = threading.Event()
                _CONTEXT_FLIGHTS[key] = event
                break
        event.wait()
    try:
        result = _context_uncached(root, kind, threshold_mode)
        try:
            if signature == JsonFileCache.signature(path):
                _CONTEXT_CACHE.put(key, result, max_age=3600)
        except OSError:
            pass
        return result
    finally:
        with _CONTEXT_LOCK:
            _CONTEXT_FLIGHTS.pop(key, None)
            event.set()


def model_verdict(name, component, value=None):
    """Cylinder uses its unrounded raw ratio strictly; other models retain >=1."""
    if component.get('available') is False:
        return None
    if name == 'cylinder':
        if component.get('raw_ratio_infinite') is True:
            return 'NG'
        raw = component.get('raw_ratio')
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            return 'NG' if raw > 1 else 'OK'
    # Old records without raw_ratio retain the available threshold-anchored ratio.
    if value is None:
        value = math.inf if component.get('ratio_infinite') else component.get('ratio')
    if value == math.inf:
        return 'NG'
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return 'NG' if (value > 1 if name == 'cylinder' else value >= 1) else 'OK'


def combined_verdict(components, values):
    verdicts = [model_verdict(name, components.get(name) or {}, value) for name, value in values.items()]
    return 'NG' if 'NG' in verdicts else 'OK' if 'OK' in verdicts else None


def normalized_integrated(components):
    valid = {name: math.inf if c.get('normalized_ratio_infinite') else c['normalized_ratio']
             for name, c in components.items() if name in ('tcn', 'step_time', 'cylinder')
             and c.get('available') and c.get('scaling_applied') is True
             and (c.get('normalized_ratio_infinite') or isinstance(c.get('normalized_ratio'), (int, float))
                  and math.isfinite(c['normalized_ratio']))}
    winner = max(valid, key=valid.get) if valid else None
    value = valid[winner] if winner else None
    return {'ratio': None if value == math.inf else value, 'ratio_infinite': value == math.inf,
            'source_model': winner, 'available_models': list(valid),
            'missing_models': {name: c.get('normalization_reason') or c.get('reason') or '정규화 정보 없음'
                               for name, c in components.items()
                               if name in ('tcn', 'step_time', 'cylinder') and name not in valid},
            'score_basis': 'train_normal_normalized', 'verdict': combined_verdict(components, valid)}


def decorate(components, current, result, fresh=False):
    """Return a separate normalized display projection. Saved ratios remain intact."""
    out = copy.deepcopy(components)
    mode = current.get('selection_mode')
    contexts = current.get('normalization', {})
    for kind in ('tcn', 'step_time', 'cylinder'):
        c = out[kind]
        channels = c.get('channel_contributions', []) if kind == 'cylinder' else []
        for channel in channels:
            channel.update(normalized_ratio=None, normalized_ratio_infinite=False)
        if kind == 'tcn' and current.get('tcn_weight_profile') is not None and not fresh:
            saved_profile = c.get('score_sensor_weight_profile') or result.get('score_sensor_weight_profile') or {'digest': 'legacy-unit'}
            if saved_profile.get('digest') != current['tcn_weight_profile'].get('digest'):
                c['current_model_status'] = 'different'
                c['current_model_reason'] = '검사 당시 저장 점수 · 현재 TCN 센서 가중치와 다름'
                c['normalization_reason'] = c['current_model_reason']
                # Keep saved weighted scores and saved scaling; never apply the current profile.
                continue
        # Clear a stale display projection before any compatibility checks.
        c.update(normalized_ratio=None, normalized_ratio_infinite=False, scaling_applied=False,
                 scaling_version=None, scaling_digest=None, normalization_reason='')
        ctx = contexts.get(kind, {})
        try:
            if not c.get('available'):
                raise ValueError(c.get('reason') or '모델 없음')
            if not fresh:
                if kind == 'tcn':
                    valid = bool(c.get('model_identity')) and c['model_identity'] in current.get('model_aliases', [])
                    valid = valid or bool(result.get('model')) and result['model'] in current.get('model_aliases', [])
                else:
                    valid = c.get('current_model_status') == 'current'
                if not valid:
                    raise ValueError(c.get('current_model_reason') or '추론 모델 identity 확인 불가')
                saved_mode = c.get('selection_mode')
                if saved_mode and saved_mode != mode or not saved_mode and mode == 'integrated' and kind != 'tcn':
                    raise ValueError('저장된 통합/챔버별 모델 선택 방식 불일치 또는 확인 불가')
            if ctx.get('reason'):
                raise ValueError(ctx['reason'])
            groups = ctx.get('groups', {})
            if kind == 'tcn':
                recipe = str(result.get('mean_recipe') or result.get('recipe') or '')
                group = recipe if ctx.get('threshold_mode') in ('recipe', 'per_recipe') and recipe in groups else 'all'
            else:
                group = str(c.get('group') or '')
            contract = groups.get(group)
            input_score = 'max_threshold_ratio' if kind == 'cylinder' else 'threshold_ratio'
            if kind == 'cylinder':
                raw = math.inf if c.get('raw_ratio_infinite') else c.get('raw_ratio')
                if raw is None and not components[kind].get('scaling_applied'):
                    raw = math.inf if c.get('ratio_infinite') else c.get('ratio')
                c.setdefault('raw_score', c.get('score', raw))
            else:
                score = c.get('raw_score', c.get('score'))
                threshold = c.get('threshold')
                if not isinstance(score, (int, float)) or not math.isfinite(score) or not isinstance(
                        threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
                    raise ValueError('저장된 원점수 또는 threshold 부족')
                raw = score/threshold
                c['raw_score'] = score
            if raw is None:
                raise ValueError('저장된 raw ratio 부족')
            value = scale(raw, contract, input_score)
            c.update(raw_ratio=None if raw == math.inf else raw, raw_ratio_infinite=raw == math.inf,
                     normalized_ratio=None if value == math.inf else value, normalized_ratio_infinite=value == math.inf,
                     scaling_applied=True, scaling_version=contract.get('version', 'linear-threshold-anchored-v1'),
                     scaling_digest=digest([ctx.get('digest'), group, contract, mode]))
            if fresh:
                c['selection_mode'] = mode
                if kind == 'tcn':
                    c['model_identity'] = current.get('model_identity')
        except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError) as exc:
            c['normalization_reason'] = str(exc)
            # Always store auditable source fields, even when scaling is unavailable.
            c.setdefault('raw_score', c.get('score'))
            c.setdefault('raw_ratio', c.get('ratio'))
            if fresh:
                c['selection_mode'] = mode
                if kind == 'tcn':
                    c['model_identity'] = current.get('model_identity')
        else:
            for channel in channels:
                raw = math.inf if channel.get('raw_ratio_infinite') else channel.get('raw_ratio')
                try:
                    value = scale(raw, contract, input_score)
                except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError):
                    continue
                channel.update(normalized_ratio=None if value == math.inf else value,
                               normalized_ratio_infinite=value == math.inf)
    for name in ('tcn', 'step_time', 'cylinder'):
        component = out[name]
        value = math.inf if component.get('normalized_ratio_infinite') else component.get('normalized_ratio')
        component['verdict'] = model_verdict(name, component, value)
    out['normalized_integrated'] = normalized_integrated(out)
    return out
