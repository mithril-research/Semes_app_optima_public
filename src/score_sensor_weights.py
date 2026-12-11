"""Validated post-reconstruction weighting shared by inference and score exports."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from src import sensor_names as SN

KIND = 'post_reconstruction_sensor_contribution_weights'


def _weight(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError('센서 가중치는 유한한 0 이상 숫자여야 합니다.')
    return float(value)


def _resolved(value, sensors):
    if isinstance(value, dict):
        if set(value) != set(sensors):
            raise ValueError('센서 가중치 이름이 모델 센서와 다릅니다.')
        return [_weight(value[s]) for s in sensors]
    if isinstance(value, list) and len(value) == len(sensors):
        return [_weight(v) for v in value]
    raise ValueError('resolved_sensor_weights 크기/형식 오류')


def profile_from_contract(contract, sensors):
    original = contract
    if isinstance(contract, dict) and contract.get('kind') == KIND:
        contract = SN.normalize(contract)
        contract = dict(contract)
        for field in ('weights', 'resolved_sensor_weights'):
            if isinstance(contract.get(field), dict):
                contract[field] = {SN.name(k): v for k,v in contract[field].items()}
    sensors = list(sensors)
    if len(sensors) != len(set(sensors)):
        raise ValueError('모델 센서가 중복됩니다.')
    if not isinstance(contract, dict) or type(contract.get('version')) is not int or contract['version'] != 1 or contract.get('kind') != KIND:
        raise ValueError('score_sensor_weights.json 지원 계약 오류 (version=1, kind 확인)')
    orders = [contract[k] for k in ('sensors', 'sensor_cols', 'target_sensors', 'target_sensor_cols', 'sensor_order', 'target_sensor_order', 'sensor_names', 'target_sensor_names') if k in contract]
    if not orders or any(order != sensors for order in orders):
        raise ValueError('센서 가중치 대상 센서 목록/순서가 모델과 다릅니다.')
    default = _weight(contract.get('default_weight'))
    weights = contract.get('weights')
    if not isinstance(weights, dict) or set(weights) - set(sensors):
        raise ValueError('센서 가중치 weights 이름/형식 오류')
    explicit = {s: _weight(v) for s, v in weights.items()}
    resolved = _resolved(contract.get('resolved_sensor_weights'), sensors)
    expected = [explicit.get(s, default) for s in sensors]
    if resolved != expected:
        raise ValueError('센서 가중치 weights/resolved_sensor_weights 불일치')
    original_order = next((original[k] for k in ('sensors','sensor_cols','target_sensors','target_sensor_cols','sensor_order','target_sensor_order','sensor_names','target_sensor_names') if k in original), sensors)
    normalized = dict(version=1, kind=KIND, sensors=original_order, weights=resolved)
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return dict(version=1, digest=digest, sensors=sensors, weights=resolved)


def unit_profile(sensors):
    return dict(version=0, digest='legacy-unit', sensors=list(sensors), weights=[1.] * len(sensors))


def load_profile(root, sensors):
    path = Path(root) / 'score_sensor_weights.json'
    if not path.exists():
        return unit_profile(sensors)
    return profile_from_contract(json.loads(path.read_text(encoding='utf-8-sig')), list(sensors))


def apply_weights(level, profile, sensors):
    if not profile or not profile.get('version'):
        return level
    if list(sensors) != profile['sensors']:
        raise ValueError('센서 가중치 적용 순서 불일치')
    with np.errstate(over='raise', invalid='raise'):
        try:
            weighted = np.asarray(level) * np.asarray(profile['weights'])
        except FloatingPointError as exc:
            raise ValueError('센서 가중 점수 범위 초과') from exc
    if not np.isfinite(weighted).all():
        raise ValueError('센서 가중 점수에 무한대/결측값이 있습니다.')
    return weighted


def aggregate_level(level, cfg, valid_count=None, score_norm=None):
    """The input is already weighted. Select top-k only after weighting."""
    level = np.maximum(0., np.nan_to_num(np.asarray(level, dtype=np.float64), nan=0., posinf=0., neginf=0.))
    if not level.size:
        return 0.
    # Old artifacts have no enabled aggregation contract and retain the exact sum.
    if getattr(cfg, 'score_agg_enabled', False):
        mode = getattr(cfg, 'resid_agg', 'sum')
        if mode == 'p99':
            per = np.percentile(level, 99., axis=0)
        elif mode == 'max':
            per = level.max(axis=0)
        elif mode == 'mean':
            per = level.mean(axis=0)
        elif mode == 'sum':
            per = level.sum(axis=0)
        else:
            raise ValueError('지원하지 않는 TCN 센서 집계 방식')
        topk = int(getattr(cfg, 'wafer_topk', 0) or 0)
        if 0 < topk < len(per):
            per = np.sort(per)[-topk:]
        mode = getattr(cfg, 'wafer_agg', 'sum')
        if mode in ('mean', 'topk_mean'):
            score = float(per.mean())
        elif mode == 'max':
            score = float(per.max())
        elif mode == 'sum':
            score = float(per.sum())
        else:
            raise ValueError('지원하지 않는 TCN 웨이퍼 집계 방식')
    else:
        score = float(level.sum())
    norm = score_norm in ('time', 'final') if score_norm is not None else bool(getattr(cfg, 'score_time_avg', False) or getattr(cfg, 'score_final_avg', False))
    return score / max(1, int(valid_count if valid_count is not None else len(level))) if norm else score


def validate_source_profile(source, profile):
    """Never recalibrate a stored level using another profile's training reference."""
    source = source or {}
    stored = source.get('score_sensor_weight_profile')
    if stored is None:
        if profile.get('version'):
            raise ValueError('검사 당시 센서 가중치와 현재 모델 불일치 · 상세 기준 재현 불가 · 재추론 필요')
    elif (stored.get('digest') != profile['digest'] or stored.get('version') != profile['version']
          or stored.get('sensors') != profile['sensors'] or stored.get('weights') != profile['weights']):
        raise ValueError('검사 당시 센서 가중치와 현재 모델 불일치 · 재추론 필요')
    return source.get('level_sensor_weighting', 'raw')
