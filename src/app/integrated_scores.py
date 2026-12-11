"""TCN + StepTime IsolationForest + chamber-specific Golden ONNX inference.

Missing/incompatible components are unavailable, never synthesized. Original TCN
fields remain untouched. Artifact folders are versioned as a whole.
"""
from __future__ import annotations
import hashlib
import copy
import json
import math
import os
import re
import stat as statmod
import threading
import zipfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
import numpy as np
from src import sensor_names as SN
from .auxiliary import golden_data as gd, golden_scoring as gs, step_data as sd
from .auxiliary.artifact_paths import artifact_file
from . import score_scaling as SS

_LOCK = threading.RLock()
_CACHE = {}
_REPORTED = set()
VERSION_SCHEME = "portable-v2"
CYLINDER_RATIO_CONTRACT = "train-normal-scaling-v2-zero-threshold"



def report_unavailable(kind, reason):
    key = (kind, str(reason))
    with _LOCK:
        if key in _REPORTED:
            return
        if len(_REPORTED) >= 256:
            _REPORTED.clear()
        _REPORTED.add(key)
    print("[보조모델 미적용] %s: %s" % key)


def unavailable(reason):
    return {"available": False, "ratio": None, "reason": str(reason)}


def ratio(score, threshold):
    score, threshold = float(score), float(threshold)
    if not np.isfinite(score) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("유효한 양수 임계값이 필요합니다")
    return score / threshold


def safe_ratio(value):
    infinite = bool(np.isposinf(value))
    return {"ratio": None if infinite else float(value), "ratio_infinite": infinite,
            "threshold_zero_exceeded": infinite}


def combine(tcn, step_time, cylinder):
    components = {"tcn": tcn, "step_time": step_time, "cylinder": cylinder}
    valid = {k: float(v["ratio"]) for k, v in components.items()
             if v.get("available") and v.get("ratio") is not None and np.isfinite(v["ratio"])}
    if cylinder.get("available") and cylinder.get("ratio_infinite"):
        valid["cylinder"] = float("inf")
    winner = max(valid, key=valid.get) if valid else None
    components = {name: dict(c, verdict=SS.model_verdict(name, c, valid.get(name))) for name, c in components.items()}
    return dict(components, integrated={
        **(safe_ratio(valid[winner]) if winner else {"ratio": None}), "source_model": winner,
        "verdict": SS.combined_verdict(components, valid),
        "available_models": list(valid),
        "missing_models": {k: v.get("reason") or "점수 없음" for k, v in components.items() if k not in valid}})


def tcn_component(result):
    try:
        # ratio_thr already includes recipe multipliers/wafer overrides.
        value = result.get("ratio_thr")
        if value is None:
            value = ratio(result["score_raw"], result["threshold_raw"])
        if not np.isfinite(float(value)):
            raise ValueError("TCN 점수 없음")
        return {"available": True, "reason": "", "score": result.get("score_raw"),
                "threshold": result.get("threshold_raw"), "ratio": float(value),
                "score_sensor_weight_profile": result.get("score_sensor_weight_profile")}
    except (ValueError, TypeError, KeyError) as exc:
        return unavailable(exc)


def artifact_directory(base, filename):
    """Metadata location defines the artifact root, not a literal folder name."""
    base = Path(base)
    if (base / filename).is_file():
        return base
    # One optional packaging directory; never search other DSV siblings.
    if base.is_dir():
        matches = sorted(p.parent for p in base.glob("*/" + filename) if p.is_file())
        if len(matches) == 1:
            return matches[0]
    return base



def default_aux_parent(root, folder):
    """Source: src/보조모델 first, repository-level copy second. Exe: beside exe."""
    base = Path(root).resolve() / "보조모델" / folder
    copied = Path(root).resolve().parent / "보조모델" / folder
    return base if base.exists() or not copied.exists() else copied


def paths(root, config, chamber):
    root = Path(root)
    chamber = str(chamber or "").upper()
    if config.get("_auxiliary_mode") != "integrated" and chamber not in {"DSV%d" % i for i in range(1, 7)}:
        return None, None
    def resolve(value):
        p = Path(str(value).replace("\\", "/"))
        return p if p.is_absolute() else root / p
    found = []
    for kind, folder, filename, env in (
        ("step_time", "스텝시간", "step_time_meta.json", "IO_STEP_TIME_ARTIFACTS_ROOT"),
        ("cylinder", "실린더", "golden_meta.json", "IO_CYLINDER_ARTIFACTS_ROOT"),
    ):
        parent = config.get(kind + "_artifacts_root") or os.getenv(env) or str(default_aux_parent(root, folder))
        if config.get("_auxiliary_mode") == "integrated":
            directory = resolve(parent)
            # Shared packages live directly in 스텝시간/실린더. Keep the old
            # packaging subfolder compatible without searching DSV siblings.
            legacy = directory / "통합모델"
            if not (directory / filename).is_file() and (legacy / filename).is_file():
                directory = legacy
            found.append(directory)
        else:
            value = (config.get(kind + "_by_chamber") or {}).get(chamber) or str(Path(parent) / chamber)
            found.append(resolve(value) if config.get("_auxiliary_mode") == "per_chamber" else artifact_directory(resolve(value), filename))
    return tuple(found)



def cylinder_candidates(root, config, chamber):
    """Ordered whole packages; shared root must never resolve to another DSV."""
    if config.get("_auxiliary_mode") in ("integrated", "per_chamber"):
        directory = paths(root, config, chamber)[1]
        return [directory] if directory is not None else []
    chamber = str(chamber or "").upper()
    if chamber not in {"DSV%d" % i for i in range(1, 7)}:
        return []
    root = Path(root)
    def resolve(value):
        p = Path(str(value).replace("\\", "/"))
        return p if p.is_absolute() else root / p
    parent = resolve(config.get("cylinder_artifacts_root") or
                     os.getenv("IO_CYLINDER_ARTIFACTS_ROOT") or str(default_aux_parent(root, "실린더")))
    explicit = (config.get("cylinder_by_chamber") or {}).get(chamber)
    candidates = []
    for base in ([resolve(explicit)] if explicit else []) + [parent / chamber]:
        candidate = artifact_directory(base, "golden_meta.json")
        if candidate not in candidates:
            candidates.append(candidate)
    # Deliberately no artifact_directory(parent): a sole DSV child is NOT shared.
    if parent not in candidates:
        candidates.append(parent)
    return candidates


def cylinder_sample(meta, sample):
    result = SimpleNamespace(**vars(sample))
    if getattr(result, "path", None):
        result.equipment = gd.infer_equipment(result.path, meta.get("equipment_regex"))
        result.chamber = gd.infer_chamber(result.path, meta.get("chamber_regex") or r"PMCUNIT\d+")
    return result


def cylinder_package(candidates, sample):
    failures = []
    for directory in candidates:
        try:
            bundle = load_artifacts(directory, "cylinder")
            key = group_key(bundle["meta"], cylinder_sample(bundle["meta"], sample))
            info = bundle["meta"]["models"][key]
            manifest = json.loads((directory / "onnx_manifest.json").read_text(encoding="utf-8-sig"))["models"][key]
            # Do not combine files from separate releases, even through ../ paths.
            for name in (info["stats_path"], manifest["onnx_path"]):
                path = artifact_file(directory, name)
                path.relative_to(directory.resolve())
                if not path.is_file():
                    raise ValueError("필수 파일 없음: " + str(path))
            return directory
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            failures.append(str(directory) + ": " + str(exc))
    raise ValueError("완전한 실린더 모델 세트 없음 · " + " / ".join(failures))


def component_version(root, kind):
    digest = artifact_digest(root)
    return digest + ":" + CYLINDER_RATIO_CONTRACT if kind == "cylinder" else digest


def cylinder_routing_version(candidates):
    # Include ordered search locations: adding/removing a higher priority package
    # must invalidate old shared-model scores, even with unchanged shared files.
    signature = [("priority-%d" % i, component_version(p, "cylinder")) for i, p in enumerate(candidates)]
    return VERSION_SCHEME + ":" + hashlib.sha256(json.dumps(signature).encode()).hexdigest() + ":" + CYLINDER_RATIO_CONTRACT


def scale_cylinder_ratio(raw_ratio, info):
    if "combined_score_scaling" not in info:
        return raw_ratio, False
    return SS.scale(raw_ratio, info['combined_score_scaling'], 'max_threshold_ratio'), True


def _display_metadata(name):
    """Only display/audit fields; deployed thresholds and model arrays stay hashed."""
    return (name in ('combined_score_scaling', 'threshold_method', 'threshold_sigma')
            or name.startswith('combined_score_scaling_')
            or ('_'+name).endswith(('_threshold_method', '_threshold_sigma', '_threshold_candidates'))
            or name.startswith('train_') and name.endswith('_threshold_ratios')
            or ('_'+name).endswith(('_threshold_conformal', '_threshold_robust_sigma',
                              '_threshold_robust_median', '_threshold_robust_mad',
                              '_threshold_median', '_threshold_mad', '_robust_median', '_robust_mad')))


def _inference_json(value, legacy=False):
    if isinstance(value, dict):
        return {k: _inference_json(v, legacy) for k, v in value.items()
                if (k != 'combined_score_scaling' if legacy else not _display_metadata(k))}
    if isinstance(value, list):
        return [_inference_json(v, legacy) for v in value]
    return value


def _hash_inference_npz(hasher, path):
    # Hash original NPY payloads, never load object arrays or include ZIP timestamps.
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        hasher.update(path.read_bytes())
        return
    with archive:
        hasher.update(b'npz-inference-arrays-v1:')
        for entry in sorted(archive.infolist(), key=lambda item: item.filename):
            name = entry.filename
            key = name[:-4] if name.endswith('.npy') else name
            if _display_metadata(key):
                continue
            hasher.update(json.dumps([name, entry.file_size], separators=(',', ':')).encode())
            with archive.open(entry) as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    hasher.update(block)


def _artifact_files(root):
    files, metadata = [], {}
    for path in root.rglob('*'):
        if path.name.lower() == 'score_scaling.json' or path.suffix.lower() not in ('.json', '.npz', '.joblib', '.onnx'):
            continue
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if not statmod.S_ISREG(info.st_mode):
            continue
        files.append(path)
        metadata[path] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)
    return files, metadata


def _aligned_artifact_hashes(files):
    """Share disk reads when all historical hash variants use the same file order."""
    hashes = {kind: hashlib.sha256() for kind in ('canonical', 'canonical_v2', 'posix', 'windows')}
    # The caller supplies the package-relative names to preserve nested layouts.
    for path, name in files:
        for kind, hasher in hashes.items():
            hasher.update((name.replace('/', '\\') if kind == 'windows' else name).encode())
        if path.suffix.lower() == '.json':
            raw = path.read_bytes()
            canonical = legacy = raw
            try:
                value = json.loads(raw.decode('utf-8-sig'))
                clean = _inference_json(value)
                canonical = json.dumps(clean, sort_keys=True, separators=(',', ':')).encode()
                clean_legacy = _inference_json(value, legacy=True)
                if clean_legacy != value or path.name == 'golden_meta.json':
                    legacy = json.dumps(clean_legacy, sort_keys=True, separators=(',', ':')).encode()
            except (ValueError, UnicodeError):
                pass
            hashes['canonical'].update(canonical); hashes['canonical_v2'].update(legacy)
            hashes['posix'].update(raw); hashes['windows'].update(raw)
        else:
            kinds = ('canonical_v2', 'posix', 'windows') if path.suffix.lower() == '.npz' else tuple(hashes)
            if path.suffix.lower() == '.npz':
                _hash_inference_npz(hashes['canonical'], path)
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    for kind in kinds:
                        hashes[kind].update(block)
    return {kind: hasher.hexdigest() for kind, hasher in hashes.items()}


def artifact_digests(root):
    """Canonical POSIX version and exact legacy Linux/Windows hash variants."""
    if root is None or not root.is_dir():
        return {"canonical": "missing", "posix": "missing", "windows": "missing"}
    files, metadata = _artifact_files(root)
    canonical = sorted(files, key=lambda p: p.relative_to(root).as_posix())
    signature = tuple((p.relative_to(root).as_posix(), *metadata[p]) for p in canonical)
    cache_key = ("portable-digests", str(root))
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached and cached[0] == signature:
            return cached[1]
    result = {}
    orders = {"canonical": canonical, "canonical_v2": canonical, "posix": sorted(files, key=lambda p: p.relative_to(root).parts),
              "windows": sorted(files, key=lambda p: PureWindowsPath(p.relative_to(root).as_posix()))}
    if all(ordered == canonical for ordered in orders.values()):
        result = _aligned_artifact_hashes([(p, p.relative_to(root).as_posix()) for p in canonical])
        with _LOCK:
            _CACHE[cache_key] = (signature, result)
        return result
    for kind, ordered in orders.items():
        h = hashlib.sha256()
        for p in ordered:
            name = p.relative_to(root).as_posix()
            if kind == "windows":
                name = name.replace("/", "\\")
            h.update(name.encode())
            if kind in ("canonical", "canonical_v2") and p.suffix.lower() == ".json":
                raw = p.read_bytes()
                try:
                    value = json.loads(raw.decode('utf-8-sig'))
                    clean = _inference_json(value, legacy=kind == 'canonical_v2')
                    if kind == "canonical" or clean != value or p.name == "golden_meta.json":
                        raw = json.dumps(clean, sort_keys=True, separators=(',', ':')).encode()
                except (ValueError, UnicodeError):
                    pass
                h.update(raw)
            elif kind == 'canonical' and p.suffix.lower() == '.npz':
                _hash_inference_npz(h, p)
            else:
                with p.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
        result[kind] = h.hexdigest()
    with _LOCK:
        _CACHE[cache_key] = (signature, result)
    return result


def artifact_digest(root):
    return artifact_digests(root)["canonical"]


def inference_digest(root):
    if root is None or not Path(root).is_dir():
        return "missing"
    root = Path(root)
    files, metadata = _artifact_files(root)
    files.sort()
    signature = tuple((p.relative_to(root).as_posix(), *metadata[p]) for p in files)
    cache_key = ('inference-only', str(root))
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached and cached[0] == signature:
            return cached[1]
    h = hashlib.sha256(b'inference-content-v1:')
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        if p.suffix.lower() == '.json':
            try:
                h.update(json.dumps(_inference_json(json.loads(p.read_text(encoding='utf-8-sig'))), sort_keys=True,
                                    separators=(',', ':')).encode())
            except (ValueError, UnicodeError):
                h.update(p.read_bytes())
        elif p.suffix.lower() == '.npz':
            _hash_inference_npz(h, p)
        else:
            with p.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    h.update(block)
    with _LOCK:
        _CACHE[cache_key] = (signature, h.hexdigest())
    return h.hexdigest()


def load_artifacts(root, kind):
    filename = "step_time_meta.json" if kind == "step_time" else "golden_meta.json"
    if root is None or not (root / filename).is_file():
        raise ValueError(("스텝 시간" if kind == "step_time" else "실린더") + " 모델 없음: " + (str(root / filename) if root is not None else "DSV 챔버 미확인"))
    digest = artifact_digest(root)
    display_digest = SS.context(root, kind)['digest'] if kind == 'cylinder' else ''
    key = (kind, str(root), digest + ':' + display_digest + ':' + SN.mapping_signature())
    with _LOCK:
        if key not in _CACHE:
            meta = SN.normalize(json.loads((root / filename).read_text(encoding="utf-8-sig")))
            _CACHE[key] = {"meta": meta, "groups": {}, "digest": digest}
            stale = [k for k in _CACHE if len(k) == 3 and k[:2] == key[:2] and k != key]
            for old in stale:
                del _CACHE[old]
        return _CACHE[key]


def group_key(meta, sample):
    group = meta.get("group_by")
    if not group:
        key = "equipment" if meta.get("scope") == "equipment" else sample.chamber
    elif group == "all":
        key = "all"
    else:
        names = {"equipment": ["equipment"], "chamber": ["chamber"], "recipe": ["recipe"],
                 "equipment_recipe": ["equipment", "recipe"], "chamber_recipe": ["chamber", "recipe"],
                 "equipment_chamber_recipe": ["equipment", "chamber", "recipe"]}[group]
        key = "__".join(name + "-" + (re.sub(r"[^0-9A-Za-z_.-]+", "-", str(getattr(sample, name))).strip("-") or "unknown") for name in names)
    if key not in meta["models"]:
        raise ValueError("일치하는 모델 그룹 없음: " + key + " · 모델 그룹 예: " + ", ".join(list(meta["models"])[:5]))
    return key


def step_time_score(root, sample):
    bundle = load_artifacts(root, "step_time")
    meta = bundle["meta"]
    sample = SimpleNamespace(**vars(sample))
    if getattr(sample, "path", None):
        sample.equipment = sd.infer_equipment(sample.path, meta.get("equipment_regex"))
        sample.chamber = sd.infer_chamber(sample.path, meta.get("chamber_regex") or r"PMCUNIT\d+")
    key = group_key(meta, sample)
    info = meta["models"][key]
    unit = info.get("analysis_unit", meta.get("analysis_unit", "process_step"))
    stage_steps, stage_source = {}, None
    if unit == "process_stage":
        durations, stage_steps, stage_source = sd.extract_process_stage_durations(
            sample.frame, definition=info.get("process_stage_definition", meta.get("process_stage_definition")))
        steps = info.get("model_stages", meta.get("model_stages", info.get("stages", sd.PROCESS_STAGE_KEYS)))
        if not isinstance(steps, (list, tuple)) or not steps or any(not isinstance(v, str) or v not in sd.PROCESS_STAGE_KEYS for v in steps) or len(set(steps)) != len(steps):
            raise ValueError("공정 단계 모델의 단계 구성 오류: 중복 없는 비어 있지 않은 단계 목록이 필요합니다.")
        steps = list(steps)
    elif unit == "process_step":
        durations, _ = sd.extract_step_durations(sample.frame)
        steps = [int(v) for v in info["steps"]]
        if set(steps) != set(durations):
            raise ValueError("스텝 구성 불일치: 누락=%s 추가=%s" % (sorted(set(steps)-set(durations)), sorted(set(durations)-set(steps))))
    else:
        raise ValueError("지원하지 않는 StepTime 분석 단위: " + str(unit))
    with _LOCK:
        if key not in bundle["groups"]:
            import joblib
            import warnings
            from sklearn.exceptions import InconsistentVersionWarning
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                model = joblib.load(artifact_file(root, info["model_path"]))
            with np.load(artifact_file(root, info["stats_path"]), allow_pickle=False) as z:
                stats = {k: z[k] for k in z.files}
            bundle["groups"][key] = (model, stats)
        model, stats = bundle["groups"][key]
    x = np.asarray([[durations[k] for k in steps]], dtype=np.float32)
    score = float(-model.score_samples(x)[0])
    threshold = float(info["threshold"])
    total_ratio = ratio(score, threshold)
    median = np.asarray(stats["normal_median"], dtype=np.float32)
    scale = np.asarray(stats["normal_scale"], dtype=np.float32)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(median)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("정상 시간 scale 오류")
    if any(np.asarray(stats[name]).shape != (len(steps),) for name in ("normal_median", "normal_scale", "normal_q25", "normal_q75")):
        raise ValueError("정상 시간 통계 차원 불일치")
    counter = np.repeat(x, len(steps), axis=0)
    counter[np.arange(len(steps)), np.arange(len(steps))] = median
    contribution = score + model.score_samples(counter)
    details = []
    for i, step in enumerate(steps):
        dev = float(abs(x[0, i]-median[i])/scale[i])
        details.append({"step": step, "actual": float(x[0, i]), "median": float(median[i]),
                        "q25": float(stats["normal_q25"][i]), "q75": float(stats["normal_q75"][i]),
                        "robust_deviation": dev, "contribution": float(contribution[i]),
                        "ratio": dev, "label": "ProcessStep %s 소요시간" % step})
    result_details = {"step_details": details}
    if unit == "process_stage":
        for detail, stage in zip(details, steps):
            detail.pop("step")
            included = stage_steps[stage]
            detail.update(stage=stage, key=stage, label=sd.PROCESS_STAGE_LABELS[stage], steps=included,
                          start_step=included[0] if included else None, end_step=included[-1] if included else None)
        result_details = dict(stage_details=details, model_stages=steps, stage_definition_version=2, stage_source=stage_source)
    return {"available": True, "reason": "", "analysis_unit": unit, "score": score, "anomaly_score": score, "threshold": threshold, "ratio": total_ratio,
            **result_details, "raw_score": score, "raw_ratio": total_ratio, "inference_digest": inference_digest(root), "artifact_digest": bundle["digest"], "version_scheme": VERSION_SCHEME, "group": key}



def cylinder_ratio(score, threshold, group, kind, step=None, sensor=None):
    try:
        score, threshold = float(score), float(threshold)
        if not np.isfinite(score) or not np.isfinite(threshold) or threshold < 0:
            raise ValueError("유한 점수와 0 이상 임계값이 필요합니다")
        if threshold == 0:
            return float("inf") if score > 0 else 0.0
        value = score / threshold
        if not np.isfinite(value):
            raise ValueError("점수 비율 범위 초과")
        return value
    except (ValueError, TypeError, OverflowError) as exc:
        where = "실린더 그룹 %s · %s · %s" % (group, kind, "전체" if step is None else "셀")
        if step is not None:
            where += " · 스텝 %s · 센서 %s" % (step, sensor)
        raise ValueError("%s (score=%s, threshold=%s): %s" % (where, score, threshold, exc)) from exc


def cylinder_channel_contributions(matrices, thresholds, features, steps, group):
    """Sensor maxima use the same component thresholds as the wafer score."""
    channels = []
    for index, sensor in enumerate(features):
        peak_ratio, peak_step, peak_kind = -math.inf, None, None
        for kind, matrix in matrices.items():
            position = int(np.argmax(matrix[:, index]))
            value = cylinder_ratio(matrix[position, index], thresholds[kind], group, kind)
            if value > peak_ratio:
                peak_ratio, peak_step, peak_kind = value, steps[position], kind
        channels.append(dict(sensor=sensor, step=int(peak_step), component=peak_kind,
                             raw_ratio=None if peak_ratio == math.inf else peak_ratio,
                             raw_ratio_infinite=peak_ratio == math.inf))
    return channels


def cylinder_score(root, sample):
    bundle = load_artifacts(root, "cylinder")
    meta = bundle["meta"]
    if meta.get("feature_profile", "cylinder") != "cylinder":
        raise ValueError("실린더 전용 artifact가 아닙니다")
    sample = cylinder_sample(meta, sample)
    key = group_key(meta, sample)
    info = meta["models"][key]
    spike_min = float(info.get("spike_min_raw_deviation", 0.0))
    if not np.isfinite(spike_min) or spike_min < 0:
        raise ValueError("실린더 spike_min_raw_deviation은 유한한 0 이상 값이어야 합니다")
    manifest = json.loads((root / "onnx_manifest.json").read_text(encoding="utf-8-sig"))["models"][key]
    if manifest.get("platform_score_output") != "golden":
        raise ValueError("ONNX golden 출력 계약 없음")
    with _LOCK:
        if key not in bundle["groups"]:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(artifact_file(root, manifest["onnx_path"])), sess_options=options, providers=["CPUExecutionProvider"])
            with np.load(artifact_file(root, info["stats_path"]), allow_pickle=False) as z:
                stats = {k: z[k] for k in z.files}
            bundle["groups"][key] = (session, stats)
        session, stats = bundle["groups"][key]
    features = list(meta["feature_names"])
    base_features = gd.feature_names(False, "cylinder")
    if not features or len(set(features)) != len(features) or any(name not in base_features for name in features):
        raise ValueError("실린더 artifact feature 데이터 없음: " + str(features))
    feature_order = [base_features.index(name) for name in features]
    lengths = {int(k): int(v) for k, v in info["step_lengths"].items()}
    actual_steps = {int(v) for v in sample.frame.ProcessStep if int(v) > 0}
    expected_steps = set(lengths)
    if 0 in lengths or expected_steps != actual_steps:
        raise ValueError("실린더 모델 스텝 구성 불일치 · 그룹 %s · 모델 스텝 %s · 로그 스텝 %s · 누락 %s · 추가 %s%s" % (
            key, sorted(expected_steps), sorted(actual_steps),
            sorted(expected_steps-actual_steps), sorted(actual_steps-expected_steps),
            " · 모델 설정에 스텝 0 포함" if 0 in lengths else ""))
    std = gd.Standardizer.from_json(info["standardizer"])
    raw = gd.align_sample(sample, lengths, False, "cylinder")[:, feature_order]
    x = std.transform(raw).astype(np.float32)
    golden = session.run(["golden"], {manifest.get("input_name", "x"): x[None]})[0][0]
    if golden.shape != x.shape or not np.all(np.isfinite(golden)):
        raise ValueError("ONNX golden 출력 오류")
    offsets = info["step_offsets"]
    steps = sorted(offsets, key=int)
    mode = info.get("cylinder_score_mode", "legacy")
    original, original_steps = gd.original_feature_sequence(sample, False, "cylinder")
    original = original[:, feature_order]
    if "model_golden_scaled" in stats and not np.allclose(golden, stats["model_golden_scaled"], rtol=1e-6, atol=1e-6):
        raise ValueError("ONNX와 stats의 고정 golden 불일치: artifact 폴더를 함께 교체하세요")
    golden_raw = np.asarray(stats.get("model_golden_raw", std.inverse(golden)), dtype=np.float32)
    offset_matrix = None
    duration = None
    if mode in ("offset_aware_mad", "duration_aware_offset_mad", "duration_classified_offset_mad"):
        center = np.asarray(stats["detrended_residual_center_raw"], dtype=np.float32)
        scale = np.asarray(stats["detrended_residual_scale_raw"], dtype=np.float32)
        normal_offsets = np.asarray(stats["normal_offset_center_raw"], dtype=np.float32)
        if mode.startswith("duration_"):
            duration = gs.duration_aware_step_offsets(original, original_steps, gd.parse_timestamp(sample.frame),
                        offsets, golden_raw, normal_offsets, center, scale, float(info.get("spike_max_seconds", 1.0)))
        if mode == "duration_aware_offset_mad":
            sample_offsets = duration.offsets
            corrected = gs.remove_known_step_offsets(raw-golden_raw, offsets, sample_offsets)
        else:
            corrected, sample_offsets = gs.remove_step_median_offsets(raw-golden_raw, offsets)
        cell = np.abs((corrected-center)/scale)
        offset_matrix = np.abs((duration.offsets if mode == "duration_classified_offset_mad" else sample_offsets)-normal_offsets).astype(np.float32)
    elif mode == "legacy":
        cell = np.abs(x-golden)/np.maximum(np.asarray(stats["error_p95"], dtype=np.float32), 1e-6)
    else:
        raise ValueError("지원하지 않는 실린더 점수 모드: " + mode)
    matrices = {"shape": gs.robust_step_feature_scores(cell, offsets, float(info.get("step_top_fraction", .05)))}
    thresholds = {"shape": info["threshold"]}
    if offset_matrix is not None:
        matrices["offset"], thresholds["offset"] = offset_matrix, info["offset_threshold"]
    spike = None
    topk = int(info.get("spike_topk", 0))
    if topk > 0 and "spike_threshold" in info:
        if mode == "legacy":
            spike = gs.original_grid_spike_scores(std.transform(original), original_steps, offsets, golden, stats["error_p95"], topk, min_raw_deviation=spike_min)
        else:
            kwargs = dict(residual_center=center, min_raw_deviation=spike_min)
            if mode.startswith("duration_"):
                kwargs.update(baseline_offsets=duration.offsets, transient_mask=duration.transient_mask,
                              event_durations_seconds=duration.event_durations_seconds)
            else:
                kwargs["remove_step_offset"] = True
            spike = gs.original_grid_spike_scores(original, original_steps, offsets, golden_raw, scale, topk, **kwargs)
            if mode == "duration_classified_offset_mad":
                baseline = gs.original_grid_spike_scores(original, original_steps, offsets, golden_raw, scale, topk,
                           residual_center=center, remove_step_offset=True, min_raw_deviation=spike_min)
                spike = gs.merge_spike_scores(baseline, spike)
        matrices["spike"], thresholds["spike"] = spike.matrix, info["spike_threshold"]
    ratios = {name: cylinder_ratio(float(matrix.max()), thresholds[name], key, name) for name, matrix in matrices.items()}
    channels = cylinder_channel_contributions(matrices, thresholds, features, steps, key)
    details = []
    labels = features
    for i, step in enumerate(steps):
        a, b = map(int, offsets[step])
        for j, name in enumerate(features):
            cell_ratios = {}
            for kind, matrix in matrices.items():
                tk = {"shape": "step_feature_thresholds", "spike": "spike_step_feature_thresholds", "offset": "offset_step_feature_thresholds"}[kind]
                if tk not in stats:
                    raise ValueError("셀 임계값 누락: " + tk)
                cell_ratios[kind] = cylinder_ratio(matrix[i, j], stats[tk][i, j], key, tk, step, labels[j]+" ("+name+")")
            details.append({"step": int(step), "sensor": name, "label": name+" / ProcessStep "+step,
                            **safe_ratio(max(cell_ratios.values())),
                            "ratios": {k: safe_ratio(v)["ratio"] for k, v in cell_ratios.items()},
                            "ratio_states": {k: safe_ratio(v) for k, v in cell_ratios.items()},
                            "raw": raw[a:b, j].tolist(), "golden": golden_raw[a:b, j].tolist(),
                            **({"spike_peak_raw_deviation": float(spike.peak_raw_deviations[i, j]),
                                "spike_peak_cell_score": float(spike.peak_cell_scores[i, j]),
                                "spike_peak_original_index": int(spike.peak_original_indices[i, j])} if spike is not None else {})})
    raw_ratio = max(ratios.values())
    scaling_error = ''
    contract = info.get('combined_score_scaling')
    try:
        scaled_ratio, applied = scale_cylinder_ratio(raw_ratio, info)
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError) as exc:
        scaling_error = str(exc)
        # An invalid display contract must never make raw inference unavailable.
        scaled_ratio, applied = raw_ratio, False
    for channel in channels:
        value = math.inf if channel['raw_ratio_infinite'] else channel['raw_ratio']
        normalized = scale_cylinder_ratio(value, info)[0] if applied else None
        channel.update(normalized_ratio=None if normalized == math.inf else normalized,
                       normalized_ratio_infinite=normalized == math.inf)
    return dict(available=True, reason="", **safe_ratio(scaled_ratio),
                raw_ratio=safe_ratio(raw_ratio)["ratio"], raw_ratio_infinite=bool(np.isposinf(raw_ratio)),
                ratio_states={k: safe_ratio(v) for k, v in ratios.items()},
                scaling_applied=applied, scaling_version=contract.get('version') if applied else None,
                scaling_digest=SS.digest(contract) if applied else None, normalization_reason=scaling_error,
                normalized_ratio=safe_ratio(scaled_ratio)['ratio'] if applied else None,
                normalized_ratio_infinite=bool(applied and np.isposinf(scaled_ratio)),
                **{k+"_ratio": safe_ratio(v)["ratio"] for k, v in ratios.items()}, step_sensor_details=details,
                feature_names=features, channel_contributions=channels,
                spike_min_raw_deviation=spike_min, raw_score=safe_ratio(raw_ratio)["ratio"], threshold=1.0,
                inference_digest=inference_digest(root), artifact_digest=component_version(root, "cylinder"), version_scheme=VERSION_SCHEME, group=key)


def inspect_many(sources, results, root, config, checkpoint=None):
    """Share each parsed raw frame; PV predicts once per chamber/group/event batch."""
    from .auxiliary.step_pv_explainer import explain_batch
    if len(sources) != len(results):
        raise ValueError("source/result count mismatch")
    outputs, pv_groups, routing_versions = [], {}, {}
    current_versions = status_versions(root, config)
    for source, result in zip(sources, results):
        if checkpoint:
            checkpoint()
        chamber = str(result.get("chamber") or "").upper()
        step_root, cylinder_root = paths(root, config, chamber)
        values, sample = {}, None
        for kind, directory, fn in (("step_time", step_root, step_time_score), ("cylinder", cylinder_root, cylinder_score)):
            try:
                if config.get('_auxiliary_mode') in ('integrated', 'per_chamber'):
                    filename = 'step_time_meta.json' if kind == 'step_time' else 'golden_meta.json'
                    if directory is None or not (directory/filename).is_file():
                        title = 'StepTime' if kind == 'step_time' else '실린더'
                        raise ValueError(title+' 모델 없음' if config['_auxiliary_mode']=='integrated' else chamber+' '+title+' 모델 없음')
                if kind == "step_time":
                    bundle = load_artifacts(directory, kind)
                if sample is None:
                    if source is None:
                        raise ValueError("원본 파일 없음")
                    path = Path(source)
                    use_stages = kind == "step_time" and (bundle["meta"].get("analysis_unit") == "process_stage" or any(
                        g.get("analysis_unit") == "process_stage" for g in bundle["meta"].get("models", {}).values()))
                    frame = sd.read_process_file(path, analysis_unit="process_stage") if use_stages else sd.read_process_file(path)
                    sample = SimpleNamespace(path=path, frame=frame, equipment=sd.infer_equipment(path),
                              chamber=sd.infer_chamber(path), recipe=sd.infer_recipe(path, frame))
                if kind == "cylinder":
                    candidates = cylinder_candidates(root, config, chamber)
                    directory = cylinder_package(candidates, sample)
                values[kind] = fn(directory, sample)
                if kind == "cylinder":
                    if chamber not in routing_versions:
                        routing_versions[chamber] = cylinder_routing_version(candidates)
                    values[kind]["routing_version"] = routing_versions[chamber]
                if kind == "step_time" and values[kind].get("analysis_unit") != "process_stage":
                    pv_key = (chamber, str(directory), bundle["digest"], values[kind]["group"])
                    pv_groups.setdefault(pv_key, {"bundle": bundle, "rows": []})["rows"].append((sample, values[kind]))
            except Exception as exc:
                values[kind] = unavailable(("%s " % chamber) + str(exc))
                report_unavailable(kind, "%s: %s" % (chamber, exc))
        combined = combine(tcn_component(result), values["step_time"], values["cylinder"])
        outputs.append(combined)
    for (_, directory, _, group), entry in pv_groups.items():
        if checkpoint:
            checkpoint()
        explain_batch(Path(directory), group, entry["rows"], entry["bundle"], _LOCK, checkpoint)
    return [SS.decorate(output, current_versions.get(str(result.get('chamber') or '').upper(), {}), result, fresh=True)
            for output, result in zip(outputs, results)]


def inspect(source, result, root, config):
    return inspect_many([source], [result], root, config)[0]


def archived(result):
    saved = result.get("score_components") or {}
    def stored(name, fallback):
        value = saved.get(name)
        if not isinstance(value, dict) or not value:
            return fallback
        value = dict(value)
        value["stored_result"] = bool(value.get("available") or value.get("ratio") is not None or value.get("step_details") or value.get("step_sensor_details") or value.get("stage_details"))
        if name == "step_time":
            value.setdefault("analysis_unit", "process_step")
        value.setdefault("available", value.get("ratio") is not None)
        return value
    tcn = stored("tcn", tcn_component(result))
    components = combine(tcn,
        stored("step_time", unavailable("과거 이력: 스텝 시간 점수 없음")),
        stored("cylinder", unavailable("과거 이력: 실린더 점수 없음")))
    integrated = saved.get("integrated")
    if isinstance(integrated, dict) and (integrated.get("ratio") is not None or integrated.get("ratio_infinite")):
        components["integrated"] = dict(integrated, verdict=components["integrated"]["verdict"] or integrated.get("verdict"))
    components["integrated"]["stored_result"] = True
    components["integrated"]["score_basis"] = "inspection_saved"
    return components


def summary(components):
    # Scatter/history never carry raw/golden waveforms; detail reads the archive.
    result = {}
    for name, component in components.items():
        result[name] = {k: v for k, v in component.items() if k not in ("step_details", "stage_details", "step_sensor_details", "channel_contributions", "pv")}
        if name == "step_time" and component.get("pv"):
            pv = component["pv"]
            result[name]["pv"] = {k: pv.get(k) for k in ("available", "reason", "target_sensor", "primary_step", "primary_occurrence", "primary_sensor")}
    return result


def legacy_cylinder_packages(candidates):
    packages = []
    for directory in candidates:
        try:
            meta = load_artifacts(directory, "cylinder")["meta"]
            manifest = json.loads((directory / "onnx_manifest.json").read_text(encoding="utf-8-sig"))["models"]
            models = {}
            for key, info in meta["models"].items():
                try:
                    if all(artifact_file(directory, name).is_file() for name in
                           (info["stats_path"], manifest[key]["onnx_path"])):
                        models[key] = "combined_score_scaling" in info
                except (ValueError, KeyError, TypeError):
                    pass
            if models:
                packages.append({"digests": sorted(set(artifact_digests(directory).values())), "models": models})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return packages


def versions(root, config):
    result = {}
    steps, cylinders, tcn_contexts = {}, {}, {}
    for ch in ("DSV1", "DSV2", "DSV3", "DSV4", "DSV5", "DSV6"):
        step = paths(root, config, ch)[0]
        candidates = cylinder_candidates(root, config, ch)
        if step not in steps:
            digests = artifact_digests(step)
            steps[step] = (digests['canonical'], sorted(set(digests.values())-{'missing'}),
                           inference_digest(step), SS.context(step, 'step_time'))
        cylinder_key = tuple(candidates)
        if cylinder_key not in cylinders:
            cylinders[cylinder_key] = (cylinder_routing_version(candidates), legacy_cylinder_packages(candidates),
                                      [inference_digest(p) for p in candidates],
                                      SS.context(candidates[0] if candidates else None, 'cylinder'))
        tcn_key = ((config.get('_tcn_roots') or {}).get(ch), (config.get('_tcn_threshold_modes') or {}).get(ch))
        if tcn_key not in tcn_contexts:
            tcn_contexts[tcn_key] = SS.context(tcn_key[0], 'tcn', tcn_key[1])
        step_info, cylinder_info = steps[step], cylinders[cylinder_key]
        result[ch] = {
            "step_time": step_info[0],
            "cylinder": cylinder_info[0],
            "legacy_step_time": list(step_info[1]),
            "legacy_cylinder": copy.deepcopy(cylinder_info[1]),
            "selection_mode": config.get('_auxiliary_mode'),
            "step_time_inference": step_info[2],
            "cylinder_inference": list(cylinder_info[2]),
            "model_identity": config.get('_tcn_model_identity'),
            "tcn_weight_profile": (config.get("_tcn_weight_profiles") or {}).get(ch),
            "model_aliases": config.get('_tcn_model_aliases', []),
            "normalization": {
                'tcn': copy.deepcopy(tcn_contexts[tcn_key]),
                'step_time': copy.deepcopy(step_info[3]),
                'cylinder': copy.deepcopy(cylinder_info[3]),
            },
            "locations": {"step_time": str(step), "cylinder": " / ".join(map(str, candidates))},
        }
    return result


def legacy_component_matches(kind, component, current):
    if component.get("version_scheme") not in (None, VERSION_SCHEME):
        return False
    if component.get("version_scheme") and not current.get('selection_mode'):
        return False
    saved = component.get("artifact_digest")
    if kind == "step_time":
        return saved in current.get("legacy_step_time", [])
    # Legacy routing contains an unknowable Windows installation directory.
    # Instead prove the entire selected package's content hash and score contract.
    # Conservatively reject ambiguous higher-priority packages.
    packages = current.get("legacy_cylinder", [])
    if not packages:
        return False
    package = packages[0]
    group = component.get("group")
    if group not in package["models"]:
        return False
    for digest in package["digests"]:
        if saved == digest + ":" + CYLINDER_RATIO_CONTRACT:
            return True
        if saved == digest and not package["models"][group]:
            return True
    return False



def status_versions(root, config):
    try:
        return versions(root, config)
    except Exception as exc:
        report_unavailable("상태 확인", exc)
        return {}


def current_components(result, current):
    """Historical facts remain visible; current artifacts supply advisory status only."""
    components = archived(result)
    for kind in ("step_time", "cylinder"):
        c = components[kind]
        if not c.get("stored_result"):
            continue
        saved_version = c.get("routing_version") if kind == "cylinder" else c.get("artifact_digest")
        valid = bool(saved_version) and saved_version == current.get(kind)
        if kind == "cylinder":
            valid = valid and str(c.get("artifact_digest", "")).endswith(":" + CYLINDER_RATIO_CONTRACT)
        valid = valid or legacy_component_matches(kind, c, current)
        if c.get('inference_digest') and current.get('selection_mode') and c.get('selection_mode') == current.get('selection_mode'):
            inference_match = c['inference_digest'] == current.get('step_time_inference') if kind == 'step_time' else c['inference_digest'] == (current.get('cylinder_inference') or [None])[0]
            valid = valid or inference_match
        if c.get('selection_mode') and current.get('selection_mode') and c['selection_mode'] != current['selection_mode']:
            valid = False
        if valid:
            status, reason = "current", "검사 당시 저장 결과"
        elif not current:
            status, reason = "unknown", "검사 당시 저장 결과 · 현재 모델 상태 확인 불가"
        elif not current.get("legacy_" + kind):
            status, reason = "missing", "검사 당시 저장 결과 · 현재 보조모델 없음"
        elif not c.get("artifact_digest"):
            status, reason = "unknown", "검사 당시 저장 결과 · 저장 모델 버전 정보 없음"
        else:
            status, reason = "different", "검사 당시 저장 결과 · 현재 보조모델과 버전 다름"
        if kind == "cylinder" and status == "different" and not str(c.get("artifact_digest", "")).endswith(":" + CYLINDER_RATIO_CONTRACT):
            reason = "검사 당시 저장 점수 · 현재 계산 계약과 다름"
        c["current_model_status"] = status
        c["current_model_reason"] = reason
        if status != "current":
            report_unavailable(kind, reason)
    return SS.decorate(components, current, result)
