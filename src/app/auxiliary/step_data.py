from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from src import sensor_names as SN
import pandas as pd


@dataclass(frozen=True)
class StepTimeSample:
    path: Path
    log_id: str
    equipment: str
    chamber: str
    recipe: str
    lot_id: str
    end_timestamp: pd.Timestamp
    durations: dict[int, float]


@dataclass(frozen=True)
class StepRun:
    """One contiguous ProcessStep occurrence in an original process log."""

    step: int
    occurrence: int
    start_index: int
    end_index: int
    boundary_index: int | None
    duration_seconds: float


def iter_process_files(root: Path) -> list[Path]:
    files = [*root.rglob("*.log"), *root.rglob("*.csv")]
    return sorted(files, key=lambda path: (path.name, str(path)))


def read_process_file(path: Path, *, analysis_unit: str = "process_step") -> pd.DataFrame:
    if path.suffix.lower() == ".log":
        frame = pd.read_csv(path, sep="\t", low_memory=False)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {path}")
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed")].copy()
    missing = [name for name in ("Date", "Time", "ProcessStep") if name not in frame.columns]
    if missing:
        raise ValueError(f"필수 컬럼 누락({', '.join(missing)}): {path}")
    numeric_step = pd.to_numeric(frame["ProcessStep"], errors="coerce")
    valid = numeric_step.notna()
    if analysis_unit == "process_stage":
        values = numeric_step.to_numpy(np.float64)
        valid = np.isfinite(values) & (values == np.floor(values))
    frame = frame.loc[valid].copy().reset_index(drop=True)
    frame["ProcessStep"] = numeric_step.loc[valid].astype(int).to_numpy()
    if frame.empty:
        raise ValueError(f"유효한 ProcessStep 행이 없습니다: {path}")
    return SN.frame(frame)


def parse_timestamps(frame: pd.DataFrame) -> pd.Series:
    timestamps = pd.to_datetime(
        frame["Date"].astype(str).str.strip()
        + " "
        + frame["Time"].astype(str).str.strip(),
        errors="coerce",
    )
    active = frame["ProcessStep"].to_numpy(int) > 0
    if not active.any():
        raise ValueError("ProcessStep 1 이상인 행이 없습니다.")
    if timestamps.loc[active].isna().any():
        count = int(timestamps.loc[active].isna().sum())
        raise ValueError(f"ProcessStep 1 이상 구간의 Date/Time 변환 실패: {count}행")
    return timestamps


def extract_step_runs(frame: pd.DataFrame) -> tuple[list[StepRun], pd.Timestamp]:
    """Return contiguous step occurrences without changing the legacy duration rule.

    A boundary sample belonging to the next step is retained separately.  It is
    useful for PV transition analysis because a controller can change
    ProcessStep on the same sample at which a pressure threshold is crossed.
    """
    timestamps = parse_timestamps(frame)
    steps = frame["ProcessStep"].to_numpy(int)
    active_indices = np.flatnonzero(steps > 0)
    active_timestamp_values = timestamps.iloc[active_indices]
    active_times = (
        active_timestamp_values - active_timestamp_values.iloc[0]
    ).dt.total_seconds().to_numpy(np.float64)
    positive_dt = np.diff(active_times)
    positive_dt = positive_dt[np.isfinite(positive_dt) & (positive_dt > 0.0)]
    typical_dt = float(np.median(positive_dt)) if positive_dt.size else 0.1
    typical_dt = max(typical_dt, 1e-6)

    runs: list[StepRun] = []
    occurrences: Counter[int] = Counter()
    run_start = int(active_indices[0])
    previous = run_start
    previous_step = int(steps[run_start])
    for current in active_indices[1:]:
        current = int(current)
        current_step = int(steps[current])
        if current != previous + 1 or current_step != previous_step:
            if current == previous + 1:
                elapsed = (
                    timestamps.iloc[current] - timestamps.iloc[run_start]
                ).total_seconds()
                boundary_index = current
            else:
                elapsed = (
                    timestamps.iloc[previous] - timestamps.iloc[run_start]
                ).total_seconds() + typical_dt
                boundary_index = None
            occurrences[previous_step] += 1
            runs.append(
                StepRun(
                    step=previous_step,
                    occurrence=int(occurrences[previous_step]),
                    start_index=run_start,
                    end_index=previous,
                    boundary_index=boundary_index,
                    duration_seconds=round(max(float(elapsed), typical_dt), 6),
                )
            )
            run_start = current
            previous_step = current_step
        previous = current
    elapsed = (
        timestamps.iloc[previous] - timestamps.iloc[run_start]
    ).total_seconds() + typical_dt
    occurrences[previous_step] += 1
    runs.append(
        StepRun(
            step=previous_step,
            occurrence=int(occurrences[previous_step]),
            start_index=run_start,
            end_index=previous,
            boundary_index=None,
            duration_seconds=round(max(float(elapsed), typical_dt), 6),
        )
    )
    return runs, pd.Timestamp(timestamps.iloc[active_indices[-1]])


def extract_step_durations(frame: pd.DataFrame) -> tuple[dict[int, float], pd.Timestamp]:
    runs, end_timestamp = extract_step_runs(frame)
    durations: dict[int, float] = {}
    for run in runs:
        durations[run.step] = durations.get(run.step, 0.0) + run.duration_seconds
    durations = {step: round(value, 6) for step, value in durations.items()}
    return durations, end_timestamp



PROCESS_STAGE_KEYS = ("supply", "wait", "process", "discharge")
PROCESS_STAGE_LABELS = dict(zip(PROCESS_STAGE_KEYS, ("가압", "대기", "공정", "배출")))


def process_stage_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep original integer-step rows, never truncate a fractional step into another step."""
    values = pd.to_numeric(frame["ProcessStep"], errors="coerce").to_numpy(np.float64)
    valid = np.isfinite(values) & (values == np.floor(values))
    clean = frame.loc[valid].copy().reset_index(drop=True)
    clean["ProcessStep"] = values[valid].astype(int)
    return clean


def extract_process_stage_durations(frame, step_durations=None, *, definition=None):
    """v0.4.x features with the v0.4.2 required-valves-only stage contract."""
    from ..sensor_differences import valve_phase_steps, VALVE_PHASE_VERSION, VALVE_PHASE_SCOPE, PHASE_VALVES
    frame = process_stage_frame(frame)
    definition = definition or {}
    if definition.get("version", VALVE_PHASE_VERSION) != VALVE_PHASE_VERSION:
        raise ValueError("지원하지 않는 공정 단계 정의 버전")
    steps = frame["ProcessStep"].to_numpy(int)
    positive = steps[steps > 0]
    if not len(positive):
        raise ValueError("유효 공정 스텝 없음")
    order = [int(positive[0])]
    order.extend(int(b) for a, b in zip(positive[:-1], positive[1:]) if a != b)
    if len(order) != len(set(order)):
        raise ValueError("동일 스텝 재등장으로 구간 경계 불명확")
    if definition.get("valve_scope", VALVE_PHASE_SCOPE) != VALVE_PHASE_SCOPE:
        raise ValueError("지원하지 않는 공정 단계 valve_scope: " + str(definition.get("valve_scope")))
    source = definition.get("boundary_source", "per_wafer_valve_io")
    if source == "manual_inclusive_ranges":
        ranges = definition.get("manual_ranges")
        if not isinstance(ranges, dict) or set(ranges) != set(PROCESS_STAGE_KEYS):
            raise ValueError("사용자 공정 단계 네 범위 누락/오류")
        stage_steps, previous_end = {}, 0
        for key in PROCESS_STAGE_KEYS:
            bounds = ranges[key]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError("사용자 공정 단계 범위는 [시작, 끝]이어야 합니다")
            start, end = bounds
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v != int(v) for v in bounds):
                raise ValueError("사용자 공정 단계 범위는 정수여야 합니다")
            start, end = int(start), int(end)
            if start <= previous_end or end < start:
                raise ValueError("사용자 공정 단계 범위 순서/중복 오류")
            selected = [step for step in order if start <= step <= end]
            if len(selected) != end-start+1 or any(step != start+i for i, step in enumerate(selected)):
                raise ValueError("사용자 공정 단계 범위 전체가 로그에 순서대로 없습니다: " + key)
            stage_steps[key] = selected
            previous_end = end
        if [step for key in PROCESS_STAGE_KEYS for step in stage_steps[key]] != order:
            raise ValueError("사용자 공정 단계 범위가 실제 공정 스텝 전체를 순서대로 덮지 않습니다")
    elif source in ("per_wafer_valve_io", "automatic_valve_io"):
        indices = []
        for i, name in enumerate(frame.columns):
            matches = re.findall(r"(?<!\d)(900\d{4})(?!\d)", str(name))
            if len(matches) == 1 and matches[0] in PHASE_VALVES:
                indices.append(i)
        names = [str(frame.columns[i]) for i in indices]
        io = frame.iloc[:, indices].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        detected = valve_phase_steps({"step": steps, "rca_io": io, "meta": {"rca_io_cols": names, "interp_factor": 1}})
        if detected["status"] != "ok":
            raise ValueError(detected["reason"])
        stage_steps = detected["steps"]
        source = "automatic_valve_io"
    else:
        raise ValueError("지원하지 않는 공정 단계 경계 기준: " + str(source))
    if step_durations is None:
        step_durations, _ = extract_step_durations(frame)
    durations = {key: round(sum(float(step_durations[step]) for step in stage_steps[key]), 6) for key in PROCESS_STAGE_KEYS}
    return durations, stage_steps, source


def infer_equipment(path: Path, equipment_regex: str | None = None) -> str:
    text = "/".join(path.parts)
    if equipment_regex:
        match = re.search(equipment_regex, text, flags=re.IGNORECASE)
        if match:
            return (match.group(1) if match.groups() else match.group(0)).upper()
    match = re.search(r"(WUK\d+[A-Za-z0-9]*)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    for index, part in enumerate(path.parts):
        if re.fullmatch(r"\d{8,14}-SEQUS", part, flags=re.IGNORECASE) and index > 0:
            return path.parts[index - 1].upper()
    return "UNKNOWN_EQUIPMENT"


def infer_chamber(path: Path, chamber_regex: str = r"PMCUNIT\d+") -> str:
    match = re.search(chamber_regex, "/".join(path.parts), flags=re.IGNORECASE)
    return match.group(0).upper() if match else "UNKNOWN_CHAMBER"


def infer_recipe(path: Path, frame: pd.DataFrame) -> str:
    match = re.search(
        r"(?<![A-Za-z0-9])([0-9][0-9A-Za-z]{2})(?![A-Za-z0-9])",
        path.stem,
    )
    if match:
        return match.group(1).lower()
    if len(frame) and frame.shape[1] > 9:
        value = str(frame.iloc[0, 9]).strip().strip("'\"")
        if value:
            return value[:3].lower()
    return "unknown"


def infer_lot(path: Path, lot_regex: str | None = None) -> str:
    if lot_regex:
        match = re.search(lot_regex, path.stem)
        if match:
            return match.group(1) if match.groups() else match.group(0)
    return path.parent.name


def _normalize_chamber(value: str) -> str:
    text = str(value).strip().upper()
    return f"PMCUNIT{int(text)}" if re.fullmatch(r"\d+", text) else text


def load_samples(
    root: Path,
    *,
    recipe: str | None = None,
    chamber: str | None = None,
    equipment_regex: str | None = None,
    chamber_regex: str = r"PMCUNIT\d+",
    lot_regex: str | None = None,
    on_sample: Callable[[StepTimeSample, pd.DataFrame], None] | None = None,
) -> tuple[list[StepTimeSample], list[dict[str, str]]]:
    from tqdm import tqdm
    samples: list[StepTimeSample] = []
    warnings: list[dict[str, str]] = []
    recipe_filter = None if not recipe or recipe.lower() in {"all", "*"} else recipe.lower()
    chamber_filter = None if not chamber or chamber.lower() in {"all", "*"} else {
        _normalize_chamber(value)
        for value in re.split(r"[,;\s]+", chamber)
        if value.strip()
    }
    files = iter_process_files(root)
    for path in tqdm(files, desc=f"read {root.name}", unit="file"):
        try:
            frame = read_process_file(path)
            sample_recipe = infer_recipe(path, frame)
            sample_chamber = infer_chamber(path, chamber_regex)
            if recipe_filter and not sample_recipe.startswith(recipe_filter):
                continue
            if chamber_filter and _normalize_chamber(sample_chamber) not in chamber_filter:
                continue
            durations, end_timestamp = extract_step_durations(frame)
            sample = StepTimeSample(
                path=path,
                log_id=path.stem,
                equipment=infer_equipment(path, equipment_regex),
                chamber=sample_chamber,
                recipe=sample_recipe,
                lot_id=infer_lot(path, lot_regex),
                end_timestamp=end_timestamp,
                durations=durations,
            )
            samples.append(sample)
            if on_sample is not None:
                on_sample(sample, frame)
        except Exception as exc:
            warnings.append({"path": str(path), "reason": str(exc)})
    return samples, warnings


def modal_step_schema(samples: list[StepTimeSample]) -> tuple[int, ...]:
    if not samples:
        raise ValueError("스텝 구성을 계산할 샘플이 없습니다.")
    counts = Counter(tuple(sorted(sample.durations)) for sample in samples)
    return counts.most_common(1)[0][0]


def vectorize_samples(
    samples: list[StepTimeSample],
    steps: tuple[int, ...],
    *,
    impute: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, ...]], list[tuple[int, ...]]]:
    expected = set(steps)
    matrix: list[list[float]] = []
    missing_rows: list[tuple[int, ...]] = []
    extra_rows: list[tuple[int, ...]] = []
    for sample in samples:
        actual = set(sample.durations)
        missing = tuple(sorted(expected - actual))
        extra = tuple(sorted(actual - expected))
        row = []
        for index, step in enumerate(steps):
            if step in sample.durations:
                row.append(float(sample.durations[step]))
            elif impute is not None:
                row.append(float(impute[index]))
            else:
                row.append(float("nan"))
        matrix.append(row)
        missing_rows.append(missing)
        extra_rows.append(extra)
    return np.asarray(matrix, dtype=np.float32), missing_rows, extra_rows
