"""Signed sensor differences: per-step statistics and legacy block means."""
import re
import numpy as np

PAIRS = (
    ('p_008_PV', 'p_007_PV'),
    ('p_008_PV', 'p_003_PV'),
    ('p_007_PV', 'p_003_PV'),
    ('t_002_PV', 't_001_PV'),
    ('t_002_PV', 't_003_PV'),
    ('t_001_PV', 't_003_PV'),
)


# Explicit aliases only: never confuse PV measurements with SV setpoints.
SENSOR_ALIASES = {'p_008_PV': ('p_008_PV', 'p_008'), 'p_007_PV': ('p_007_PV', 'p_007'), 'p_003_PV': ('p_003_PV', 'p_003'), 't_002_PV': ('t_002_PV', 't_002'), 't_001_PV': ('t_001_PV', 't_001'), 't_003_PV': ('t_003_PV', 't_003')}


def _sensor_key(name):
    return re.sub(r'[^a-z0-9]', '', str(name).lower())


VALVE_PHASE_VERSION = 2
VALVE_PHASE_MARGIN = 5
VALVE_PHASE_SCOPE = "required_valves_only"
PHASE_VALVES = ('9000002', '9000003', '9000004', '9000005', '9000006', '9000007',
                '9000008', '9000009', '9000010', '9000011', '9000012', '9000013')


def valve_phase_steps(archive):
    """Detect phase boundaries from simultaneous recorded valve IO, per wafer.

    Allow up to five non-matching original samples per step, with at least
    one matching sample required. Missing/invalid IO is not inferred as closed.
    Only the twelve PHASE_VALVES participate in validation and conditions.
    Other channels, including 9000015-9000018, cannot block a wait boundary.
    """
    def missing(reason):
        return dict(version=VALVE_PHASE_VERSION, valve_scope=VALVE_PHASE_SCOPE, status='unavailable', reason=reason, steps={})
    meta = archive.get('meta', {})
    names = [str(x).strip() for x in meta.get('rca_io_cols', [])]
    source = archive.get('rca_io')
    if source is None:
        return missing('보관된 밸브 IO 없음')
    io = np.asarray(source)
    step = np.asarray(archive.get('step'))
    if io.ndim != 2 or io.shape != (len(step) if step.ndim == 1 else -1, len(names)):
        return missing('밸브 IO·스텝 길이 불일치')
    indices = {}
    for i, name in enumerate(names):
        matches = re.findall(r'(?<!\d)(900\d{4})(?!\d)', name)
        if len(matches) == 1 and matches[0] in PHASE_VALVES:
            if matches[0] in indices:
                return missing('밸브 IO 중복: ' + matches[0])
            indices[matches[0]] = i
    absent = [v for v in PHASE_VALVES if v not in indices]
    if absent:
        return missing('대기 단독 개방 확인용 밸브 IO 누락: ' + ', '.join(absent))
    factor = max(1, int(meta.get('interp_factor', 1) or 1))
    io = io[::factor];step = step[::factor]
    positive = np.isfinite(step) & (step > 0) & (step == np.floor(step))
    io = io[positive];step = step[positive].astype(int)
    if not len(step):
        return missing('유효 공정 스텝 없음')
    order = [int(step[0])]
    for a, b in zip(step[:-1], step[1:]):
        if a != b:
            order.append(int(b))
    if len(order) != len(set(order)):
        return missing('동일 스텝 재등장으로 구간 경계 불명확')
    try:
        values = np.asarray(io[:, list(indices.values())], dtype=float)
    except (TypeError, ValueError):
        return missing('밸브 IO 누락/비정상 값으로 구간 확인 불가')
    io = values
    indices = {code: i for i, code in enumerate(indices)}
    if not np.all(np.isfinite(values) & (values >= 0)):
        return missing('밸브 IO 누락/비정상 값으로 구간 확인 불가')
    # Check co-occurrence at the same sample, not independent maxima per step.
    only_wait = (io[:, indices['9000009']] > 0) & ((values > 0).sum(axis=1) == 1)
    both_discharge = (io[:, indices['9000011']] > 0) & (io[:, indices['9000012']] > 0)
    steps = step
    index_by_code = indices
    def condition_counts(condition, step):
        samples = condition[steps == step]
        matched = int(np.count_nonzero(samples))
        return len(samples), matched, len(samples) - matched

    wait_counts = {
        step: condition_counts(only_wait, step)
        for step in order
    }
    discharge_counts = {
        step: condition_counts(both_discharge, step)
        for step in order
    }
    waiting = [
        index
        for index, step in enumerate(order)
        if wait_counts[step][1] > 0
        and wait_counts[step][2] <= VALVE_PHASE_MARGIN
    ]
    discharge = [
        index
        for index, step in enumerate(order)
        if discharge_counts[step][1] > 0
        and discharge_counts[step][2] <= VALVE_PHASE_MARGIN
    ]

    def wait_failure_detail() -> str:
        candidates = []
        wait_index = index_by_code["9000009"]
        for step in order:
            mask = steps == step
            step_io = io[mask]
            opened = step_io[:, wait_index] > 0.0
            opened_count = int(np.count_nonzero(opened))
            total, matched, mismatched = wait_counts[step]
            if not opened_count and not matched:
                continue
            blockers = []
            for code, position in index_by_code.items():
                if code == "9000009":
                    continue
                count = int(np.count_nonzero(opened & (step_io[:, position] > 0.0)))
                if count:
                    blockers.append((code, count))
            blockers.sort(key=lambda item: (-item[1], item[0]))
            blocker_text = ",".join(
                f"{code}({count})" for code, count in blockers[:5]
            ) or "없음"
            candidates.append((
                matched,
                opened_count,
                f"step {step}[전체={total},9000009개방={opened_count},"
                f"단독일치={matched},불일치={mismatched},방해밸브={blocker_text}]",
            ))
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        detail = "; ".join(item[2] for item in candidates[:5])
        return detail or "9000009 개방 샘플 자체가 없음"

    def discharge_failure_detail() -> str:
        candidates = []
        left_index = index_by_code["9000011"]
        right_index = index_by_code["9000012"]
        for step in order:
            mask = steps == step
            step_io = io[mask]
            left_open = int(np.count_nonzero(step_io[:, left_index] > 0.0))
            right_open = int(np.count_nonzero(step_io[:, right_index] > 0.0))
            total, matched, mismatched = discharge_counts[step]
            if not left_open and not right_open:
                continue
            candidates.append((
                matched,
                max(left_open, right_open),
                f"step {step}[전체={total},9000011개방={left_open},"
                f"9000012개방={right_open},동시일치={matched},불일치={mismatched}]",
            ))
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        detail = "; ".join(item[2] for item in candidates[:5])
        return detail or "9000011·9000012 개방 샘플 자체가 없음"

    failures = []
    if not waiting:
        failures.append("대기 경계 없음(9000009 단독 개방): " + wait_failure_detail())
    if not discharge:
        failures.append(
            "배출 경계 없음(9000011·9000012 동시 개방): "
            + discharge_failure_detail()
        )
    if failures:
        return missing(" / ".join(failures))
    begin = waiting[0];end = discharge[0]
    if end <= begin:
        return missing('대기·배출 경계 순서가 맞지 않거나 한 스텝에 경계가 겹침')
    waiting = [i for i in waiting if i < end]
    last_wait = waiting[-1]
    if waiting != list(range(begin, last_wait + 1)):
        return missing('대기 스텝이 불연속으로 재등장하여 구간 불명확')
    return dict(version=VALVE_PHASE_VERSION,valve_scope=VALVE_PHASE_SCOPE,status='ok',reason='',margin_samples=VALVE_PHASE_MARGIN,wait_start=order[begin],
                discharge_start=order[end],steps=dict(supply=order[:begin],wait=order[begin:last_wait+1],
                process=order[last_wait+1:end],discharge=order[end:]))


def difference_series(archive, pairs=None, summary_sensors=None, *, include_default_pairs=True, exclude_summary_sensors=()):
    """Keep wafer boundaries, the last short block and the sign of A - B.

    Read archived physical measurements, never residuals or model scores.
    Average within each positive ProcessStep first, then give each step equal
    weight in fixed bins 1–5, 6–10, etc. Missing steps do not shift the bins.
    """
    original_archive = archive
    full_block = archive.get('trend_actual') is not None and archive.get('trend_step') is not None
    if full_block:
        archive = dict(actual=archive['trend_actual'], step=archive['trend_step'],
                       meta={'sensor_cols': archive['meta'].get('trend_sensor_cols', []), 'interp_factor': 1})
    meta = archive['meta']
    actual = np.asarray(archive['actual'], dtype=float)
    if actual.ndim != 2:
        raise ValueError('센서 실측 배열 형식 오류')
    factor = max(1, int(meta.get('interp_factor', 1) or 1))
    step = np.asarray(archive.get('step'))
    if step.shape != (len(actual),) or not np.issubdtype(step.dtype, np.number):
        raise ValueError('공정 스텝 정보가 없거나 센서값 길이와 다릅니다.')
    if not np.isfinite(step).all() or not np.equal(step, np.floor(step)).all():
        raise ValueError('공정 스텝 번호가 올바르지 않습니다.')
    step = step[::factor].astype(int)
    present = sorted(int(v) for v in np.unique(step) if v > 0)
    step_indices = {st: np.flatnonzero(step == st) for st in present}
    from src.trend_sensors import boundary_zero_indices
    zero_indices = boundary_zero_indices(step)
    step_indices.update(zero_indices)
    stat_steps = present + list(zero_indices)
    max_step = max(present, default=0)
    starts = list(range(1, max_step + 1, 5))
    columns = {}
    labels = {}
    for array, names in ((actual, meta.get('sensor_cols', [])),
                         (archive.get('rca_insen'), meta.get('rca_in_cols', []))):
        if array is None:
            continue
        array = np.asarray(array, dtype=float)
        if array.ndim != 2 or array.shape[0] != len(actual) or array.shape[1] != len(names):
            continue
        for j, name in enumerate(names):
            if re.fullmatch(r'\d+', str(name).strip()):
                continue
            columns.setdefault(_sensor_key(name), array[::factor, j])
            labels.setdefault(_sensor_key(name), str(name))
    sensor_series = []
    canonical = {_sensor_key(alias): name for name, aliases in SENSOR_ALIASES.items() for alias in aliases}
    # Reduce all sensor rows together, once per step, rather than calling
    # mean/std/min/max separately for every sensor × step cell.
    selected = None if summary_sensors is None else {_sensor_key(name) for name in summary_sensors}
    excluded = {_sensor_key(name) for name in exclude_summary_sensors}
    keys = [key for key in columns if (selected is None or key in selected
            or _sensor_key(canonical.get(key, labels[key])) in selected)
            and key not in excluded and _sensor_key(canonical.get(key, labels[key])) not in excluded]
    sensor_series = [dict(sensor=canonical.get(key, labels[key]), step_stats={}) for key in keys]
    if keys:
        for st in stat_steps:
            block = np.asarray([columns[key][step_indices[st]] for key in keys], dtype=float)
            finite = np.isfinite(block)
            complete = finite.all(axis=1)
            if complete.any():
                values = block[complete]
                means, lows, highs = values.mean(axis=1), values.min(axis=1), values.max(axis=1)
                deviations = values.std(axis=1, ddof=0)
                for j, mean, low, high, std in zip(np.flatnonzero(complete), means, lows, highs, deviations):
                    sensor_series[j]['step_stats'][str(st)] = dict(
                        mean=float(mean), min=float(low), max=float(high), std=float(std), count=int(values.shape[1]))
            # Preserve exact finite-only semantics for incomplete channels.
            for j in np.flatnonzero(~complete):
                values = block[j, finite[j]]
                if values.size:
                    sensor_series[j]['step_stats'][str(st)] = dict(
                        mean=float(values.mean()), min=float(values.min()), max=float(values.max()),
                        std=float(values.std(ddof=0)), count=int(values.size))
    matched = {}
    for name, aliases in SENSOR_ALIASES.items():
        for alias in aliases:
            if _sensor_key(alias) in columns:
                matched[name] = columns[_sensor_key(alias)]
                break
    for key, values in columns.items():
        matched.setdefault(canonical.get(key, labels[key]), values)
    columns = matched
    result = dict(step_max=(starts[-1] + 4 if starts else 0), block_size=5,
                  aggregation='process_step_mean', excluded_steps=[0],  # unsplit zero remains excluded from numeric ranges
                  zero_steps=list(zero_indices), zero_step_version=original_archive['meta'].get('trend_zero_version', 0),
                  sensor_scope='full_block' if full_block else 'archive_subset',
                  valve_phases=valve_phase_steps(original_archive), process_steps=present, x=[i + 2 for i in starts],
                  series=[], sensor_series=sensor_series, missing=None, stats_version=2)
    defaults = PAIRS if include_default_pairs else ()
    pairs = list(defaults) + [tuple(pair) for pair in (pairs or []) if tuple(pair) not in defaults]
    for left, right in pairs:
        row = dict(left=left, right=right, values=[], step_stats={}, missing=None)
        absent = [name for name in (left, right) if name not in columns]
        if absent:
            row['missing'] = '보관된 센서 없음: ' + ', '.join(absent)
            row['values'] = [None] * len(starts)
        else:
            diff = columns[left] - columns[right]
            means = {}
            for st in stat_steps:
                block = diff[step_indices[st]]
                block = block[np.isfinite(block)]
                if block.size:
                    means[st] = float(block.mean())
                    row['step_stats'][str(st)] = dict(mean=means[st], min=float(block.min()),
                        max=float(block.max()), std=float(block.std(ddof=0)), count=int(block.size))
            for i in starts:
                values = [means[st] for st in range(i, i + 5) if st in means]
                row['values'].append(float(np.mean(values)) if values else None)
            if not any(v is not None for v in row['values']):
                row['missing'] = '유효한 센서값 없음'
        result['series'].append(row)
    return result


def step_sensor_metrics(row):
    """Per-step measured statistics for the combined sensor and duration views."""
    return {metric: {sensor['sensor']: {step: stat[metric]
                    for step, stat in sensor.get('step_stats', {}).items()
                    if metric in stat}
                    for sensor in row.get('sensor_series', [])}
            for metric in ('mean', 'min', 'std', 'count')}


def compact_trend_export(row, metrics):
    """Keep positive steps and separate boundary-zero statistics in HTML exports."""
    def compact(series):
        stats = {str(key): {m: value[m] for m in metrics if m in value}
                 for key, value in series.get('step_stats', {}).items() if key in ('zero_start', 'zero_end') or str(key).isdigit() and int(key) > 0}
        return {**{key: series[key] for key in ('sensor', 'left', 'right', 'missing') if key in series},
                'export_step_stats': stats}
    return {'missing': row.get('missing'), 'sensor_scope': row.get('sensor_scope'), 'valve_phases': row.get('valve_phases'),
            'process_steps': sorted({int(key) for group in ('series', 'sensor_series')
                                     for series in row.get(group, [])
                                     for key in series.get('step_stats', {}) if str(key).isdigit() and int(key) > 0}),
            'zero_steps': row.get('zero_steps', []), 'zero_step_version': row.get('zero_step_version', 0),
            'series': [compact(s) for s in row.get('series', [])],
            'sensor_series': [compact(s) for s in row.get('sensor_series', [])]}


class TrendSummaryCache:
    """Bounded JSON/packed numeric summaries, invalidated by archive replacement.

    Never retain full measurement arrays. Striped locks coalesce concurrent
    requests for the same archive; callers receive independent dictionaries.
    """
    def __init__(self, max_bytes=32 * 1024 * 1024):
        from collections import OrderedDict
        import threading
        self.entries = OrderedDict()
        self.size = 0
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.work_locks = [threading.Lock() for _ in range(16)]

    def get_sensors(self, path, policy, pairs, sensors, build, include_default_pairs=True, source_resolver=None):
        return _cached_sensor_summary(self, path, policy, pairs, sensors, build, include_default_pairs, source_resolver)

    @staticmethod
    def signature(path):
        from pathlib import Path
        path = Path(path)
        try:
            st = path.stat()
            return (str(path.resolve()), st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def get(self, path, model, build):
        import json
        with self.work_locks[hash((str(path), model)) % len(self.work_locks)]:
            before = self.signature(path)
            key = (model, before)
            if before is not None:
                with self.lock:
                    data = self.entries.get(key)
                    if data is not None:
                        self.entries.move_to_end(key)
                if data is not None:
                    return json.loads(data)
            result = build()
            # Missing/error results and data replaced during the read are retried.
            if result is not None and before is not None and before == self.signature(path):
                data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
                if len(data) <= self.max_bytes:
                    with self.lock:
                        old = self.entries.pop(key, None)
                        self.size -= len(old) if old is not None else 0
                        self.entries[key] = data
                        self.size += len(data)
                        while self.size > self.max_bytes:
                            _, old = self.entries.popitem(last=False)
                            self.size -= len(old)
            return result


_SUMMARY_SENSOR_KEYS = {_sensor_key(alias): _sensor_key(canonical)
                        for canonical, aliases in SENSOR_ALIASES.items() for alias in aliases}


def _summary_sensor_key(name):
    key = _sensor_key(name)
    return _SUMMARY_SENSOR_KEYS.get(key, key)


class _PackedSensorSummary:
    """Float64 statistics in RAM; no database or on-disk representation."""
    def __init__(self):
        self.base = b'{}'
        self.sensors = {}
        self.pairs = {}
        self.order = []
        self.covered = set()
        self.all_sensors = False
        self.source = None
        self.needs_source = False
        self._steps = {}

    def _pack(self, row):
        import json
        steps = tuple(row.get('step_stats', {}))
        steps = self._steps.setdefault(steps, steps)
        values = np.zeros((len(steps), 4), dtype=np.float64)
        counts = np.zeros(len(steps), dtype=np.uint64)
        present = np.zeros(len(steps), dtype=np.uint8)
        nulls = np.zeros(len(steps), dtype=np.uint8)
        fields = ('mean', 'min', 'max', 'std', 'count')
        stats = [row['step_stats'][step] for step in steps]
        if all(stat.keys() == set(fields) and None not in stat.values() for stat in stats):
            values = np.asarray([[stat['mean'], stat['min'], stat['max'], stat['std']] for stat in stats], dtype=np.float64).reshape((-1, 4))
            counts = np.asarray([stat['count'] for stat in stats], dtype=np.uint64)
            present.fill(31)
        else:
            for i, step in enumerate(steps):
                stat = row['step_stats'][step]
                for j, field in enumerate(fields):
                    if field not in stat:
                        continue
                    present[i] |= 1 << j
                    if stat[field] is None:
                        nulls[i] |= 1 << j
                    elif j == 4:
                        counts[i] = stat[field]
                    else:
                        values[i, j] = stat[field]
        base = json.dumps({k: v for k, v in row.items() if k != 'step_stats'},
                          ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        return base, steps, values, counts, present, nulls

    @staticmethod
    def _unpack(packed):
        import json
        base, steps, values, counts, present, nulls = packed
        row = json.loads(base)
        row['step_stats'] = {}
        for step, value, count, fields, null in zip(steps, values.tolist(), counts.tolist(), present.tolist(), nulls.tolist()):
            if fields == 31 and not null:
                stat = dict(mean=value[0], min=value[1], max=value[2], std=value[3], count=count)
            else:
                stat = {}
                for j, field in enumerate(('mean', 'min', 'max', 'std', 'count')):
                    if fields & (1 << j):
                        stat[field] = None if null & (1 << j) else count if j == 4 else value[j]
            row['step_stats'][step] = stat
        return row

    def merge(self, result, requested):
        import json
        summary = result['summary']
        self.base = json.dumps(dict(summary={k: v for k, v in summary.items()
                                             if k not in ('sensor_series', 'series')},
                                    meta=result.get('meta', {})), ensure_ascii=False,
                               allow_nan=False, separators=(',', ':')).encode()
        for row in summary.get('sensor_series', []):
            self.sensors[row['sensor']] = self._pack(row)
        for row in summary.get('series', []):
            self.pairs[(row['left'], row['right'])] = self._pack(row)
        self.order = list(dict.fromkeys(result.get('_sensor_order', []) + self.order + list(self.sensors)))
        if requested is None:
            self.all_sensors = True
        else:
            self.covered.update(_summary_sensor_key(name) for name in requested)
        self.covered.update(_summary_sensor_key(name) for name in self.sensors)
        self.source = result.get('_cache_source')
        self.needs_source = self.source is None and not (summary.get('sensor_scope') == 'full_block' and summary.get('zero_step_version') == 1)

    def select(self, pairs, sensors):
        import json
        result = json.loads(self.base)
        selected = None if sensors is None else {_summary_sensor_key(name) for name in sensors}
        result['summary']['sensor_series'] = [self._unpack(self.sensors[name]) for name in self.order
            if name in self.sensors and (selected is None or _summary_sensor_key(name) in selected)]
        result['summary']['series'] = [self._unpack(self.pairs[pair]) for pair in pairs if pair in self.pairs]
        return result

    def __len__(self):
        import sys
        # Count real Python/container overhead as well as the numeric buffers.
        seen, stack, size = set(), [self.__dict__], sys.getsizeof(self)
        while stack:
            value = stack.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            size += sys.getsizeof(value)
            if isinstance(value, dict):
                stack.extend(value.keys()); stack.extend(value.values())
            elif isinstance(value, (tuple, list, set)):
                stack.extend(value)
        return size


def _cached_sensor_summary(self, path, policy, pairs, sensors, build, include_default_pairs=True, source_resolver=None):
    """Merge only missing sensors/pairs into one bounded per-wafer RAM entry."""
    defaults = PAIRS if include_default_pairs else ()
    requested_pairs = list(defaults) + [tuple(p) for p in (pairs or []) if tuple(p) not in defaults]
    requested_pairs = list(dict.fromkeys(requested_pairs))
    with self.work_locks[hash((str(path), policy)) % len(self.work_locks)]:
        before = self.signature(path)
        key = (('sensor-summary', policy), before)
        with self.lock:
            entry = self.entries.get(key)
        restored_source = False
        if entry is not None and entry.needs_source and source_resolver is not None:
            import json
            restored_source = source_resolver(json.loads(entry.base).get('meta', {})) is not None
        if entry is not None and (restored_source or entry.source and self.signature(entry.source[0]) != entry.source[1]):
            with self.lock:
                old = self.entries.pop(key, None)
                if old is not None:
                    self.size -= len(old)
            entry = None
        missing = (None if sensors is None and not (entry and entry.all_sensors) else
                   [] if sensors is None or entry and entry.all_sensors else
                   [name for name in dict.fromkeys(sensors) if not entry or _summary_sensor_key(name) not in entry.covered])
        missing_pairs = [p for p in requested_pairs if not entry or p not in entry.pairs]
        if entry is not None and missing == [] and not missing_pairs:
            with self.lock:
                if key in self.entries:
                    self.entries.move_to_end(key)
            return entry.select(requested_pairs, sensors)
        # Remove from the byte ledger before extending; concurrent eviction cannot
        # corrupt accounting while this entry is temporarily owned by this worker.
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.size -= len(old)
        result = build(missing, missing_pairs, list(entry.sensors) if entry and missing is None else [])
        if result is None:
            return None
        if before is None or before != self.signature(path) or (result.get('_cache_source') and
                self.signature(result['_cache_source'][0]) != result['_cache_source'][1]):
            # Never combine statistics from different archive/source generations.
            fresh = build(sensors, requested_pairs, [])
            return None if fresh is None else {k: v for k, v in fresh.items() if not k.startswith('_')}
        if entry is None:
            entry = _PackedSensorSummary()
        entry.merge(result, missing)
        size = len(entry)
        if size <= self.max_bytes:
            with self.lock:
                self.entries[key] = entry
                self.size += size
                while self.size > self.max_bytes:
                    _, removed = self.entries.popitem(last=False)
                    self.size -= len(removed)
        return entry.select(requested_pairs, sensors)
