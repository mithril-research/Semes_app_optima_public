"""Equipment-local model snapshots and atomic, separately persisted assignments."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import os
import tempfile
import threading
from src.app.chamber_models import EngineRouter
from src.app.runtime_cache import JsonFileCache


class EquipmentModelStore:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.cache = JsonFileCache()

    def load(self):
        def validate(data):
            if not isinstance(data, dict) or any(not isinstance(v, dict) or not isinstance(v.get('path'), str) or not v['path'] or not isinstance(v.get('model_id'), str) for v in data.values()):
                raise ValueError('설비별 모델 등록 파일이 올바르지 않습니다.')
        with self.lock:
            return self.cache.read(self.path, validate=validate)

    def save(self, equipment, assignment):
        with self.lock:
            data = self.load()
            if assignment is None:
                data.pop(equipment, None)
            else:
                data[equipment] = assignment
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=self.path.parent, prefix='equipment-models-', suffix='.tmp')
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    json.dump(data, stream, ensure_ascii=False, indent=2)
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(name, self.path)
                self.cache.invalidate()
            finally:
                if os.path.exists(name):
                    os.unlink(name)


class EquipmentAuxiliaryStore:
    """Persist optional auxiliary roots without changing another equipment."""
    kinds = ('step_time', 'cylinder')

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.cache = JsonFileCache()

    def load(self):
        def validate(data):
            if not isinstance(data, dict) or any(
                not isinstance(paths, dict) or any(
                    kind not in self.kinds or not isinstance(value, str)
                    for kind, value in paths.items())
                for paths in data.values()
            ):
                raise ValueError('설비별 보조모델 등록 파일이 올바르지 않습니다.')
        with self.lock:
            return self.cache.read(self.path, validate=validate)

    def save(self, equipment, paths):
        if any(kind not in self.kinds or not isinstance(value, str) for kind, value in paths.items()):
            raise ValueError('스텝 소요시간·실린더 모델 경로를 확인하세요.')
        with self.lock:
            data = self.load()
            selected = {kind: value for kind, value in paths.items() if value}
            if selected:
                data[equipment] = selected
            else:
                data.pop(equipment, None)
            self.cache.write(self.path, data)


class EquipmentEngineRouter(EngineRouter):
    def __init__(self, engine, busy=None, equipment_busy=None):
        super().__init__(engine, busy=busy)
        object.__setattr__(self, '_equipment', ContextVar('model_equipment', default=''))
        object.__setattr__(self, '_equipment_roots', {})
        object.__setattr__(self, '_history_caches', {})
        object.__setattr__(self, '_equipment_busy', equipment_busy or (lambda equipment: self._busy()))

    @property
    def equipment(self):
        return self._equipment.get()

    @property
    def equipment_mode(self):
        return bool(self._equipment_roots)

    @property
    def any_ready(self):
        return self._root.ready or any(root.ready for root in self._equipment_roots.values())

    @property
    def root(self):
        scoped = self._scope.get()
        owner = getattr(scoped, '_equipment_root', None) if scoped is not None else None
        return owner or self._snapshot.get() or self.for_equipment(self.equipment)

    def for_equipment(self, equipment):
        return self._equipment_roots.get(equipment, self._root)

    def register_unloaded(self, equipment, path, model_id):
        if equipment in self._equipment_roots:
            return
        with self._switch_lock:
            if equipment not in self._equipment_roots:
                root = type(self._root)(); root.art = Path(path); root.selected = Path(path)
                root._history_identity = model_id
                root._equipment_root = root
                self._equipment_roots[equipment] = root

    @contextmanager
    def using_equipment(self, equipment):
        selected = self._equipment.set(equipment or '')
        snapshot = self._snapshot.set(None)
        chamber = self._scope.set(None)
        try:
            yield
        finally:
            self._scope.reset(chamber); self._snapshot.reset(snapshot); self._equipment.reset(selected)

    @contextmanager
    def candidate(self, engine):
        snapshot = self._snapshot.set(engine)
        chamber = self._scope.set(None)
        try:
            yield
        finally:
            self._scope.reset(chamber); self._snapshot.reset(snapshot)

    def assign(self, equipment, path, persist):
        with self._switch_lock:
            if self._equipment_busy(equipment):
                raise ValueError('이 설비의 검사·리포트 작업 완료 후 모델을 변경하세요.')
            engine = type(self._root)(); engine.selected = Path(path); engine.load()
            if not engine.ready or engine.error:
                raise ValueError(engine.error or '모델을 불러오지 못했습니다.')
            if self._equipment_busy(equipment):
                raise ValueError('이 설비의 검사가 시작되어 모델 변경을 보류했습니다.')
            with self.candidate(engine):
                persist(engine)
            engine._equipment_root = engine
            for child in engine.chamber_engines.values():
                child._equipment_root = engine
            self._equipment_roots[equipment] = engine
            return engine.info()

    def clear_equipment(self, equipment, persist):
        with self._switch_lock:
            if self._equipment_busy(equipment):
                raise ValueError('이 설비의 작업 완료 후 공통 모델로 변경하세요.')
            persist()
            self._equipment_roots.pop(equipment, None)
