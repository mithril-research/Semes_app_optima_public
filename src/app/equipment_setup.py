"""Durable, explicitly resumed equipment setup; no automatic model application."""
import threading
from pathlib import Path
from copy import deepcopy
from src.app.runtime_cache import JsonFileCache


class SetupFailure(Exception):
    def __init__(self, state, cause):
        super().__init__(str(cause))
        self.state, self.cause = state, cause


class EquipmentSetupStore:
    def __init__(self, path):
        self.path = Path(path)
        self.cache = JsonFileCache()
        self.lock = threading.RLock()

    def get(self, slot):
        with self.lock:
            return self.cache.read(self.path).get(str(slot))

    def _save(self, slot, state):
        data = self.cache.read(self.path)
        data[str(slot)] = deepcopy(state)
        self.cache.write(self.path, data)

    def run(self, slot, desired, original, build_steps):
        # Serialize setup mutations, including the durable checkpoints. Inspection
        # and unrelated read APIs do not acquire this lock.
        with self.lock:
            state = self.get(slot)
            if not state or state['desired'] != desired:
                retained = []
                if state and state['desired']['id'] == desired['id']:
                    previous = state['desired']
                    if 'registration' not in state['completed']:
                        original = state['original']  # A failed cleanup still needs its original owner.
                    if ('registration' in state['completed'] and all(previous[k] == desired[k]
                            for k in ('id', 'name', 'data_path', 'chamber_paths'))):
                        retained.append('registration')
                        if 'model' in state['completed'] and previous['model_path'] == desired['model_path']:
                            retained.append('model')
                            if ('auxiliary' in state['completed'] and all(previous[k] == desired[k]
                                    for k in ('step_time', 'cylinder'))):
                                retained.append('auxiliary')
                state = dict(desired=deepcopy(desired), original=deepcopy(original),
                             completed=retained, status='pending', step='registration', error='')
            try:
                self._save(slot, state)  # No mutation before the recovery intent is durable.
                steps = build_steps(state)
                for index, (name, apply, still_applied) in enumerate(steps):
                    if name in state['completed'] and still_applied():
                        continue
                    upstream = {step[0] for step in steps[:index]}
                    state['completed'] = [step for step in state['completed'] if step in upstream]
                    state.update(step=name, status='saving', error='')
                    self._save(slot, state)
                    apply()
                    if name not in state['completed']:
                        state['completed'].append(name)
                    self._save(slot, state)
                state.update(status='complete', step='', error='')
                self._save(slot, state)
                return deepcopy(state)
            except Exception as error:
                cause = getattr(error, 'detail', None) or str(error)
                if isinstance(cause, dict):
                    cause = cause.get('message', '설정 저장 중 오류가 발생했습니다.')
                state.update(status='partial' if state['completed'] else 'failed', error=str(cause))
                try:
                    self._save(slot, state)
                except OSError:
                    pass  # The previous durable intent is still resumable.
                raise SetupFailure(deepcopy(state), error) from error
