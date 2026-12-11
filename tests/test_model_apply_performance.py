"""Reuse verified models without skipping validation after artifacts change."""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_full_analysis_cache import load


def probe_namespace():
    signature = ['v1']
    saved = {}
    spawned = []
    result = [('ok', 'onnx')]

    class Process:
        exitcode = 0
        def __init__(self, **kwargs):
            spawned.append(kwargs)
        def start(self): pass
        def join(self, timeout): pass
        def is_alive(self): return False

    context = SimpleNamespace(Queue=lambda: SimpleNamespace(empty=lambda: False, get=lambda: result[0]), Process=Process)
    ns = dict(Path=Path, time=time, os=SimpleNamespace(environ={}),
              has_chamber_layout=lambda path: False,
              _model_sig=lambda path: signature[0], _load_app_config=lambda: saved,
              _probe_supported=lambda: True, _probe_model_worker=lambda *args: None,
              _PROBE_LOCK=threading.Lock(), _PROBE_CACHE={}, _PROBE_OK_TTL=600, _PROBE_ERR_TTL=60)
    load({'_probe_model_dir'}, ns)
    return ns, signature, saved, spawned, result, SimpleNamespace(get_context=lambda mode: context)


def test_persisted_success_skips_process_startup(tmp_path):
    ns, signature, saved, spawned, result, mp = probe_namespace()
    saved['model_probe_ok'] = signature[0]
    def forbidden():
        raise AssertionError('verified model must not start even the canary process')
    ns['_probe_supported'] = forbidden
    assert ns['_probe_model_dir'](str(tmp_path)) == (True, '')
    assert not spawned


def test_changed_artifacts_in_same_folder_invalidate_probe_cache(tmp_path):
    ns, signature, saved, spawned, result, mp = probe_namespace()
    with patch.dict(sys.modules, {'multiprocessing': mp}):
        assert ns['_probe_model_dir'](str(tmp_path)) == (True, '')
        assert ns['_probe_model_dir'](str(tmp_path)) == (True, '')
        assert len(spawned) == 1
        signature[0] = 'v2'
        result[0] = ('err', 'changed model cannot load')
        assert ns['_probe_model_dir'](str(tmp_path))[0] is False
        assert len(spawned) == 2
        assert ns['_probe_model_dir'](str(tmp_path))[0] is False
        assert len(spawned) == 2


def test_current_unchanged_model_reuses_loaded_engine_and_restored_history(tmp_path):
    signature = ['same']
    selected, restored, invalidated = [], [], []
    root = SimpleNamespace(art=tmp_path, ready=True, _loaded_model_sig='same', info=lambda: {'ready': True})
    engine = SimpleNamespace(root=root, _switch_lock=threading.RLock(),
                             select=lambda path: selected.append(path) or {'ready': True})
    ns = dict(Path=Path, time=time, ENGINE=engine, STATE={'results': []}, AUTOPILOT=None,
              _has_model=lambda path: True, _probe_model_dir=lambda path: (True, ''),
              _model_sig=lambda path: signature[0], _add_custom_dir=lambda path: None,
              _invalidate_ok_bands=lambda: invalidated.append(True),
              _restore_model_results=lambda force: restored.append(force) or 4,
              SelectReq=SimpleNamespace)
    load({'api_model_select'}, ns)
    reply = ns['api_model_select'](SimpleNamespace(dir=str(tmp_path)))
    assert reply['restored_results'] == 4
    assert reply['apply_timings']['reused'] is True
    assert not selected and restored == [False] and not invalidated
    # Same folder with modified files still performs actual loading and restoration.
    signature[0] = 'changed'
    reply = ns['api_model_select'](SimpleNamespace(dir=str(tmp_path)))
    assert reply['apply_timings']['reused'] is False
    assert len(selected) == 1 and restored == [False, True] and invalidated == [True]
