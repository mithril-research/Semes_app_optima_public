"""Overview cache token follows data content and active score contracts."""
import ast
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace


def test_token_changes_for_same_count_reinspection_model_and_auxiliary_updates():
    tree = ast.parse(Path('src/app/server.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'api_overview_revision')
    fn.decorator_list = []
    history = dict(epoch='server-a', revision=1)
    contract = ['model-a', 'threshold-a']
    auxiliary = {'DSV1': {'cylinder': 'a'}}
    ns = dict(_hist_index_ensure=lambda: None, _HIST_LOCK=threading.Lock(), _HIST_IDX=history,
              _agg_sig=lambda: list(contract), IDENTITY='equipment-a', hashlib=hashlib, json=json,
              _overview_versions=lambda:auxiliary,ISCORE=SimpleNamespace(status_versions=lambda *a: auxiliary), _WRITABLE=Path('/tmp'),
              _auxiliary_config=lambda: {})
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<overview-revision>', 'exec'), ns)
    token = ns['api_overview_revision']
    previous = token()
    assert token() == previous
    for change in (lambda: history.update(revision=2), lambda: history.update(epoch='server-b'),
                   lambda: contract.__setitem__(0, 'model-b'), lambda: contract.__setitem__(1, 'threshold-b'),
                   lambda: auxiliary['DSV1'].update(cylinder='b'), lambda: ns.update(IDENTITY='equipment-b')):
        change()
        current = token()
        assert current != previous
        previous = current
