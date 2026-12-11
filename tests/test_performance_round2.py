"""Freshness, compatibility and bounds for the second performance audit."""
import json
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest
from src.app import integrated_scores as scoring,score_scaling as scaling
from src.app.runtime_cache import JsonResponseCache


def digest_fixture(root,mixed=False):
    root.mkdir(parents=True,exist_ok=True)
    (root/'golden_meta.json').write_text('{"models":{"all":{"threshold":3,"combined_score_scaling":{"note":"표시"}}}}',encoding='utf-8')
    (root/'model.onnx').write_bytes(b'fixed-onnx-hash-fixture')
    (root/'ignored.txt').write_bytes(b'not-an-artifact')
    destination=root/'a' if mixed else root
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination/'stats.npz','w') as archive:
        archive.writestr(zipfile.ZipInfo('normal_mean.npy',(1980,1,1,0,0,0)),b'fixed-array-payload')
        archive.writestr(zipfile.ZipInfo('combined_score_scaling.npy',(1980,1,1,0,0,0)),b'display-only')
    if mixed:
        (root/'a.json').write_text('{"x":2}')
        (root/'Z.json').write_text('bad json')
    return root


@pytest.mark.parametrize('mixed',[False,True])
def test_all_hash_variants_match_preoptimization_goldens(tmp_path,mixed):
    expected=json.loads((Path(__file__).parent/'fixtures/perf_artifact_digest_golden.json').read_text())
    root=digest_fixture(tmp_path,mixed)
    assert scoring.artifact_digests(root)==expected[str(mixed)]
    # Non-artifact documents must not invalidate or enter any version hash.
    (root/'ignored.txt').write_text('changed unrelated document')
    assert scoring.artifact_digests(root)==expected[str(mixed)]


def test_artifact_signature_detects_inplace_change_with_restored_mtime(tmp_path):
    root=digest_fixture(tmp_path);path=root/'model.onnx';old=path.stat()
    before=scoring.artifact_digests(root);before_inference=scoring.inference_digest(root)
    path.write_bytes(path.read_bytes()[::-1])
    assert path.stat().st_size==old.st_size
    os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
    assert scoring.artifact_digests(root)!=before
    assert scoring.inference_digest(root)!=before_inference


def test_context_cache_refreshes_replacement_missing_invalid_and_detaches(tmp_path,monkeypatch):
    monkeypatch.setattr(scaling,'_CONTEXT_CACHE',JsonResponseCache(max_bytes=4096,max_entries=2))
    path=tmp_path/'score_scaling.json';calls=[];original=scaling.read
    monkeypatch.setattr(scaling,'read',lambda *args:(calls.append(1) or original(*args)))
    assert scaling.context(tmp_path,'step_time')['digest']=='missing'
    assert scaling.context(tmp_path,'step_time')['digest']=='missing' and len(calls)==1
    path.write_text('{"groups":{"all":{"combined_score_scaling":{"x":1}}}}')
    first=scaling.context(tmp_path,'step_time');first['groups']['all']['x']=100
    assert scaling.context(tmp_path,'step_time')['groups']['all']=={'x':1} and len(calls)==2
    replacement=tmp_path/'replacement';replacement.write_text('{"groups":{"all":{"combined_score_scaling":{"x":2}}}}');replacement.replace(path)
    assert scaling.context(tmp_path,'step_time')['groups']['all']=={'x':2}
    path.write_text('bad json');assert scaling.context(tmp_path,'step_time')['digest']=='invalid'
    path.unlink();assert scaling.context(tmp_path,'step_time')['digest']=='missing'
    assert len(scaling._CONTEXT_CACHE.entries)<=2 and scaling._CONTEXT_CACHE.size<=4096


def test_context_concurrent_misses_read_once(tmp_path,monkeypatch):
    monkeypatch.setattr(scaling,'_CONTEXT_CACHE',JsonResponseCache())
    (tmp_path/'golden_meta.json').write_text('{"models":{"all":{"combined_score_scaling":{"x":2}}}}')
    calls=[];original=scaling.read
    monkeypatch.setattr(scaling,'read',lambda *args:(calls.append(1) or original(*args)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(lambda _:scaling.context(tmp_path,'cylinder'),range(64)))
    assert len(calls)==1 and all(value==values[0] for value in values)
    values[0]['groups']['all']['x']=3
    assert values[1]['groups']['all']['x']==2


def test_shared_versions_reuse_metadata_and_keep_chambers_detached(tmp_path,monkeypatch):
    step=tmp_path/'보조모델/스텝시간';cyl=tmp_path/'보조모델/실린더';step.mkdir(parents=True);cyl.mkdir(parents=True)
    (step/'step_time_meta.json').write_text('{"models":{}}');(cyl/'golden_meta.json').write_text('{"models":{}}')
    calls=[];original=scaling.context
    monkeypatch.setattr(scaling,'context',lambda *args:(calls.append(args) or original(*args)))
    config={'_auxiliary_mode':'integrated','_tcn_roots':{f'DSV{i}':str(step) for i in range(1,7)}}
    result=scoring.versions(tmp_path,config)
    assert len(calls)<=4  # TCN, StepTime, cylinder plus a legacy loader context.
    result['DSV1']['normalization']['tcn']['groups']['added']={'x':1}
    assert 'added' not in result['DSV2']['normalization']['tcn']['groups']
    assert result['DSV1']['step_time']==result['DSV6']['step_time']


def test_different_metadata_files_can_load_concurrently(tmp_path,monkeypatch):
    monkeypatch.setattr(scaling,'_CONTEXT_CACHE',JsonResponseCache())
    roots=[tmp_path/'a',tmp_path/'b']
    for root in roots:
        root.mkdir();(root/'score_scaling.json').write_text('{"groups":{}}')
    barrier=threading.Barrier(2);original=scaling.read
    def synchronized(path):
        barrier.wait(timeout=3)
        return original(path)
    monkeypatch.setattr(scaling,'read',synchronized)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values=list(pool.map(lambda root:scaling.context(root,'step_time'),roots))
    assert values[0]==values[1] and not scaling._CONTEXT_FLIGHTS
