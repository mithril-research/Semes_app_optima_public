"""Cold-start status must be independent of the global history bootstrap."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import threading
import numpy as np
import pytest
from src.app import server as s
from src.app import chamber_status_store as store
from src.app.equipment_models import EquipmentEngineRouter


def write(path,now,equipment='A',score=.5,model='fixture'):
    path.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(wafer_id=path.stem,equipment=equipment,chamber='dsv1',recipe='R',model=model,
              ts=now.isoformat(),date=now.date().isoformat(),score=score,threshold=1.,verdict='NG' if score>=1 else 'OK',n_tp=100)
    np.savez_compressed(path,meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
    return meta


@pytest.fixture
def status_setup(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'ARCHIVE_DIR',tmp_path)
    monkeypatch.setattr(s,'ENGINE',EquipmentEngineRouter(s.Engine()))
    monkeypatch.setattr(s,'_model_id',lambda:'fixture')
    monkeypatch.setattr(s,'_registered_equipment_models',lambda:{})
    monkeypatch.setattr(s,'_display_rule',lambda:dict(mode='raw',bands={}))
    monkeypatch.setattr(s,'_overview_model_rows',lambda rows,mode:[dict(r,band='warn' if r['score']>=1 else 'ok',ratio_thr=r['score']) for r in rows])
    def forbidden(*args,**kwargs):raise AssertionError('status must never build/wait on global history')
    monkeypatch.setattr(s,'_hist_index_ensure',forbidden)
    monkeypatch.setattr(s,'_agg_cached',forbidden)
    monkeypatch.setattr(s,'_history_for_current_model',forbidden)
    return tmp_path


def scoped(root,stamp,eq='A',model='fixture'):
    return root/stamp.date().isoformat()/('model_'+hashlib.sha256(model.encode()).hexdigest()[:24])/('equipment_'+hashlib.sha256(eq.encode()).hexdigest()[:24])


def test_cold_start_opens_only_selected_equipment_recent_partition(status_setup,monkeypatch):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1);old=now-dt.timedelta(days=90)
    write(scoped(root,now)/'a.npz',now)
    write(scoped(root,now,'B')/'b.npz',now,'B')
    write(scoped(root,now,model='other')/'c.npz',now,model='other')
    for i in range(40):write(scoped(root,old)/f'old{i}.npz',old)
    loads=[];original=np.load
    def tracked(path,*a,**kw):loads.append(Path(path));return original(path,*a,**kw)
    monkeypatch.setattr(np,'load',tracked)
    result=s.api_chamber_status('A')
    assert result['hour']['total']==1 and loads==[scoped(root,now)/'a.npz']
    loads.clear()
    # No in-memory status cache: a fresh request reuses the portable SQLite index.
    assert s.api_chamber_status('A')['hour']['total']==1 and not loads


def test_replacement_deletion_and_writer_publication(status_setup,monkeypatch):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1);path=scoped(root,now)/'a.npz'
    meta=write(path,now)
    assert s.api_chamber_status('A')['hour']['bad']==0
    write(path,now,score=2)
    assert s.api_chamber_status('A')['hour']['bad']==1
    path.unlink();assert s.api_chamber_status('A')['hour']['total']==0
    meta=write(path,now,score=.5)
    store.publish(path,s._archive_history_row(meta,path))
    def forbidden(*args,**kwargs):raise AssertionError('writer metadata must avoid reopening NPZ')
    monkeypatch.setattr(np,'load',forbidden)
    assert s.api_chamber_status('A')['hour']['total']==1


def test_midnight_legacy_flat_and_equipment_ownership(status_setup,monkeypatch):
    root=status_setup;now=dt.datetime(2026,12,4,0,20)
    write(root/'2026-12-03'/'legacy.npz',now-dt.timedelta(minutes=30))
    write(root/'2026-12-04'/'foreign.npz',now-dt.timedelta(minutes=5),'B')
    write(root/'2026-12-03'/'expired.npz',now-dt.timedelta(hours=2))
    rows=s._chamber_status_rows(now,'A')
    assert [r['wafer_id'] for r in rows]==['legacy']


def test_corrupt_npz_or_cache_does_not_hide_valid_status(status_setup):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1);directory=scoped(root,now)
    write(directory/'a.npz',now)
    (directory/'broken.npz').write_bytes(b'not a zip')
    (directory/store.DB_NAME).write_bytes(b'not sqlite')
    assert s.api_chamber_status('A')['hour']['total']==1


def test_global_history_lock_cannot_block_status(status_setup):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    write(scoped(root,now)/'a.npz',now)
    result=[];errors=[]
    def query():
        try:result.append(s.api_chamber_status('A'))
        except Exception as exc:errors.append(exc)
    with s._HIST_LOCK:
        thread=threading.Thread(target=query,daemon=True);thread.start();thread.join(3)
        assert not thread.is_alive(),'status waited on global history lock'
    assert not errors and result[0]['hour']['total']==1


def test_ordinary_per_tp_with_saved_lengths_never_uses_global_history(status_setup,monkeypatch):
    from types import SimpleNamespace
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    write(scoped(root,now)/'a.npz',now)
    s.ENGINE.root.model=SimpleNamespace()
    monkeypatch.setattr(s,'_display_rule',lambda:dict(mode='per_tp',ntp_estimate=True))
    monkeypatch.setattr(s,'_relive_rows',lambda rows:rows)
    assert s.api_chamber_status('A')['hour']['total']==1


def test_read_only_cache_falls_back_to_metadata_without_breaking_status(status_setup,monkeypatch):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    write(scoped(root,now)/'a.npz',now)
    def denied(*args,**kwargs):raise store.sqlite3.OperationalError('read-only')
    monkeypatch.setattr(store.sqlite3,'connect',denied)
    assert s.api_chamber_status('A')['hour']['total']==1


def test_actual_archive_writer_publishes_cache_before_first_status(status_setup,monkeypatch):
    from src.app import persisted_trends
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1);path=scoped(root,now)/'a.npz'
    meta=write(path,now)
    monkeypatch.setattr(persisted_trends,'persist_arrays',lambda *args:None)
    arrays={'meta_json':np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)}
    s._atomic_savez(path,arrays)
    def forbidden(*args,**kwargs):raise AssertionError('published archive must not reopen NPZ')
    monkeypatch.setattr(np,'load',forbidden)
    assert s.api_chamber_status('A')['hour']['total']==1


def test_case_normalization_matches_existing_equipment_filters(status_setup):
    root=status_setup;now=dt.datetime.now()-dt.timedelta(seconds=1)
    write(scoped(root,now)/'a.npz',now,equipment='a')
    result=s.api_chamber_status('a')
    assert result['equipment']=='A' and result['hour']['total']==1
