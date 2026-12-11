"""Durable partial setup, explicit retry, and idempotent successful stages."""
from types import SimpleNamespace
from pathlib import Path
import pytest
from fastapi import HTTPException
from src.app import server as s
from src.app.equipment_setup import EquipmentSetupStore
from src.app.equipment_dashboard import EquipmentRegistry
from src.app.equipment_models import EquipmentModelStore, EquipmentAuxiliaryStore


@pytest.fixture
def setup(tmp_path,monkeypatch):
    from src.app.chamber_models import EngineRouter
    from src.app.equipment_models import EquipmentEngineRouter
    registry=EquipmentRegistry(tmp_path/'registry.json')
    monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(s,'EQUIPMENT_MODELS',EquipmentModelStore(tmp_path/'models.json'))
    monkeypatch.setattr(s,'EQUIPMENT_AUXILIARY',EquipmentAuxiliaryStore(tmp_path/'aux.json'))
    monkeypatch.setattr(s,'EQUIPMENT_SETUP',EquipmentSetupStore(tmp_path/'setup.json'))
    root=s.Engine();monkeypatch.setattr(s,'ENGINE',EquipmentEngineRouter(root))
    monkeypatch.setattr(s,'_cancel_for_path_change',lambda:None)
    monkeypatch.setattr(s,'OVERVIEW_VIEWS',SimpleNamespace(delete=lambda owner:None))
    calls=[]
    def apply(owner,req):
        calls.append(('model',owner))
        s.EQUIPMENT_MODELS.save(owner,dict(path=req.path,model_id='m'))
        s.ENGINE._equipment_roots[owner]=SimpleNamespace(ready=True)
        return dict(equipment=owner,path=req.path,ready=True)
    def aux(owner,req):
        calls.append(('auxiliary',owner))
        s.EQUIPMENT_AUXILIARY.save(owner,{k:getattr(req,k) for k in ['step_time','cylinder']})
        return dict(saved=True)
    monkeypatch.setattr(s,'api_equipment_model_apply',apply)
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',aux)
    monkeypatch.setattr(s,'_path_store',str);monkeypatch.setattr(s,'_path_load',Path)
    desired=s.EquipmentSetupReq(id='A',name='A name',chamber_paths={'dsv1':str(tmp_path/'data')},
        model_path=str(tmp_path/'model'),step_time=str(tmp_path/'time'),cylinder=str(tmp_path/'cylinder'))
    return desired,calls


def test_aux_failure_resumes_after_restart_without_reapplying_model(setup,monkeypatch):
    req,calls=setup;apply=s.api_equipment_auxiliary_save
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('disk failure')))
    with pytest.raises(HTTPException) as failed:s.api_equipment_setup(0,req)
    state=failed.value.detail['setup']
    assert state['completed']==['registration','model'] and state['step']=='auxiliary'
    assert s.EQUIPMENT_REGISTRY.load()['slots'][0]['id']=='A'
    monkeypatch.setattr(s,'EQUIPMENT_SETUP',EquipmentSetupStore(s.EQUIPMENT_SETUP.path))
    assert s.api_equipment_setup_state(0)['setup']['desired']['cylinder']==req.cylinder
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',apply)
    result=s.api_equipment_setup(0,req)
    assert result['setup']['status']=='complete'
    assert calls==[('model','A'),('auxiliary','A')]
    assert s.api_equipment_setup_state(0)['setup'] is None


def test_cleanup_failure_after_registry_write_is_retried(setup,monkeypatch):
    req,calls=setup;discard=s._discard_equipment_model;count=[]
    def fail_once(owner):
        count.append(owner)
        if len(count)==1:raise OSError('cleanup failure')
        return discard(owner)
    monkeypatch.setattr(s,'_discard_equipment_model',fail_once)
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    assert s.EQUIPMENT_REGISTRY.load()['slots'][0]['id']=='A'
    assert s.EQUIPMENT_SETUP.get(0)['completed']==[]
    assert s.api_equipment_setup(0,req)['setup']['status']=='complete'
    assert len(count)>=2


def test_lost_checkpoint_after_model_save_does_not_reload_model(setup,monkeypatch):
    req,calls=setup;save=s.EQUIPMENT_SETUP._save;failed=[]
    def checkpoint(slot,state):
        if state['completed']==['registration','model'] and not failed:
            failed.append(True);raise OSError('checkpoint interrupted')
        return save(slot,state)
    monkeypatch.setattr(s.EQUIPMENT_SETUP,'_save',checkpoint)
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    assert s.api_equipment_setup(0,req)['setup']['status']=='complete'
    assert calls.count(('model','A'))==1


def test_changed_model_rechecks_applied_state_on_resume(setup,monkeypatch):
    req,calls=setup;aux=s.api_equipment_auxiliary_save
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('fail')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    s.EQUIPMENT_MODELS.save('A',dict(path='/different',model_id='other'))
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',aux)
    s.api_equipment_setup(0,req)
    assert calls.count(('model','A'))==2


def test_other_equipment_slot_cannot_be_overwritten_by_stale_retry(setup,monkeypatch):
    req,calls=setup;aux=s.api_equipment_auxiliary_save
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('fail')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    s.EQUIPMENT_REGISTRY.register(0,'B','B')
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',aux)
    with pytest.raises(HTTPException) as failure:s.api_equipment_setup(0,req)
    assert failure.value.status_code==409
    assert s.EQUIPMENT_REGISTRY.load()['slots'][0]['id']=='B'


def test_initial_journal_failure_does_not_register(setup,monkeypatch):
    req,calls=setup
    monkeypatch.setattr(s.EQUIPMENT_SETUP,'_save',lambda *args:(_ for _ in ()).throw(OSError('read only')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    assert s.EQUIPMENT_REGISTRY.load()['slots'][0] is None and calls==[]


def test_blank_models_and_duplicate_setup_do_not_duplicate_registration(setup):
    req,calls=setup
    req.model_path=req.step_time=req.cylinder=''
    first=s.api_equipment_setup(0,req);second=s.api_equipment_setup(0,req)
    assert first['slots']==second['slots'] and calls==[]
    assert len([entry for entry in second['slots'] if entry])==1


def test_finalization_failure_retries_without_reapplying_saved_configuration(setup,monkeypatch):
    req,calls=setup
    def delete(owner):
        if s.EQUIPMENT_SETUP.get(0)['step']=='finalize':raise OSError('view file locked')
    monkeypatch.setattr(s,'OVERVIEW_VIEWS',SimpleNamespace(delete=delete))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    assert s.EQUIPMENT_SETUP.get(0)['completed']==['registration','model','auxiliary']
    monkeypatch.setattr(s,'OVERVIEW_VIEWS',SimpleNamespace(delete=lambda owner:None))
    s.api_equipment_setup(0,req)
    assert calls==[('model','A'),('auxiliary','A')]


def test_completed_retry_skips_registry_write_and_model_reload(setup,monkeypatch):
    req,calls=setup
    s.api_equipment_setup(0,req)
    monkeypatch.setattr(s,'api_equipment_register',lambda *args:(_ for _ in ()).throw(AssertionError('registered again')))
    assert s.api_equipment_setup(0,req)['setup']['status']=='complete'
    assert calls==[('model','A'),('auxiliary','A')]


def test_http_partial_status_and_resume(setup,monkeypatch):
    from fastapi.testclient import TestClient
    req,calls=setup;apply=s.api_equipment_auxiliary_save;client=TestClient(s.app)
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('locked')))
    body=req.model_dump() if hasattr(req,'model_dump') else req.dict()
    response=client.put('/api/equipment-setup/0',json=body)
    assert response.status_code==500 and response.json()['detail']['code']=='equipment_setup_incomplete'
    saved=client.get('/api/equipment-setup/0').json()
    assert saved['supported'] and saved['setup']['completed']==['registration','model']
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',apply)
    assert client.put('/api/equipment-setup/0',json=body).json()['setup']['status']=='complete'
    assert calls.count(('model','A'))==1


def test_correcting_failed_auxiliary_path_retains_registered_model(setup,monkeypatch):
    req,calls=setup;aux=s.api_equipment_auxiliary_save
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('wrong folder')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    req.cylinder+='_corrected'
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',aux)
    assert s.api_equipment_setup(0,req)['setup']['status']=='complete'
    assert calls==[('model','A'),('auxiliary','A')]


def test_failed_reapplication_is_not_reported_as_completed(setup,monkeypatch):
    req,calls=setup;aux=s.api_equipment_auxiliary_save
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('aux fail')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    s.EQUIPMENT_MODELS.save('A',dict(path='/different',model_id='other'))
    monkeypatch.setattr(s,'api_equipment_model_apply',lambda *args:(_ for _ in ()).throw(OSError('model fail')))
    with pytest.raises(HTTPException) as failure:s.api_equipment_setup(0,req)
    state=failure.value.detail['setup']
    assert state['completed']==['registration'] and state['step']=='model'


def test_concurrent_change_is_not_reported_as_complete(setup,monkeypatch):
    req,calls=setup;aux=s.api_equipment_auxiliary_save
    def changed(owner,request):
        aux(owner,request)
        s.EQUIPMENT_REGISTRY.register(0,'A','changed by another request',chamber_paths=req.chamber_paths)
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',changed)
    with pytest.raises(HTTPException) as failure:s.api_equipment_setup(0,req)
    assert failure.value.status_code==409
    assert failure.value.detail['setup']['step']=='finalize'
    assert failure.value.detail['setup']['status']!='complete'


def test_deleted_or_replaced_slot_does_not_restore_old_draft(setup,monkeypatch):
    req,calls=setup
    monkeypatch.setattr(s,'api_equipment_auxiliary_save',lambda *args:(_ for _ in ()).throw(OSError('fail')))
    with pytest.raises(HTTPException):s.api_equipment_setup(0,req)
    s.EQUIPMENT_REGISTRY.remove(0,'A')
    assert s.api_equipment_setup_state(0)['setup'] is None
    s.EQUIPMENT_REGISTRY.register(0,'B','new equipment')
    assert s.api_equipment_setup_state(0)['setup'] is None
