"""Equipment-local auxiliary assignments route inference and score status independently."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from fastapi.testclient import TestClient
from src.app import server
from src.app.equipment_models import EquipmentAuxiliaryStore, EquipmentEngineRouter, EquipmentModelStore
from src.app.equipment_dashboard import EquipmentRegistry
from src.app.overview_sessions import OverviewViewStore


@pytest.fixture
def setup(tmp_path,monkeypatch):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    for n,key in enumerate(('A','B')):registry.register(n,key,'설비 '+key)
    busy=set();engine=EquipmentEngineRouter(server.Engine(),equipment_busy=lambda key:key in busy)
    store=EquipmentAuxiliaryStore(tmp_path/'auxiliary.json')
    monkeypatch.setattr(server,'ENGINE',engine)
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'EQUIPMENT_MODELS',EquipmentModelStore(tmp_path/'models.json'))
    monkeypatch.setattr(server,'EQUIPMENT_AUXILIARY',store)
    monkeypatch.setattr(server,'OVERVIEW_VIEWS',OverviewViewStore(tmp_path/'views'))
    monkeypatch.setattr(server,'_WRITABLE',tmp_path)
    common={'step_time_artifacts_root':'common-time','cylinder_artifacts_root':'common-cylinder','step_time_by_chamber':{'DSV1':'common-override'}}
    monkeypatch.setattr(server,'_load_app_config',lambda:dict(common))
    for key in ('A','B'):
        for kind,filename in (('time','step_time_meta.json'),('cylinder','golden_meta.json')):
            folder=tmp_path/(key+'-'+kind);folder.mkdir();(folder/filename).write_text('{}')
    return store,engine,busy,TestClient(server.app),common


def body(tmp_path,key):return {'step_time':str(tmp_path/(key+'-time')),'cylinder':str(tmp_path/(key+'-cylinder'))}


def test_paths_persist_and_common_fallback_is_per_kind(setup,tmp_path):
    store,engine,busy,client,common=setup
    for key in ('A','B'):
        assert client.put('/api/equipment-auxiliary-models/'+key,json=body(tmp_path,key)).status_code==200
    assert EquipmentAuxiliaryStore(store.path).load()==store.load()
    assert client.get('/api/equipment-auxiliary-models/A').json()['paths']==body(tmp_path,'A')
    before_b=store.load()['B']
    assert client.put('/api/equipment-auxiliary-models/A',json={'cylinder':body(tmp_path,'A')['cylinder']}).status_code==200
    with engine.using_equipment('A'):
        config=server._auxiliary_config()
        assert config['step_time_artifacts_root']=='common-time'
        assert config['step_time_by_chamber']==common['step_time_by_chamber']
        assert config['cylinder_artifacts_root']==body(tmp_path,'A')['cylinder']
    assert store.load()['B']==before_b
    assert client.put('/api/equipment-auxiliary-models/A',json={}).status_code==200
    assert 'A' not in store.load() and store.load()['B']==before_b


def test_parallel_scopes_and_integrated_vs_dsv_paths(setup,tmp_path):
    store,engine,busy,client,common=setup
    for key in ('A','B'):assert client.put('/api/equipment-auxiliary-models/'+key,json=body(tmp_path,key)).status_code==200
    def routed(key):
        with engine.using_equipment(key):
            config=server._auxiliary_config()
            assert 'step_time_by_chamber' not in config
            return server.ISCORE.paths(tmp_path,config,'DSV1')
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(routed,['A','B']))==[(tmp_path/'A-time',tmp_path/'A-cylinder'),(tmp_path/'B-time',tmp_path/'B-cylinder')]
    with engine.using_equipment('B'):
        config=server._equipment_auxiliary_config();config['_auxiliary_mode']='per_chamber'
        assert server.ISCORE.paths(tmp_path,config,'DSV2')==(tmp_path/'B-time'/'DSV2',tmp_path/'B-cylinder'/'DSV2')
    assert common['step_time_by_chamber']=={'DSV1':'common-override'}


def test_shared_tcn_still_uses_each_equipment_auxiliary_for_status(setup,tmp_path,monkeypatch):
    store,engine,busy,client,common=setup
    for key in ('A','B'):client.put('/api/equipment-auxiliary-models/'+key,json=body(tmp_path,key))
    monkeypatch.setattr(server.ISCORE,'status_versions',lambda root,config:{'DSV1':{'step_time':config['step_time_artifacts_root']}})
    result=server._equipment_aux_versions([{'equipment':'A'},{'equipment':'B'}])
    assert result['A']['DSV1']['step_time']==str(tmp_path/'A-time')
    assert result['B']['DSV1']['step_time']==str(tmp_path/'B-time')
    assert not server.EQUIPMENT_MODELS.load()


def test_invalid_busy_and_failed_save_preserve_other_assignments(setup,tmp_path,monkeypatch):
    store,engine,busy,client,common=setup
    assert client.put('/api/equipment-auxiliary-models/A',json=body(tmp_path,'A')).status_code==200
    before=store.path.read_bytes()
    assert client.put('/api/equipment-auxiliary-models/UNKNOWN',json={}).status_code==400
    assert client.put('/api/equipment-auxiliary-models/A',json={'step_time':str(tmp_path/'missing')}).status_code==400
    assert client.put('/api/equipment-auxiliary-models/A',json={'step_time':str(tmp_path/'A-cylinder')}).status_code==400
    busy.add('A')
    assert client.put('/api/equipment-auxiliary-models/A',json={}).status_code==409
    assert store.path.read_bytes()==before
    # B remains configurable while A is inspecting.
    assert client.put('/api/equipment-auxiliary-models/B',json=body(tmp_path,'B')).status_code==200
    old=store.load()
    monkeypatch.setattr(store.cache,'write',lambda *args:(_ for _ in ()).throw(OSError('disk full')))
    assert client.put('/api/equipment-auxiliary-models/B',json={}).status_code==500
    assert store.load()==old


def test_dsv_and_legacy_shared_package_registration(setup,tmp_path):
    store,engine,busy,client,common=setup
    time=tmp_path/'dsv-time';(time/'DSV1').mkdir(parents=True);(time/'DSV1'/'step_time_meta.json').write_text('{}')
    cyl=tmp_path/'legacy-cylinder';(cyl/'통합모델').mkdir(parents=True);(cyl/'통합모델'/'golden_meta.json').write_text('{}')
    assert client.put('/api/equipment-auxiliary-models/A',json={'step_time':str(time),'cylinder':str(cyl)}).status_code==200


def test_real_inspection_batch_receives_only_active_equipment_paths(setup,tmp_path,monkeypatch):
    store,engine,busy,client,common=setup
    for key in ('A','B'):client.put('/api/equipment-auxiliary-models/'+key,json=body(tmp_path,key))
    monkeypatch.setattr(server,'_pause_gate',lambda:None)
    monkeypatch.setattr(server,'_result_for',lambda rec,auxiliary=False:{'chamber':'dsv1','_aux_input':{'wafer_id':rec['wafer_id']}})
    calls=[]
    def inspect_many(paths,results,root,config,**kwargs):
        calls.append((paths,config['step_time_artifacts_root'],config['cylinder_artifacts_root']))
        return [{'step_time':{'available':True}} for _ in paths]
    monkeypatch.setattr(server.ISCORE,'inspect_many',inspect_many)
    for key in ('A','B'):
        with engine.using_equipment(key):
            result=list(server._results_with_aux([{'wafer_id':key+'*wafer','source_path':key+'.log'}]))
            assert result[0][1]['score_components']['step_time']['available']
    assert calls==[(['A.log'],str(tmp_path/'A-time'),str(tmp_path/'A-cylinder')),(['B.log'],str(tmp_path/'B-time'),str(tmp_path/'B-cylinder'))]


def test_equipment_deletion_does_not_leave_auxiliary_paths_for_reused_id(setup,tmp_path,monkeypatch):
    store,engine,busy,client,common=setup
    for key in ('A','B'):client.put('/api/equipment-auxiliary-models/'+key,json=body(tmp_path,key))
    monkeypatch.setattr(server,'_cancel_for_path_change',lambda:None)
    assert client.delete('/api/equipment-dashboard/slots/0?equipment=A').status_code==200
    assert 'A' not in store.load() and 'B' in store.load()
    assert client.put('/api/equipment-dashboard/slots/0',json={'id':'A','name':'새 설비 A'}).status_code==200
    assert client.get('/api/equipment-auxiliary-models/A').json()['paths']=={'step_time':'','cylinder':''}
