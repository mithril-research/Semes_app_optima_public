"""Per-equipment assignments must isolate loaded engines, history and archives."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import threading
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.app import server
from src.app.equipment_models import EquipmentEngineRouter, EquipmentModelStore
from src.app.equipment_dashboard import EquipmentRegistry

_ACTUAL_READ_HISTORY = server._read_history
_ACTUAL_HIST_INDEX_ENSURE = server._hist_index_ensure


class FakeEngine(server.Engine):
    def load(self):
        self.art = Path(self.selected)
        if self.art.name == 'broken':
            self.error = 'broken model';return
        self.bundle_id = 'model-' + self.art.name
        self.model = SimpleNamespace(sensor_cols=['S_'+self.art.name], cfg=SimpleNamespace())
        self.error = None
    def info(self):
        return {'ready': self.ready, 'error': self.error, 'chamber_models': {}}


@pytest.fixture
def equipment_setup(tmp_path, monkeypatch):
    busy=set();router=EquipmentEngineRouter(FakeEngine(),equipment_busy=lambda e:e in busy)
    store=EquipmentModelStore(tmp_path/'assignments.json')
    registry=EquipmentRegistry(tmp_path/'registry.json')
    for index,key in enumerate(('A','B')):
        data=tmp_path/('data'+key);data.mkdir()
        registry.register(index,key,'설비 '+key,chamber_paths={'dsv1':str(data)})
        (tmp_path/key).mkdir()
    monkeypatch.setattr(server,'ENGINE',router)
    monkeypatch.setattr(server,'EQUIPMENT_MODELS',store)
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'_has_model',lambda path:True)
    monkeypatch.setattr(server,'_probe_model_dir',lambda path,**kwargs:(True,''))
    monkeypatch.setattr(server,'_list_models',lambda:[])
    monkeypatch.setattr(server,'_read_history',lambda:[])
    def indexed_fixture():
        from src.app.runtime_cache import HistoryIndex
        return HistoryIndex().get(dict(rows={i:r for i,r in enumerate(server._read_history())},revision=0))
    monkeypatch.setattr(server,'_indexed_history',indexed_fixture)
    monkeypatch.setattr(server,'_relive_rows',lambda rows:rows)
    monkeypatch.setattr(server,'ARCHIVE_DIR',tmp_path/'archives')
    return router,store,busy,TestClient(server.app)


def apply(client, tmp_path, key, model=None):
    return client.put('/api/equipment-models/'+key,json={'path':str(tmp_path/(model or key))})


def test_http_assignments_persist_and_scoped_gets_isolate_models(equipment_setup,tmp_path):
    router,store,busy,client=equipment_setup
    assert apply(client,tmp_path,'A').status_code==200
    assert apply(client,tmp_path,'B').status_code==200
    assert client.get('/api/equipment-models').json()['equipments'][0]['ready']
    assert client.get('/api/models?equipment=A').json()['current_dir']==str(tmp_path/'A')
    assert client.get('/api/models?equipment=B').json()['current_dir']==str(tmp_path/'B')
    assert not router._root.ready
    assert store.load()['A']['model_id']=='model-A'
    with server._equipment_model_scope('A'):first=server._view_model_id()
    with server._equipment_model_scope('B'):assert server._view_model_id()==first
    assert server._model_id()==first
    fresh=EquipmentEngineRouter(FakeEngine())
    for key,entry in EquipmentModelStore(store.path).load().items():fresh.register_unloaded(key,entry['path'],entry['model_id'])
    assert not fresh.any_ready
    with fresh.using_equipment('A'):
        assert not fresh.ready and fresh.art==tmp_path/'A' and fresh._history_identity=='model-A'


def test_failure_busy_and_clear_do_not_replace_other_equipment(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    assert apply(client,tmp_path,'A').status_code==200
    busy.add('A')
    assert apply(client,tmp_path,'A').status_code==409
    assert apply(client,tmp_path,'B').status_code==200
    assert client.delete('/api/equipment-models/A').status_code==409
    busy.clear();(tmp_path/'broken').mkdir()
    assert apply(client,tmp_path,'A','broken').status_code==409
    before=store.path.read_bytes();engine=router.for_equipment('A')
    monkeypatch.setattr(store,'save',lambda *a:(_ for _ in ()).throw(OSError('disk')))
    assert apply(client,tmp_path,'A','B').status_code==500
    assert router.for_equipment('A') is engine and store.path.read_bytes()==before


def test_clear_returns_only_that_equipment_to_common(equipment_setup,tmp_path):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    assert client.delete('/api/equipment-models/A').status_code==200
    assert router.for_equipment('A') is router._root
    assert router.for_equipment('B').bundle_id=='model-B' and set(store.load())=={'B'}
    assert apply(client,tmp_path,'NOT_REGISTERED','A').status_code==400
    assert apply(client,tmp_path,'A','missing').status_code==400


def test_contexts_pin_snapshots_and_concurrent_threads_are_independent(equipment_setup,tmp_path):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    gate=threading.Barrier(2)
    def read(key):
        with router.using_equipment(key),router.pinned():
            root=router.root;gate.wait(2)
            assert router.art==tmp_path/key
            child=FakeEngine();child._equipment_root=root
            with router.using(child):assert router.root is root
            assert router.root is root
            return router.bundle_id
    with ThreadPoolExecutor(2) as pool:assert list(pool.map(read,('A','B')))==['model-A','model-B']
    with router.using_equipment('A'),router.pinned():
        previous=router.root
        assert apply(client,tmp_path,'A','B').status_code==200
        assert router.root is previous
    with router.using_equipment('A'):assert router.bundle_id=='model-B'


def test_history_and_model_scoped_archives_follow_wafer_owner(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    rows=[dict(wafer_id=key+'_w',equipment=key,chamber='dsv1',date='2026-11-26',model='model-'+model) for key,model in [('A','A'),('A','B'),('B','A'),('B','B')]]
    monkeypatch.setattr(server,'_read_history',lambda:rows)
    assert {(r['equipment'],r['model']) for r in server._history_for_current_model()}=={('A','model-A'),('B','model-B')}
    for key in ('A','B'):
        with server._equipment_model_scope(key):
            assert [r['equipment'] for r in server._history_for_current_model()]==[key]
            path=server._archive_write_path('2026-11-26',key+'_w')
            np.savez(path,meta_json=np.frombuffer(json.dumps({'model':'model-'+key,'equipment':key}).encode(),dtype=np.uint8))
    for key in ('A','B'):
        path=server._archive_path('2026-11-26',key+'_w')
        assert path.is_file()
        with np.load(path) as archive:assert json.loads(archive['meta_json'].tobytes())['equipment']==key


def test_json_body_scope_reaches_manual_inspection(equipment_setup,monkeypatch,tmp_path):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    monkeypatch.setattr(server,'run_inspection',lambda folder,**kwargs:dict(n=1,results=[],chosen=router.bundle_id))
    assert client.post('/api/inspect',json={'equipment':'A'}).json()['chosen']=='model-A'
    assert client.post('/api/inspect',json={'equipment':'B'}).json()['chosen']=='model-B'


def test_actual_onnx_models_predict_differently_for_same_chamber(equipment_setup,tmp_path,monkeypatch):
    from test_chamber_models import make_model
    import onnx
    from onnx import numpy_helper
    _,store,busy,client=equipment_setup
    for key in ('A','B'):make_model(tmp_path/key,1)
    weights=tmp_path/'B'/'DSV1'/'tcn_forecasr.onnx'
    model=onnx.load(weights)
    for item in model.graph.initializer:
        if item.name=='factor':item.CopyFrom(numpy_helper.from_array(np.array([2.],dtype=np.float32),'factor'))
    onnx.save(model,weights)
    monkeypatch.setattr(server,'ENGINE',EquipmentEngineRouter(server.Engine()))
    monkeypatch.setattr(server,'_load_app_config',lambda:{})
    monkeypatch.setattr(server.RX,'_setup_font',lambda:None)
    results={};ids={}
    for key in ('A','B'):
        assert apply(client,tmp_path,key).status_code==200
        with server._equipment_model_scope(key):
            child=server.ENGINE.for_chamber('dsv1')
            rec=dict(wafer_id=key+'*w',equipment=key,chamber='dsv1',recipe='x',sensors=np.full((4,1),5.),sensor_cols=['P1'],io=np.ones((4,1)),io_cols=['IO1'],step=np.ones(4,dtype=int))
            results[key]=child.model.predict(rec)
            ids[key]=server._model_id()
            assert server._engine_for_wafer(rec['wafer_id'],rec) is child
    np.testing.assert_allclose(results['A'],1.)
    np.testing.assert_allclose(results['B'],2.)
    assert ids['A']!=ids['B']


def test_option_metadata_and_batch_membership_are_equipment_isolated(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    rows=[dict(wafer_id=key+'_w',equipment=key,recipe='recipe-'+key,date='2026-11-26',ts='2026-11-26T12:00:00',chamber='dsv1',model='model-'+key) for key in ('A','B')]
    monkeypatch.setattr(server,'_read_history',lambda:rows)
    for key in ('A','B'):
        with server._equipment_model_scope(key):
            assert server._current_history_wafer_ids()==frozenset([key+'_w'])
            assert server.api_overview_options(rng='all')['recipes']==['recipe-'+key]


def test_dashboard_lists_explicit_registration_without_history_or_path_checks(monkeypatch,tmp_path):
    calls=[];checked=[]
    class Registry:
        def load(self):return dict(slots=[dict(id='A',name='A',data_path=str(tmp_path))]+[None]*8)
        def folder(self,entry):return __import__('pathlib').Path(entry['data_path'])
        def chamber_paths(self,entry,check_exists=True):calls.append(check_exists);return {'dsv1':str(tmp_path/'DSV1'),'dsv2':''}
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',Registry())
    def forbidden():raise AssertionError('registration listing must not read history')
    monkeypatch.setattr(server,'_indexed_history',forbidden)
    monkeypatch.setattr(server,'_read_history',forbidden)
    monkeypatch.setattr(server,'_exists_bounded',lambda path:checked.append(str(path)) or True)
    result=server.api_equipment_dashboard()
    assert result['equipment_choices']==[] and calls==[False]
    assert checked==[]
    assert result['slots'][0]['chamber_paths']['dsv1']==str(tmp_path/'DSV1')


def test_orphan_assignments_are_not_restored_into_runtime_or_identity(equipment_setup,tmp_path):
    router,store,busy,client=equipment_setup
    store.save('OLD',{'path':str(tmp_path/'OLD'),'model_id':'old-model'})
    with server._equipment_model_scope(''):
        assert 'OLD' not in router._equipment_roots
        assert server._view_model_id()==server._model_id()
    with server._equipment_model_scope('OLD'):
        assert router.root is router._root
    assert [e['equipment'] for e in client.get('/api/equipment-models').json()['equipments']]==['A','B']


def test_delete_and_reregister_does_not_restore_previous_models(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    monkeypatch.setattr(server,'_cancel_for_path_change',lambda:None)
    monkeypatch.setattr(server,'OVERVIEW_VIEWS',server.OverviewViewStore(tmp_path/'views'))
    from src.app.equipment_models import EquipmentAuxiliaryStore
    monkeypatch.setattr(server,'EQUIPMENT_AUXILIARY',EquipmentAuxiliaryStore(tmp_path/'aux.json'))
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    old_b=router.for_equipment('B')
    response=client.delete('/api/equipment-dashboard/slots/0?equipment=A')
    assert response.status_code==200
    assert 'A' not in store.load() and 'A' not in router._equipment_roots
    # Old leftover configuration from an earlier version must not attach on fresh registration.
    store.save('A',{'path':str(tmp_path/'A'),'model_id':'model-A'})
    response=client.put('/api/equipment-dashboard/slots/0',json={'id':'A','name':'new A'})
    assert response.status_code==200
    assert 'A' not in store.load() and 'A' not in router._equipment_roots
    assert router.for_equipment('B') is old_b and store.load()['B']['model_id']=='model-B'
    assert sum(bool(e) for e in response.json()['slots'])==2


def test_replacing_equipment_clears_only_previous_model(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    monkeypatch.setattr(server,'_cancel_for_path_change',lambda:None)
    monkeypatch.setattr(server,'OVERVIEW_VIEWS',server.OverviewViewStore(tmp_path/'views'))
    from src.app.equipment_models import EquipmentAuxiliaryStore
    monkeypatch.setattr(server,'EQUIPMENT_AUXILIARY',EquipmentAuxiliaryStore(tmp_path/'aux.json'))
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    response=client.put('/api/equipment-dashboard/slots/0',json={'id':'C','name':'C'})
    assert response.status_code==200
    assert set(store.load())=={'B'} and set(router._equipment_roots)=={'B'}


def test_repeated_delete_of_empty_slot_cannot_clear_another_registered_model(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    assert apply(client,tmp_path,'B').status_code==200
    before=router.for_equipment('B')
    monkeypatch.setattr(server,'_cancel_for_path_change',lambda:None)
    response=client.delete('/api/equipment-dashboard/slots/8?equipment=B')
    assert response.status_code==200
    assert router.for_equipment('B') is before and 'B' in store.load()


def test_shared_file_and_same_model_keep_both_equipment_archives_and_history(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    monkeypatch.setattr(server,'_read_history',_ACTUAL_READ_HISTORY)
    monkeypatch.setattr(server,'_hist_index_ensure',_ACTUAL_HIST_INDEX_ENSURE)
    for key in ('A','B'):assert apply(client,tmp_path,key,'A').status_code==200
    monkeypatch.setattr(server,'_HIST_IDX',dict(built=True,rows={},by_stem={},sorted=None,revision=0))
    monkeypatch.setattr(server,'_end_ts_and_date',lambda wid:('2026-11-30T12:00:00','2026-11-30'))
    monkeypatch.setattr(server,'_lot_of',lambda wid:'lot')
    monkeypatch.setattr(server,'_chamber',lambda wid:'dsv1')
    result=dict(wafer_id='shared',chamber='dsv1',recipe='R',score=.5,verdict='OK',threshold=1)
    paths={}
    auto=object.__new__(server.AutoPilot);auto._equipment_states={}
    with router.using_equipment('A'):
        server._append_history([result])
        paths['A']=server._archive_write_path('2026-11-30','shared')
        np.savez(paths['A'],meta_json=np.frombuffer(json.dumps(server._hist_entry(result,server._model_id())).encode(),dtype=np.uint8))
        assert auto._is_processed('shared')
    with router.using_equipment('B'):
        assert not auto._is_processed('shared')
        server._append_history([result])
        paths['B']=server._archive_write_path('2026-11-30','shared')
        np.savez(paths['B'],meta_json=np.frombuffer(json.dumps(server._hist_entry(result,server._model_id())).encode(),dtype=np.uint8))
        assert auto._is_processed('shared')
    assert paths['A']!=paths['B'] and all(path.is_file() for path in paths.values())
    assert {row['equipment'] for row in server._read_history()}=={'A','B'}
    server._HIST_IDX['built']=False;server._hist_index_ensure()
    assert {row['equipment'] for row in server._read_history()}=={'A','B'}
    for key in ('A','B'):
        with router.using_equipment(key):assert server._archive_path('2026-11-30','shared')==paths[key]


def test_equipment_scoped_archive_reads_own_legacy_file_only(equipment_setup,tmp_path):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key,'A').status_code==200
    with router.using_equipment('A'):
        scoped=server._archive_write_path('2026-11-30','shared')
        legacy=scoped.parent.parent/scoped.name
        meta=dict(wafer_id='shared',equipment='A',model=server._model_id())
        np.savez(legacy,meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
        assert server._archive_path_current('2026-11-30','shared')==legacy
    with router.using_equipment('B'):
        path=server._archive_path_current('2026-11-30','shared')
        assert path!=legacy and not path.exists()
