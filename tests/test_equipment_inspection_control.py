"""Equipment stop/pause must not cancel another equipment or restart stale work."""
import threading
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from src.app import server
from src.app.equipment_dashboard import EquipmentRegistry
from src.app.inspection_control import InspectionControl


@pytest.fixture
def setup_control(tmp_path,monkeypatch):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    for index,key in enumerate(('A','B')):
        path=tmp_path/key;path.mkdir()
        registry.register(index,key,'설비 '+key,chamber_paths={'dsv1':str(path)})
        registry.set_inspection_enabled(key, True)
    control=InspectionControl()
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'INSPECTION_CONTROL',control)
    monkeypatch.setattr(server,'STATE',{'results':[]})
    monkeypatch.setattr(server,'AUTOPILOT',None)
    monkeypatch.setattr(server,'_weighted_view_results',lambda rows:rows)
    server._ABORT.clear();server._PAUSE.set()
    yield registry,control,TestClient(server.app)
    server._ABORT.clear();server._PAUSE.set()
    server._INSPECT_CONTEXT.equipment_job=None
    server._INSPECT_CONTEXT.auto=None


def test_stop_only_selected_equipment_in_parallel_manual_requests(setup_control,monkeypatch):
    registry,control,client=setup_control
    entered={key:threading.Event() for key in ('A','B')}
    release=threading.Event();responses={}
    def inspect(folder,**kwargs):
        key=folder.name;entered[key].set()
        server._set_progress(True,0,1,'검사',str(folder))
        assert release.wait(3)
        server._pause_gate()
        server._set_progress(False,1,1,'완료',str(folder))
        return {'n':1,'results':[]}
    monkeypatch.setattr(server,'run_inspection',inspect)
    def request(key):responses[key]=client.post('/api/inspect',json={'equipment':key}).json()
    workers=[threading.Thread(target=request,args=(key,)) for key in ('A','B')]
    try:
        for worker in workers:worker.start()
        assert entered['A'].wait(2) and entered['B'].wait(2)
        assert client.get('/api/progress?equipment=A').json()['active']
        assert client.get('/api/progress?equipment=B').json()['active']
        assert client.post('/api/inspect/abort',json={'equipment':'A'}).status_code==200
        assert not server._ABORT.is_set() and server._PAUSE.is_set()
        release.set()
        for worker in workers:worker.join(3);assert not worker.is_alive()
        assert responses['A']['aborted'] is True
        assert responses['B']['n']==1 and not responses['B'].get('aborted')
        slots=EquipmentRegistry(registry.path).load()['slots']
        assert slots[0]['inspection_enabled'] is False
        assert slots[1].get('inspection_enabled',True) is True
        assert not client.get('/api/progress?equipment=A').json()['active']
        assert not client.get('/api/progress?equipment=B').json()['active']
    finally:
        release.set()
        for worker in workers:worker.join(3)


@pytest.mark.parametrize('stage',['inspect','count'])
def test_auto_continues_other_equipment_and_stopped_equipment_stays_off(setup_control,monkeypatch,stage):
    registry,control,client=setup_control
    auto=object.__new__(server.AutoPilot)
    auto._control_lock=threading.Lock();auto._generation=0;auto._stop=threading.Event();auto.enabled=True
    auto._check_model_change=lambda:None;auto._pending_count=lambda folder:1
    auto.status=lambda:{'enabled':auto.enabled}
    monkeypatch.setattr(server,'AUTOPILOT',auto)
    visited=[]
    def scan(folder,*args,**kwargs):
        visited.append(folder.name)
        if folder.name=='A':
            assert client.post('/api/inspect/abort',json={'equipment':'A'}).status_code==200
            server._pause_gate()
        return 1
    auto._scan_folder=scan
    if stage=='count':
        auto._pending_count=scan
        auto._scan_folder=lambda folder,*a,**kw:1
    auto._scan_once()
    assert visited==['A','B'] and auto.enabled
    visited.clear();auto._scan_once();assert visited==['B']
    old=control.snapshot('A');control.stop('A')
    assert client.post('/api/autopilot/toggle',json={'equipment':'A','enabled':True}).status_code==200
    assert control.cancelled(old)  # OFF -> ON never revives work captured before stop.
    assert registry.load()['slots'][0]['inspection_enabled'] is True
    auto._pending_count=lambda folder:1
    auto._scan_folder=lambda folder,*a,**kw:visited.append(folder.name) or 1
    visited.clear();auto._scan_once();assert visited==['A','B']
    assert not client.get('/api/progress?equipment=B').json()['bg']['active']


def test_pausing_one_equipment_and_reader_callbacks_are_isolated(setup_control):
    registry,control,client=setup_control
    a=control.snapshot('A');b=control.snapshot('B')
    server._INSPECT_CONTEXT.equipment_job=a
    callback=server._reader_cancel_check()
    server._INSPECT_CONTEXT.equipment_job=b
    assert client.post('/api/inspect/pause',json={'equipment':'A','paused':True}).json()['paused']
    assert client.get('/api/progress?equipment=A').json()['paused']
    assert not client.get('/api/progress?equipment=B').json()['paused']
    server._pause_gate()  # B does not wait for A.
    assert client.post('/api/inspect/abort',json={'equipment':'A'}).status_code==200
    with pytest.raises(server.EquipmentInspectAborted):callback()
    server._pause_gate()
    assert client.post('/api/inspect/abort',json={'equipment':'MISSING'}).status_code==400
    assert not control.cancelled(b)
    registry.register(0,'A','수정된 설비 A',chamber_paths={'dsv1':str(registry.path.parent/'A')})
    assert registry.load()['slots'][0]['inspection_enabled'] is False


def test_stopping_paused_equipment_wakes_only_that_worker(setup_control):
    registry,control,client=setup_control
    token=control.snapshot('A');entered=threading.Event();stopped=threading.Event()
    client.post('/api/inspect/pause',json={'equipment':'A','paused':True})
    def wait():
        server._INSPECT_CONTEXT.equipment_job=token
        entered.set()
        try:
            server._pause_gate()
        except server.EquipmentInspectAborted:
            stopped.set()
        finally:
            server._INSPECT_CONTEXT.equipment_job=None
    worker=threading.Thread(target=wait,daemon=True);worker.start()
    assert entered.wait(1)
    client.post('/api/inspect/abort',json={'equipment':'A'})
    worker.join(2)
    assert stopped.is_set() and not worker.is_alive()
    assert not client.get('/api/progress?equipment=B').json()['paused']


def test_duplicate_request_only_blocks_same_equipment(setup_control, monkeypatch):
    registry, control, client = setup_control
    entered = threading.Event(); release = threading.Event(); responses = {}
    def inspect(folder, **kwargs):
        if folder.name == 'A':
            entered.set()
            assert release.wait(5)
        return {'n': 1, 'results': []}
    monkeypatch.setattr(server, 'run_inspection', inspect)
    worker = threading.Thread(target=lambda: responses.setdefault('A', client.post('/api/inspect', json={'equipment':'A'})))
    worker.start()
    try:
        assert entered.wait(2)
        assert client.post('/api/inspect', json={'equipment':'A'}).status_code == 409
        assert client.post('/api/inspect', json={'equipment':'B'}).status_code == 200
        assert control.running()
        assert server._app_busy()[0]
    finally:
        release.set(); worker.join(5)
    assert responses['A'].status_code == 200 and not control.running()


def test_replacement_and_empty_results_preserve_other_equipment(setup_control):
    registry, control, client = setup_control
    old = [{'wafer_id':'same', 'equipment':'A', 'score':1}, {'wafer_id':'same', 'equipment':'B', 'score':2}]
    server._INSPECT_CONTEXT.equipment_job = control.snapshot('A')
    replaced = server._inspection_result_rows(old, [{'wafer_id':'same', 'score':3}], True)
    assert {(r['equipment'],r['score']) for r in replaced} == {('A',3),('B',2)}
    assert server._inspection_result_rows(old, [], True) == [old[1]]
    merged = server._inspection_result_rows(old, [{'wafer_id':'new', 'score':4}], False)
    assert len(merged) == 3


def test_auto_workers_do_not_wait_for_other_equipment(setup_control):
    registry, control, client = setup_control
    auto = object.__new__(server.AutoPilot)
    auto._control_lock=threading.Lock();auto._generation=0;auto._stop=threading.Event();auto.enabled=True
    auto._check_model_change=lambda:None
    a_entered=threading.Event();release=threading.Event();b_done=threading.Event();a_done=threading.Event()
    visits=[]
    auto._pending_count=lambda folder:1
    def scan(folder, *args, **kwargs):
        key=folder.name;visits.append(key)
        server._set_progress(True,0,1,'검사',str(folder),bg=True)
        if key=='A':
            a_entered.set()
            try:
                assert release.wait(5)
                server._pause_gate()
            finally:
                a_done.set()
        else:
            server._pause_gate();b_done.set()
        return 1
    auto._scan_folder=scan
    try:
        auto._dispatch_equipment_scans()
        assert a_entered.wait(2) and b_done.wait(2)
        assert client.get('/api/progress?equipment=A').json()['bg']['active']
        # Let B's worker finish its lease while A remains blocked.
        import time
        deadline=time.monotonic()+2
        while 'B' in control.active and time.monotonic()<deadline:time.sleep(.01)
        assert not client.get('/api/progress?equipment=B').json()['bg']['active']
        b_done.clear();auto._dispatch_equipment_scans()
        assert b_done.wait(2) and visits.count('A')==1 and visits.count('B')==2
        assert client.post('/api/inspect/abort',json={'equipment':'A'}).status_code==200
    finally:
        release.set();assert a_done.wait(2)
    deadline=time.monotonic()+2
    while control.running() and time.monotonic()<deadline:time.sleep(.01)
    assert not control.running()


@pytest.mark.parametrize('global_paused',[False,True])
def test_parallel_file_check_ignores_stale_global_abort_for_new_equipment_job(setup_control,tmp_path,monkeypatch,global_paused):
    registry,control,client=setup_control
    folder=tmp_path/'A'
    for i in range(2):(folder/f'wafer{i}.log').write_text('test log')
    monkeypatch.setenv('IO_LOAD_WORKERS','2')
    monkeypatch.setattr(server,'_FILE_META',{})
    monkeypatch.setattr(server,'_FILE_META_REVISION',[0])
    monkeypatch.setattr(server,'_RECIPE_TAGS',{})
    for name in ('_load_file_meta','_load_recipe_tags','_flush_recipe_tags','_flush_file_meta'):
        monkeypatch.setattr(server,name,lambda:None)
    monkeypatch.setattr(server,'_file_meta',lambda stem:{})
    monkeypatch.setattr(server,'_lot_cell_tag',lambda:'I2')
    monkeypatch.setattr(server,'_extract_recipe_from_log',lambda path:'R')
    monkeypatch.setattr(server,'_extract_chamber_from_log',lambda path,equipment=None:'dsv1')
    monkeypatch.setattr(server,'_extract_lot_from_log',lambda path:'lot')
    monkeypatch.setattr(server,'_extract_end_dt_from_file',lambda path:None)
    server._ABORT.set()  # A previous global stop must not cancel a fresh A job.
    if global_paused:server._PAUSE.clear()
    server._INSPECT_CONTEXT.equipment_job=control.snapshot('A')
    server._pause_gate()  # Parent thread correctly accepts the current job.
    assert len(server._convert_logs_in(folder))==2


def test_shared_folder_auto_workers_keep_equipment_ownership(setup_control,tmp_path,monkeypatch):
    registry,control,client=setup_control
    shared=tmp_path/'shared';shared.mkdir()
    for index,key in enumerate(('A','B')):
        registry.register(index,key,key,chamber_paths={'dsv1':str(shared)})
    auto=object.__new__(server.AutoPilot)
    auto._control_lock=threading.Lock();auto._generation=0;auto._stop=threading.Event();auto.enabled=True
    auto._check_model_change=lambda:None;auto._pending_count=lambda path:1
    monkeypatch.setattr(server,'AUTOPILOT',auto)
    entered={key:threading.Event() for key in ('A','B')};release=threading.Event();owners=[];completed=[];cancelled=[]
    def scan(folder,*args,**kwargs):
        token=server._INSPECT_CONTEXT.equipment_job
        owners.append(token[0]);entered[token[0]].set()
        assert release.wait(4)
        try:
            server._pause_gate();completed.append(token[0])
        except server.EquipmentInspectAborted:
            cancelled.append(token[0]);raise
        return 1
    auto._scan_folder=scan
    try:
        auto._dispatch_equipment_scans()
        assert entered['A'].wait(2) and entered['B'].wait(2)
        control.stop('A');release.set()
        import time
        deadline=time.monotonic()+3
        while control.running() and time.monotonic()<deadline:time.sleep(.01)
        assert not control.running() and sorted(owners)==['A','B']
        assert cancelled==['A'] and completed==['B']
        assert not server.STATE['equipment_progress']['A']['progress_bg']['active']
        assert server.STATE['equipment_progress']['B']['progress_bg']['phase']=='완료'
    finally:
        release.set()
