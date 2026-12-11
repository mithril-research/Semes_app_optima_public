"""Auto-inspection states belong to an equipment, including model changes."""
import json,threading,time,os
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.app import server as s
from src.app.equipment_models import EquipmentEngineRouter
from src.app.equipment_dashboard import EquipmentRegistry
from src.app.inspection_control import InspectionControl


@pytest.fixture
def setup_auto(tmp_path,monkeypatch):
    router=EquipmentEngineRouter(s.Engine());registry=EquipmentRegistry(tmp_path/'registry.json')
    for i,equipment in enumerate(['A','B']):
        engine=s.Engine();engine.model=SimpleNamespace();engine.bundle_id='model-'+equipment
        router._equipment_roots[equipment]=engine
        folder=tmp_path/equipment;folder.mkdir()
        registry.register(i,equipment,'설비 '+equipment,chamber_paths={'dsv1':str(folder)})
        registry.set_inspection_enabled(equipment, True)
    monkeypatch.setattr(s,'ENGINE',router);monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(s,'INSPECTION_CONTROL',InspectionControl())
    monkeypatch.setattr(s,'AUTOPILOT_STATE',tmp_path/'auto.json')
    versions={'A':1,'B':1,'':1}
    monkeypatch.setattr(s,'_view_model_id',lambda:'model-'+router.equipment+'-'+str(versions[router.equipment]))
    auto=s.AutoPilot();auto.enabled=True
    monkeypatch.setattr(s,'AUTOPILOT',auto)
    s._ABORT.clear();s._PAUSE.set()
    yield auto,router,registry,versions
    auto.stop();s._ABORT.clear();s._PAUSE.set()


def test_completed_and_failed_wafer_state_survives_other_equipment_models(setup_auto):
    auto,router,registry,versions=setup_auto
    with router.using_equipment('A'):
        auto._check_model_change();auto.mark_processed(['shared-wafer']);auto._load_fail['bad-wafer']=2
    with router.using_equipment('B'):
        auto._check_model_change();assert 'shared-wafer' not in auto.processed
        auto.mark_processed(['other-wafer']);auto._load_fail['bad-wafer']=4
    with router.using_equipment('A'):
        auto._check_model_change();assert auto.processed=={'shared-wafer'} and auto._load_fail['bad-wafer']==2
    versions['A']=2
    with router.using_equipment('A'):
        auto._check_model_change();assert auto.processed==set() and auto._load_fail=={}
    with router.using_equipment('B'):
        auto._check_model_change();assert auto.processed=={'other-wafer'} and auto._load_fail['bad-wafer']==4


@pytest.mark.parametrize('stage',['load','count'])
def test_user_stop_is_not_a_read_failure_or_session_skip(setup_auto,monkeypatch,stage):
    auto,router,registry,versions=setup_auto
    folder=registry.folder({'data_path':str(registry.path.parent/'A')});file=folder/'wafer.log';file.write_text('fixture')
    def abort(*args,**kwargs):raise s.EquipmentInspectAborted('stopped')
    monkeypatch.setattr(s,'_load_aligned' if stage=='load' else '_pause_gate',abort)
    with router.using_equipment('A'):
        with pytest.raises(s.InspectAborted):
            if stage=='load':auto._inspect_candidates(folder,[file],'dsv1',0,1)
            else:auto._pending_count(folder)
        assert auto._load_fail=={} and auto.processed==set()


def test_two_real_scan_cycles_do_not_reinspect_completed_wafers(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto;inspected=[]
    monkeypatch.setattr(s,'STATE',{'results':[]})
    monkeypatch.setattr(s,'_HIST_IDX',{'rows':{},'by_stem':{},'built':True})
    monkeypatch.setattr(s,'_hist_index_ensure',lambda:None)
    for equipment in ['A','B']:
        file=registry.path.parent/equipment/'same-wafer.log';file.write_text('fixture');os.utime(file,(time.time()-60,)*2)
    monkeypatch.setattr(s,'_convert_logs_in',lambda *args,**kwargs:None)
    monkeypatch.setattr(s,'_folder_metadata_update',lambda *args,**kwargs:None)
    monkeypatch.setattr(s,'_load_aligned',lambda folder,stems:( [{'wafer_id':wid} for wid in sorted(stems)],[],[],{}))
    monkeypatch.setattr(s,'_prefill_batch',lambda *args,**kwargs:None)
    def results(records,chamber):
        for record in records:
            inspected.append((router.equipment,record['wafer_id']))
            yield record,dict(wafer_id=record['wafer_id'],verdict='OK',chamber=chamber),None
    monkeypatch.setattr(s,'_results_with_aux',results)
    for name in ['_append_history','_archive_wafer','_archive_flush','_merge_results','_write_predictions_csv','_release_memory']:
        monkeypatch.setattr(s,name,lambda *args,**kwargs:None)
    def wait_workers():
        deadline=time.monotonic()+4
        while s.INSPECTION_CONTROL.running() and time.monotonic()<deadline:time.sleep(.01)
        assert not s.INSPECTION_CONTROL.running()
    auto._dispatch_equipment_scans();wait_workers()
    assert sorted(inspected)==[('A','same-wafer'),('B','same-wafer')]
    auto._dispatch_equipment_scans();wait_workers()
    assert sorted(inspected)==[('A','same-wafer'),('B','same-wafer')]


def test_unapplied_model_skips_only_that_equipment(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto;visited=[]
    router._equipment_roots['A'].model=None
    auto._scan_once_current=lambda folders:visited.append(router.equipment)
    auto._dispatch_equipment_scans()
    deadline=time.monotonic()+3
    while s.INSPECTION_CONTROL.running() and time.monotonic()<deadline:time.sleep(.01)
    assert visited==['B'] and not s.INSPECTION_CONTROL.running()


def test_stable_file_filtering_and_equipment_duplicate_skips(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto
    folder=registry.path.parent/'A'
    for name in ['ready.log','ready.csv','new.log','metadata.log','ignore.txt']:
        file=folder/name;file.write_text('fixture');os.utime(file,(time.time()-60,)*2)
    os.utime(folder/'new.log',None)
    monkeypatch.setattr(s,'_hist_index_ensure',lambda:None)
    monkeypatch.setattr(s,'_HIST_IDX',{'by_stem':{},'rows':{}})
    with router.using_equipment('A'):
        assert auto._pending_count(folder)==1
        auto.mark_processed(['ready']);assert auto._pending_count(folder)==0
    with router.using_equipment('B'):
        assert 'ready' not in auto.processed


def test_atomic_auto_state_preserves_off_during_other_completions(setup_auto):
    from concurrent.futures import ThreadPoolExecutor
    auto,router,registry,versions=setup_auto
    auto.set_enabled(False)
    def finish(i):
        with router.using_equipment('A' if i%2 else 'B'):auto.mark_processed(['w'+str(i)])
        auto._save_state()
        assert json.loads(s.AUTOPILOT_STATE.read_text())['enabled'] is False
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(finish,range(12)))
    assert json.loads(s.AUTOPILOT_STATE.read_text())['enabled'] is False
    assert not list(s.AUTOPILOT_STATE.parent.glob('*.tmp'))


def test_history_reset_clears_skips_and_retries_for_every_equipment(setup_auto):
    auto,router,registry,versions=setup_auto
    for equipment in ['A','B']:
        with router.using_equipment(equipment):auto.mark_processed(['done']);auto._load_fail['bad']=3
    assert auto.reset_processed(all_equipment=True)==2
    for equipment in ['A','B']:
        with router.using_equipment(equipment):assert not auto.processed and not auto._load_fail


def test_session_skip_updates_do_not_rewrite_persistent_flags(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto
    def forbidden():raise AssertionError('session-only skip does not change persistent flags')
    monkeypatch.setattr(auto,'_save_state',forbidden)
    auto.mark_processed(['done']);assert auto.processed=={'done'}


def test_settings_toggle_persists_and_controls_only_selected_scan_workers(setup_auto):
    from fastapi.testclient import TestClient
    auto,router,registry,versions=setup_auto
    client=TestClient(s.app);visited=[]
    auto._scan_once_current=lambda folders:visited.append(router.equipment)
    old=s.INSPECTION_CONTROL.snapshot('A')
    off=client.post('/api/autopilot/toggle',json={'equipment':'A','enabled':False})
    assert off.status_code==200 and off.json()['equipment_enabled']=={'A':False,'B':True}
    assert s.INSPECTION_CONTROL.cancelled(old)
    auto._dispatch_equipment_scans()
    deadline=time.monotonic()+3
    while s.INSPECTION_CONTROL.running() and time.monotonic()<deadline:time.sleep(.01)
    assert visited==['B']
    on=client.post('/api/autopilot/toggle',json={'equipment':'A','enabled':True})
    assert on.status_code==200 and on.json()['equipment_enabled']=={'A':True,'B':True}
    assert s.INSPECTION_CONTROL.cancelled(old)
    persisted=EquipmentRegistry(registry.path).load()['slots']
    assert persisted[0]['inspection_enabled'] is True
    visited.clear();auto._dispatch_equipment_scans()
    deadline=time.monotonic()+3
    while s.INSPECTION_CONTROL.running() and time.monotonic()<deadline:time.sleep(.01)
    assert sorted(visited)==['A','B']
    # A global OFF -> selected ON only restarts the requested equipment.
    auto.set_enabled(False)
    on=client.post('/api/autopilot/toggle',json={'equipment':'A','enabled':True})
    assert on.status_code==200 and on.json()['enabled'] is True
    assert on.json()['equipment_enabled']=={'A':True,'B':False}
    assert s.AutoPilot().enabled is False
    assert EquipmentRegistry(registry.path).load()['slots'][1]['inspection_enabled'] is False


def test_restart_is_off_even_after_previous_on_and_environment_override(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto
    auto.set_enabled(True)
    assert json.loads(s.AUTOPILOT_STATE.read_text())['enabled'] is True
    monkeypatch.setenv('IO_AUTOWATCH','1')
    restarted=s.AutoPilot()
    assert restarted.enabled is False
    assert restarted.status()['equipment_enabled']=={'A':False,'B':False}
    assert json.loads(s.AUTOPILOT_STATE.read_text())['enabled'] is False


def test_new_equipment_does_not_inherit_another_equipment_on(setup_auto):
    auto,router,registry,versions=setup_auto
    registry.register(2,'C','',chamber_paths={'dsv1':str(registry.path.parent/'C')})
    assert registry.load()['slots'][2]['inspection_enabled'] is False
    assert auto.status()['equipment_enabled']['C'] is False
    registry.register(0,'D','',chamber_paths={})
    assert registry.load()['slots'][0]['inspection_enabled'] is False


def test_off_does_not_discover_files_count_or_start_inference(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto
    auto.set_enabled(False)
    for name in ['_scan_routes','_prefill_batch','_load_aligned']:
        monkeypatch.setattr(s,name,lambda *a,**kw:pytest.fail('OFF must not start scan or inference'))
    auto._pending_count=lambda *a:pytest.fail('OFF must not count candidates')
    auto._dispatch_equipment_scans()
    auto._scan_once_current()
    auto._scan_once()
    assert not s.INSPECTION_CONTROL.running()


def test_turning_off_after_route_capture_blocks_fresh_worker_token(setup_auto,monkeypatch):
    auto,router,registry,versions=setup_auto
    monkeypatch.setattr(s,'_scan_routes',lambda:[('A','dsv1',registry.path.parent/'A')])
    original=s.INSPECTION_CONTROL.begin;visited=[]
    def turn_off_before_begin(equipment):
        registry.set_inspection_enabled(equipment,False)
        s.INSPECTION_CONTROL.stop(equipment)
        return original(equipment)  # newer token must still respect the live OFF flag
    monkeypatch.setattr(s.INSPECTION_CONTROL,'begin',turn_off_before_begin)
    auto._scan_once_current=lambda folders:visited.append(router.equipment)
    auto._dispatch_equipment_scans()
    deadline=time.monotonic()+3
    while s.INSPECTION_CONTROL.running() and time.monotonic()<deadline:time.sleep(.01)
    assert not s.INSPECTION_CONTROL.running() and not visited


def test_off_on_does_not_revive_old_reader_and_manual_work_is_allowed(setup_auto):
    auto,router,registry,versions=setup_auto
    token=s.INSPECTION_CONTROL.snapshot('A')
    s._INSPECT_CONTEXT.equipment_job=token;s._INSPECT_CONTEXT.auto=(auto,auto._generation)
    try:
        callback=s._reader_cancel_check()
        auto.set_enabled(False);auto.set_enabled(True)
        with pytest.raises(s.InspectAborted):callback()
        s._INSPECT_CONTEXT.auto=None
        auto.set_enabled(False)
        s._pause_gate()  # turning automatic inspection OFF must not disable manual inspection
    finally:
        s._INSPECT_CONTEXT.equipment_job=None;s._INSPECT_CONTEXT.auto=None
