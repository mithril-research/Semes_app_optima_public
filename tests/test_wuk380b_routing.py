"""PMCUNIT mapping follows registered equipment ID, including pooled file readers."""
import datetime as dt
import threading
from types import SimpleNamespace
import pytest
from src.app import server as s
from src.app.equipment_models import EquipmentEngineRouter


@pytest.fixture
def routing(monkeypatch,tmp_path):
    router=EquipmentEngineRouter(s.Engine())
    monkeypatch.setattr(s,'ENGINE',router)
    monkeypatch.setattr(s,'AUTOPILOT_STATE',tmp_path/'autopilot.json')
    monkeypatch.setattr(s,'_FILE_META',{})
    monkeypatch.setattr(s,'_FILE_META_REVISION',[0])
    monkeypatch.setattr(s,'_RECIPE_TAGS',{})
    for name in ['_load_file_meta','_load_recipe_tags','_flush_file_meta','_flush_recipe_tags']:
        monkeypatch.setattr(s,name,lambda:None)
    s._INSPECT_CONTEXT.equipment_job=None;s._INSPECT_CONTEXT.auto=None
    s._ABORT.clear();s._PAUSE.set()
    yield router
    s._INSPECT_CONTEXT.equipment_job=None;s._INSPECT_CONTEXT.auto=None
    s._ABORT.clear();s._PAUSE.set()


@pytest.mark.parametrize('equipment,units',[('WUK380B',[2,4,6,8,10,12]),('WUK370A',[7,8,9,10,11,12])])
def test_all_six_chambers_use_registered_id(routing,equipment,units):
    with routing.using_equipment(equipment):
        for chamber,unit in enumerate(units,1):
            assert s._chamber_from_log_cell('unrelated prefix '+str(unit))=='dsv'+str(chamber)
            assert s._chamber_from_token('PMCUNIT'+str(unit))=='dsv'+str(chamber)
            assert s._chamber_from_token('DSV'+str(chamber))=='dsv'+str(chamber)


@pytest.mark.parametrize('encoding',['utf-8-sig','cp949','utf-16'])
@pytest.mark.parametrize('equipment,filename,unit,expected',[
    ('WUK380B','anonymous.log',4,'dsv2'),
    ('WUK380B','WUK370A_PMCUNIT12.log',8,'dsv4'),
    ('WUK370A','WUK380B_PMCUNIT12.log',8,'dsv2'),
    ('WUK380B','WUK370A.log',7,None),
    ('WUK370A','WUK380B.log',4,None)])
def test_file_name_and_directory_do_not_select_mapping(routing,tmp_path,encoding,equipment,filename,unit,expected):
    directory=tmp_path/('WUK370A' if equipment=='WUK380B' else 'WUK380B');directory.mkdir()
    path=directory/filename
    path.write_text('헤더\nA\tB\tanything '+str(unit)+'\nA\tB\tPMCUNIT12\n',encoding=encoding)
    with routing.using_equipment(equipment):
        assert s._extract_chamber_from_log(path)==expected


def test_case_normalization_and_no_legacy_override(routing,monkeypatch):
    monkeypatch.setattr(s,'_load_app_config',lambda:{'wuk380b_mapping':True})
    assert s._is_wuk380b(' wuk380b ')
    for name in ['WUK380B2','WUK380BA','OTHER','52__WUK380B_wafer','']:
        assert not s._is_wuk380b(name)
    with routing.using_equipment('OTHER'):
        assert s._chamber_from_log_cell('08')=='dsv2'
    with routing.using_equipment('WUK380B'):
        assert s._chamber_from_log_cell('08')=='dsv4'
        for invalid in ['107','0008','unit8 more text','99','7']:
            assert s._chamber_from_log_cell(invalid) is None


def test_filter_and_filename_physical_unit_alias_use_current_id(routing):
    with routing.using_equipment('WUK380B'):
        assert s._match_chamber('dsv1',['PMCUNIT2'])
        assert not s._match_chamber('dsv1',['PMCUNIT7'])
        assert s._chamber('OTHER_PMCUNIT8')=='dsv4'
    with routing.using_equipment('OTHER'):
        assert s._match_chamber('dsv1',['PMCUNIT7'])
        assert not s._match_chamber('dsv1',['PMCUNIT2'])
        assert s._chamber('WUK380B_PMCUNIT8')=='dsv2'


@pytest.mark.parametrize('pipeline',['convert','direct'])
def test_parallel_readers_capture_id_and_refresh_old_cache(routing,tmp_path,monkeypatch,pipeline):
    monkeypatch.setenv('IO_LOAD_WORKERS','2')
    monkeypatch.setattr(s,'_extract_end_dt_from_file',lambda path:dt.datetime(2026,12,9,12))
    files=[]
    for i in range(2):
        file=tmp_path/('WUK370A_wafer'+str(i)+'.log');file.write_text('header\nx\ty\tPMCUNIT8\n');files.append(file)
    for equipment,expected in [('WUK380B','dsv4'),('WUK370A','dsv2')]:
        with routing.using_equipment(equipment):
            if pipeline=='convert':s._convert_logs_in(tmp_path)
            else:s._tag_data_files_direct(files)
            for file in files:
                assert s._FILE_META[file.stem]['chamber']==expected
                assert s._FILE_META[file.stem]['chamber_cell']==s._chamber_cell_tag(file.stem)
            assert s._chamber_cell_tag('WUK380B-file')==s._chamber_cell_tag('OTHER-file')
    with routing.using_equipment('WUK380B'):
        assert s._chamber_mapping_stale(files[0].stem)


def test_concurrent_equipment_reads_do_not_share_mapping(routing,tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path=tmp_path/'WUK380B_PMCUNIT12.log';path.write_text('header\nx\ty\tPMCUNIT8\n')
    def read(equipment):
        with routing.using_equipment(equipment):return s._extract_chamber_from_log(path)
    with ThreadPoolExecutor(max_workers=4) as workers:
        values=list(workers.map(read,['WUK380B','WUK370A']*10))
    assert values==['dsv4','dsv2']*10


def test_history_keeps_recorded_chamber_and_old_source_cache_is_stale(routing):
    s._FILE_META['old']={'chamber':'dsv2','chamber_cell':'C2:tail2:WUK380B-even-v1'}
    with routing.using_equipment('WUK380B'):
        assert s._chamber_mapping_stale('old')
        assert s._chamber_key({'wafer_id':'WUK380B_PMCUNIT8','equipment':'WUK370A','chamber':'DSV2'})=='dsv2'
    with routing.using_equipment('WUK370A'):
        assert s._chamber_key({'wafer_id':'OTHER_PMCUNIT8','equipment':'WUK380B'})=='dsv4'


def test_automatic_inspection_refreshes_old_mapping_before_reusing_history(routing,monkeypatch):
    auto=s.AutoPilot()
    monkeypatch.setattr(s,'_chamber_mapping_stale',lambda stem:True)
    with routing.using_equipment('WUK380B'):
        auto.mark_processed(['wafer'])
        assert not auto._is_processed('wafer')
