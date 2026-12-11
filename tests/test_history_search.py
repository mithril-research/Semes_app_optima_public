"""Calendar must retain saved inspections independently of model application."""
from src.app import server
from src.app.equipment_models import EquipmentEngineRouter, EquipmentModelStore
from fastapi.testclient import TestClient
from types import SimpleNamespace
import pytest


@pytest.fixture
def history_setup(tmp_path,monkeypatch):
    engine=server.Engine();router=EquipmentEngineRouter(engine)
    monkeypatch.setattr(server,'ENGINE',router)
    monkeypatch.setattr(server,'EQUIPMENT_MODELS',EquipmentModelStore(tmp_path/'models.json'))
    rows=[dict(wafer_id='A*old',equipment='A',date='2026-10-20',ts='2026-10-20T12:00:00',model='old-model',score=1.2,threshold=1,verdict='NG',chamber='dsv1',recipe='R')]
    monkeypatch.setattr(server,'_read_history',lambda:rows)
    def indexed_fixture():
        from src.app.runtime_cache import HistoryIndex
        return HistoryIndex().get(dict(rows={i:r for i,r in enumerate(server._read_history())},revision=0))
    monkeypatch.setattr(server,'_indexed_history',indexed_fixture)
    monkeypatch.setattr(server,'_load_app_config',lambda:{})
    return engine,router,rows,TestClient(server.app)


def test_calendar_shows_saved_results_before_any_model_is_applied(history_setup):
    engine,router,rows,client=history_setup
    assert server._history_for_current_model()==[]  # Live inference selection stays model-isolated.
    result=client.get('/api/calendar?month=2026-10&equipment=A').json()
    assert result['days'][0]['count']==1 and result['latest_date']=='2026-10-20'
    assert result['stored_only_count']==1
    day=client.get('/api/calendar/day/2026-10-20?equipment=A').json()['wafers'][0]
    assert day['ratio']==1.2 and day['stored_only'] and not day['has_archive']
    assert not engine.ready


def test_other_equipment_history_never_leaks_and_old_models_remain_searchable(history_setup):
    engine,router,rows,client=history_setup
    rows.append(dict(rows[0],equipment='B',wafer_id='B*old'))
    for equipment in ('A','B'):
        day=client.get('/api/calendar/day/2026-10-20?equipment='+equipment).json()['wafers']
        assert len(day)==1 and day[0]['equipment']==equipment
    assert client.get('/api/calendar?month=2026-10&equipment=C').json()['days']==[]
    assert len(client.get('/api/calendar/day/2026-10-20').json()['wafers'])==2


def test_prefer_matching_model_and_newest_saved_snapshot_for_other_wafers(history_setup,monkeypatch):
    engine,router,rows,client=history_setup
    engine.model=SimpleNamespace();engine.bundle_id='current-model'
    rows.extend([dict(rows[0],model='current-model',score=.5,verdict='OK'),
                 dict(rows[0],wafer_id='A*other',score=.7,archive_updated_ns=10),
                 dict(rows[0],wafer_id='A*other',model='newer-archived-model',score=2.3,archive_updated_ns=20)])
    monkeypatch.setattr(server,'_relive_rows',lambda rows:rows)
    monkeypatch.setattr(server,'_archive_path',lambda *args:__import__('pathlib').Path('/does-not-exist'))
    values={row['wafer_id']:row for row in client.get('/api/calendar/day/2026-10-20?equipment=A').json()['wafers']}
    assert values['A*old']['ratio']==.5 and not values['A*old']['stored_only']
    assert values['A*other']['ratio']==2.3 and values['A*other']['stored_only']
    assert {row['wafer_id'] for row in server._history_for_current_model()}=={'A*old'}


def test_empty_calendar_retains_no_latest_date(history_setup):
    engine,router,rows,client=history_setup;rows.clear()
    assert client.get('/api/calendar?month=2026-11').json()==dict(month='2026-11',days=[],latest_date=None,stored_only_count=0)
