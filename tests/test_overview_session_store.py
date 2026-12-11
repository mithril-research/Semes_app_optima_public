import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from src.app.overview_sessions import OverviewViewStore


def payload(key='one'):
    return {'schema':1,'data_id':key,'layout':{'state':{'ready':True}},'data':{'overview':{'summary':{'total':4000}},'scatter':{'points':[{'ratio':.5}]}}}


def test_new_store_instance_restores_saved_data_without_model_or_archive(tmp_path):
    first=OverviewViewStore(tmp_path);first.save('A',payload())
    first.save('B',payload('two'));first.active('B')
    second=OverviewViewStore(tmp_path)
    assert second.load('A')['data']==payload()['data']
    assert second.metadata({'A','B'})=={'equipment_ids':['A','B'],'last_equipment':'B'}
    assert not list(tmp_path.glob('*.tmp'))


def test_layout_matches_data_generation_and_cannot_replace_result(tmp_path):
    store=OverviewViewStore(tmp_path);store.save('A',payload())
    store.save('A',{'schema':1,'data_id':'one','layout':{'state':{'ymax':7}}},False)
    assert store.load('A')['layout']['state']['ymax']==7
    assert store.load('A')['data']==payload()['data']
    store.save('A',{'schema':1,'data_id':'old','layout':{'bad':True}},False)
    assert store.load('A')['layout']==payload()['layout']
    store.save('A',payload('new'))
    assert store.load('A')['data_id']=='new'


@pytest.mark.parametrize('bad',[{},dict(schema=2,data_id='x',layout={},data={}),dict(schema=1,data_id='',layout={},data={}),dict(schema=1,data_id='x',layout=[],data={})])
def test_invalid_snapshot_does_not_overwrite_previous(tmp_path,bad):
    store=OverviewViewStore(tmp_path);store.save('A',payload())
    with pytest.raises(ValueError):store.save('A',bad)
    assert store.load('A')['data_id']=='one'


def test_corruption_deleted_equipment_and_path_names(tmp_path):
    store=OverviewViewStore(tmp_path);store.save('../../A',payload())
    assert len(list(tmp_path.glob('*.data.json')))==1
    assert store.metadata({'B'})['equipment_ids']==[]
    store._path('../../A').write_text('{broken')
    assert store.load('../../A') is None
    store.delete('../../A');assert store.load('../../A') is None
    store.save('B',payload());store.clear();assert store.metadata({'B'})['equipment_ids']==[]


def test_api_roundtrip_survives_store_replacement_and_requires_registered_equipment(tmp_path,monkeypatch):
    from src.app import server
    from src.app.equipment_dashboard import EquipmentRegistry
    registry=EquipmentRegistry(tmp_path/'registry.json');registry.register(0,'A','설비 A')
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'OVERVIEW_VIEWS',OverviewViewStore(tmp_path/'views'))
    monkeypatch.setattr(server,'_indexed_history',lambda:pytest.fail('snapshot must not scan history'))
    client=TestClient(server.app)
    body=payload();body['schema_version']=body.pop('schema')
    assert client.put('/api/overview/sessions/A',json=body).status_code==200
    monkeypatch.setattr(server,'OVERVIEW_VIEWS',OverviewViewStore(tmp_path/'views'))
    assert client.get('/api/overview/sessions/A').json()['data']==payload()['data']
    assert client.get('/api/overview/sessions').json()['last_equipment']=='A'
    assert client.put('/api/overview/sessions/UNKNOWN',json=body).status_code==400
    assert client.post('/api/overview/sessions/A/layout',json={'data_id':'one','layout':{'scroll':17}}).status_code==200
    assert client.get('/api/overview/sessions/A').json()['layout']=={'scroll':17}
    assert client.delete('/api/overview/sessions/A').status_code==200
    assert client.get('/api/overview/sessions/A').status_code==404
