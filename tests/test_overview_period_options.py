"""Period selection is metadata only and never calculates model scores."""
import datetime as dt
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    from src.app import server
    rows = [
        dict(wafer_id='A_1', equipment='A', chamber='dsv1', recipe='R1', ts='2026-11-01T00:00:00'),
        dict(wafer_id='A_2', equipment='A', chamber='dsv3', recipe='R2', ts='2026-11-01T23:59:59'),
        dict(wafer_id='A_3', equipment='A', chamber='dsv6', recipe='OUT', ts='2026-11-02T00:00:00'),
        dict(wafer_id='B_1', equipment='B', chamber='dsv2', recipe='OTHER', ts='2026-11-01T12:00:00'),
        dict(wafer_id='bad', equipment='A', chamber='dsv5', recipe='BAD', ts='bad'),
    ]
    monkeypatch.setattr(server, '_raw_history_for_current_model', lambda: rows)
    monkeypatch.setattr(server, '_view_model_id', lambda: 'fixture')
    monkeypatch.setattr(server, '_overview_model_rows', lambda *args: pytest.fail('options must not calculate scores'))
    monkeypatch.setattr(server, '_history_for_current_model', lambda: pytest.fail('options must use raw membership'))
    from src.app.runtime_cache import JsonResponseCache
    from types import SimpleNamespace
    generation=[1]
    monkeypatch.setattr(server, '_indexed_history', lambda:{'generation':(str(tmp_path),generation[0])})
    monkeypatch.setattr(server, '_OVERVIEW_OPTIONS_CACHE', JsonResponseCache(max_bytes=4096))
    monkeypatch.setattr(server, 'EQUIPMENT_MODELS', SimpleNamespace(path=tmp_path/'models.json',load=lambda:{}))
    client=TestClient(server.app);client.fixture_rows=rows;client.fixture_generation=generation
    return client


def test_custom_period_uses_exact_inclusive_bounds_and_equipment(client):
    response=client.get('/api/overview/options', params=dict(equipment='A', range='custom', start='2026-11-01T00:00:00', end='2026-11-01T23:59:59'))
    assert response.status_code == 200
    assert response.json() == dict(model_id='fixture',chambers=['dsv1','dsv3'],recipes=['R1','R2'],count=2)


def test_custom_time_window_and_other_equipment(client):
    query=dict(range='custom', start='2026-11-01T12:00:00',end='2026-11-01T12:00:00')
    assert client.get('/api/overview/options',params=dict(query,equipment='A')).json()['recipes']==[]
    assert client.get('/api/overview/options',params=dict(query,equipment='B')).json()['chambers']==['dsv2']


def test_no_matches_return_empty_choices(client):
    data=client.get('/api/overview/options',params=dict(equipment='A',range='custom',start='2026-10-01T00:00:00',end='2026-10-02T23:59:59')).json()
    assert data['chambers']==[] and data['recipes']==[] and data['count']==0


@pytest.mark.parametrize('start,end',[('bad','2026-11-01'),('2026-11-01','bad'),('2026-11-02','2026-11-01'),('','')])
def test_invalid_period_is_rejected(client,start,end):
    assert client.get('/api/overview/options',params=dict(range='custom',start=start,end=end)).status_code==400


def test_unfiltered_compatibility_and_sorting(client):
    data=client.get('/api/overview/options').json()
    assert data['chambers']==['dsv1','dsv2','dsv3','dsv6']
    assert data['recipes']==['OTHER','OUT','R1','R2']
    assert data['count']==4


def test_fixed_period_cache_skips_raw_scan_and_invalidates_same_count(client,monkeypatch):
    from src.app import server
    calls=[]
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda:(calls.append(1) or client.fixture_rows))
    params=dict(equipment='A',range='custom',start='2026-11-01T00:00:00',end='2026-11-01T23:59:59')
    first=client.get('/api/overview/options',params=params).json()
    for _ in range(20):assert client.get('/api/overview/options',params=params).json()==first
    assert len(calls)==1
    client.fixture_rows[0]['recipe']='UPDATED';client.fixture_generation[0]+=1
    assert 'UPDATED' in client.get('/api/overview/options',params=params).json()['recipes']
    assert len(calls)==2


def test_relative_options_do_not_reuse_a_fixed_window_cache(client,monkeypatch):
    from src.app import server
    calls=[]
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda:(calls.append(1) or client.fixture_rows))
    for _ in range(3):client.get('/api/overview/options',params=dict(equipment='A',range='7d'))
    assert len(calls)==3


def test_option_cache_is_equipment_scoped_and_mutation_isolated(client):
    from src.app import server
    a=server.api_overview_options(equipment='A',rng='all');a['recipes'].append('BAD')
    assert 'BAD' not in server.api_overview_options(equipment='A',rng='all')['recipes']
    b=server.api_overview_options(equipment='B',rng='all')
    assert b['recipes']==['OTHER'] and b['chambers']==['dsv2']


def test_options_cache_invalidates_metadata_disk_and_memory_changes(client,monkeypatch,tmp_path):
    from src.app import server
    calls=[]
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda:(calls.append(1) or client.fixture_rows))
    path=tmp_path/'file_meta.json'
    monkeypatch.setattr(server,'_file_meta_path',lambda:path)
    monkeypatch.setattr(server,'_FILE_META_REVISION',[0])
    client.get('/api/overview/options')
    client.get('/api/overview/options')
    assert len(calls)==1
    path.write_text('{}')
    client.get('/api/overview/options')
    assert len(calls)==2
    server._FILE_META_REVISION[0]+=1
    client.get('/api/overview/options')
    assert len(calls)==3


def test_unreadable_signature_falls_back_to_uncached_options(client,monkeypatch):
    from src.app import server
    def denied(*args):raise PermissionError('fixture')
    monkeypatch.setattr(server.JsonFileCache,'signature',denied)
    assert server.api_overview_options(rng='all')['count']==4
