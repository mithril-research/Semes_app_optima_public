import ast
import copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from src.app.equipment_dashboard import EquipmentRegistry, equipment_rows, row_equipment
from test_overview_score_models import fixture_api, row, component


def test_nine_empty_slots_and_registration_persist_after_restart(tmp_path):
    path = tmp_path / 'registry.json'
    registry = EquipmentRegistry(path)
    assert registry.load() == {'slots': [None] * 9, 'default_equipment': ''}
    result = registry.register(0, ' wuk370a ', '세정 장비 A')
    assert len(result['slots']) == 9
    assert result['slots'][0] == {'id': 'WUK370A', 'name': '세정 장비 A', 'inspection_enabled': False}
    assert EquipmentRegistry(path).load()['default_equipment'] == 'WUK370A'
    registry.register(8, 'WUK370B', '세정 장비 B')
    registry.set_default('wuk370b')
    assert EquipmentRegistry(path).load()['default_equipment'] == 'WUK370B'
    assert sum(bool(s) for s in registry.load()['slots']) == 2


def test_equipment_favorites_persist_across_edits_and_restart(tmp_path):
    registry = EquipmentRegistry(tmp_path/'registry.json')
    registry.register(0, 'A', '설비 A')
    registry.register(1, 'B', '설비 B')
    registry.set_favorite('b', True)
    assert EquipmentRegistry(registry.path).load()['slots'][1]['favorite'] is True
    assert registry.load()['default_equipment'] == 'A'
    registry.register(1, 'B', '수정 설비 B', chamber_paths={})
    assert registry.load()['slots'][1]['favorite'] is True
    registry.set_favorite('A', True)
    registry.set_favorite('B', False)
    assert [e['id'] for e in registry.load()['slots'] if e and e.get('favorite')] == ['A']
    registry.remove(0, 'A')
    registry.register(0, 'C', '새 설비')
    assert not registry.load()['slots'][0].get('favorite')


def test_favorites_reject_unknown_ids_and_preserve_disk_on_failure(tmp_path):
    registry = EquipmentRegistry(tmp_path/'registry.json')
    registry.register(0, 'A', '설비 A')
    before = registry.load()
    for identifier, value in [('UNKNOWN', True), ('', True), ('A', 'false')]:
        with pytest.raises(ValueError):
            registry.set_favorite(identifier, value)
        assert registry.load() == before
    with patch('src.app.equipment_dashboard.os.replace', side_effect=OSError('disk full')):
        with pytest.raises(OSError):
            registry.set_favorite('A', True)
    assert registry.load() == before


def test_favorite_api_does_not_restart_inspection_or_change_default(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    from unittest.mock import Mock
    registry = EquipmentRegistry(tmp_path/'registry.json')
    registry.register(0, 'A', '설비 A')
    registry.register(1, 'B', '설비 B')
    monkeypatch.setattr(server, 'EQUIPMENT_REGISTRY', registry)
    cancel = Mock(); monkeypatch.setattr(server, '_cancel_for_path_change', cancel)
    client = TestClient(server.app)
    result = client.put('/api/equipment-dashboard/favorites/B', json={'favorite': True})
    assert result.status_code == 200
    assert result.json()['slots'][1]['favorite'] is True
    assert result.json()['default_equipment'] == 'A'
    assert client.put('/api/equipment-dashboard/favorites/B', json={'favorite': False}).json()['slots'][1]['favorite'] is False
    assert client.put('/api/equipment-dashboard/favorites/UNKNOWN', json={'favorite': True}).status_code == 400
    assert client.put('/api/equipment-dashboard/favorites/A', json={'favorite': 'false'}).status_code == 422
    cancel.assert_not_called()


@pytest.mark.parametrize('slot,identifier,name', [(-1,'A','A'),(9,'A','A'),(True,'A','A'),
    (0,'','A'),(0,'../A','A'),(0,'A'*65,'A'),(0,'A','x'*81)])
def test_invalid_registration_does_not_change_disk(tmp_path, slot, identifier, name):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    with pytest.raises(ValueError):
        registry.register(slot, identifier, name)
    assert registry.load()['slots'] == [None] * 9
    assert not registry.path.exists()


def test_duplicates_default_validation_and_editing(tmp_path):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    registry.register(0, 'A', '장비 A')
    with pytest.raises(ValueError):
        registry.register(1, 'a', '중복')
    with pytest.raises(ValueError):
        registry.set_default('B')
    registry.register(0, 'B', '정정한 장비')
    assert registry.load()['default_equipment'] == 'B'
    assert len(registry.load()['slots']) == 9


def test_atomic_save_failure_retains_registration(tmp_path):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    old = registry.register(0, 'A', '장비 A')
    with patch('src.app.equipment_dashboard.os.replace', side_effect=OSError('disk full')):
        with pytest.raises(OSError):
            registry.register(1, 'B', '장비 B')
    assert registry.load() == old
    assert list(tmp_path.iterdir()) == [registry.path]


def test_parallel_registrations_do_not_lose_slots(tmp_path):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: registry.register(i, 'EQ'+str(i), '장비 '+str(i)), range(9)))
    assert sum(bool(s) for s in registry.load()['slots']) == 9


def test_remove_restores_slot_and_reassigns_default(tmp_path):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    registry.register(0, 'A', '장비 A')
    registry.register(8, 'B', '장비 B')
    result = registry.remove(0, 'a')
    assert result['slots'][0] is None and len(result['slots']) == 9
    assert result['default_equipment'] == 'B'
    assert EquipmentRegistry(registry.path).load() == result
    assert registry.remove(0, 'A') == result
    result = registry.remove(8, 'B')
    assert result == {'slots': [None] * 9, 'default_equipment': ''}
    assert registry.register(0, 'C', '장비 C')['default_equipment'] == 'C'


def test_remove_protects_reused_slots_and_failed_writes(tmp_path):
    registry = EquipmentRegistry(tmp_path / 'registry.json')
    old = registry.register(0, 'A', '장비 A')
    for slot, identifier in [(0,'B'), (-1,'A'), (9,'A'), (True,'A')]:
        with pytest.raises(ValueError):
            registry.remove(slot, identifier)
        assert registry.load() == old
    with patch('src.app.equipment_dashboard.os.replace', side_effect=OSError('disk full')):
        with pytest.raises(OSError):
            registry.remove(0, 'A')
    assert registry.load() == old


def test_equipment_folders_are_persistent_and_used_as_scan_targets(tmp_path):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    assert registry.scan_targets() is None
    root=tmp_path/'equipment-A';(root/'DSV1').mkdir(parents=True);(root/'dsv2').mkdir()
    registry.register(0,'A','설비 A',str(root))
    registry.register(1,'B','설비 B','missing-B')
    assert EquipmentRegistry(registry.path).load()['slots'][0]['data_path']==str(root)
    assert registry.scan_targets()==[('dsv1',root/'DSV1'),('dsv2',root/'dsv2'),(None,root)]
    registry.remove(0,'A')
    assert registry.scan_targets()==[]  # explicit missing B must not inspect legacy folders
    registry.register(1,'B','설비 B','')
    assert registry.scan_targets() is None


@pytest.mark.parametrize('other',['A','A/subdir','A/../A'])
def test_different_equipment_can_share_or_overlap_folders(tmp_path,other):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    registry.register(0,'A','설비 A','A')
    registry.register(1,'B','설비 B',other)
    assert [e['id'] for e in registry.load()['slots'] if e]==['A','B']


def test_six_explicit_chamber_folders_persist_and_scan_independently(tmp_path):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    paths={f'dsv{i}':str(tmp_path/f'custom-input-{i}') for i in range(1,7)}
    for path in paths.values():
        Path(path).mkdir()
    registry.register(0,'A','설비 A',chamber_paths=paths)
    assert EquipmentRegistry(registry.path).load()['slots'][0]['chamber_paths']==paths
    assert registry.scan_targets()==[(ch,Path(path)) for ch,path in paths.items()]
    Path(paths['dsv4']).rmdir()
    assert registry.scan_targets()==[(ch,Path(path)) for ch,path in paths.items() if ch!='dsv4']
    registry.register(0,'A','설비 A',chamber_paths={})
    assert registry.scan_targets()==[]


def test_shared_equipment_paths_preserve_distinct_chambers_within_one_equipment(tmp_path):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    registry.register(0,'A','설비 A',chamber_paths={'dsv1':str(tmp_path/'one')})
    registry.register(1,'B','설비 B',chamber_paths={'dsv2':str(tmp_path/'one/sub')})
    previous=registry.load()
    with pytest.raises(ValueError,match='겹치지'):
        registry.register(1,'B','설비 B',chamber_paths={'dsv1':'same','dsv2':'same/sub'})
    assert registry.load()==previous
    with pytest.raises(ValueError,match='DSV1'):
        registry.register(1,'B','설비 B',chamber_paths={'dsv7':'invalid'})


def test_legacy_root_exposes_existing_case_sensitive_chamber_paths(tmp_path):
    registry=EquipmentRegistry(tmp_path/'registry.json')
    root=tmp_path/'A';(root/'dsv1').mkdir(parents=True)
    assert registry.chamber_paths({'data_path':str(root)})['dsv1']==str(root/'dsv1')


def test_explicit_chamber_route_drives_scan_targets(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    registry=EquipmentRegistry(tmp_path/'registry.json')
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'_read_history',lambda:[])
    monkeypatch.setattr(server,'_cancel_for_path_change',lambda:None)
    path=tmp_path/'arbitrary-name';path.mkdir()
    client=TestClient(server.app)
    response=client.put('/api/equipment-dashboard/slots/0',json={'id':'A','name':'설비 A','chamber_paths':{'dsv3':str(path)}})
    assert response.status_code==200
    assert server._scan_targets()==[('dsv3',path)]
    data=client.get('/api/equipment-dashboard?check_paths=true').json()
    assert len(data['slots'][0]['chamber_paths'])==6
    assert data['chamber_path_exists']['A']['dsv3'] is True
    assert data['chamber_path_exists']['A']['dsv1'] is False


def test_inspection_and_recipe_scan_use_only_the_requested_equipment(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    registry=EquipmentRegistry(tmp_path/'registry.json')
    a=tmp_path/'A';b=tmp_path/'B';a.mkdir();b.mkdir()
    registry.register(0,'A','설비 A',chamber_paths={'dsv1':str(a)})
    registry.register(1,'B','설비 B',chamber_paths={'dsv1':str(b)})
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'STATE',{'results':[]})
    called=[]
    def inspect(folder,**kwargs):
        called.append((folder,kwargs.get('chamber')))
        return {'n':1,'results':[]}
    monkeypatch.setattr(server,'run_inspection',inspect)
    monkeypatch.setattr(server,'_weighted_view_results',lambda values:values)
    monkeypatch.setattr(server,'_data_files',lambda path:[])
    monkeypatch.setattr(server,'_peek_recipes_map',lambda files:{})
    client=TestClient(server.app)
    for body,expected in (({'equipment':'B'},b),({'equipment':'a'},a),({},a)):
        called.clear()
        response=client.post('/api/inspect',json=body)
        assert response.status_code==200,response.text
        assert called==[(expected,'dsv1')]
        assert response.json()['per_folder'][0]['folder']==str(expected)
    response=client.get('/api/scan-recipes',params={'equipment':'B'})
    assert response.status_code==200
    assert response.json()['folders']==[str(b)]
    called.clear()
    assert client.post('/api/inspect',json={'equipment':'UNKNOWN'}).status_code==400
    assert called==[]
    assert client.get('/api/scan-recipes',params={'equipment':'UNKNOWN'}).status_code==400
    # Automatic monitoring still scans all registered equipment, independent of the browser.
    assert server._scan_targets()==[('dsv1',a),('dsv1',b)]
    registry.register(1,'B','설비 B',chamber_paths={})
    called.clear()
    server.STATE['results']=[{'wafer_id':'A_previous','equipment':'A'}]
    response=client.post('/api/inspect',json={'equipment':'B'})
    assert response.status_code==200
    assert response.json()['results']==[]
    assert called==[]


def test_live_folder_routes_feed_manual_and_automatic_scan_targets(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    from unittest.mock import Mock
    registry=EquipmentRegistry(tmp_path/'registry.json')
    monkeypatch.setattr(server,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(server,'_read_history',lambda:[])
    cancelled=Mock();monkeypatch.setattr(server,'_cancel_for_path_change',cancelled)
    client=TestClient(server.app)
    a=tmp_path/'A';(a/'DSV1').mkdir(parents=True)
    response=client.put('/api/equipment-dashboard/slots/0',json={'id':'A','name':'설비 A','data_path':str(a)})
    assert response.status_code==200
    assert cancelled.call_count==1
    metadata=client.get('/api/equipment-dashboard?check_paths=true').json()
    assert metadata['data_path_exists']=={'A':True}
    assert server._scan_targets()==[('dsv1',a/'DSV1'),(None,a)]
    response=client.put('/api/equipment-dashboard/slots/1',json={'id':'B','name':'설비 B','data_path':str(a/'DSV1')})
    assert response.status_code==200
    missing=tmp_path/'missing'
    client.put('/api/equipment-dashboard/slots/0',json={'id':'A','name':'설비 A','data_path':str(missing)})
    assert server._scan_targets()==[(None,a/'DSV1')]
    assert client.get('/api/equipment-dashboard?check_paths=true').json()['data_path_exists']=={'A':False,'B':True}
    client.delete('/api/equipment-dashboard/slots/0',params={'equipment':'A'})
    client.delete('/api/equipment-dashboard/slots/1',params={'equipment':'B'})
    assert cancelled.call_count==5
    legacy=tmp_path/'legacy';inbox=tmp_path/'inbox'
    monkeypatch.setattr(server,'_active_chamber_dirs',lambda:[('dsv1',legacy)])
    monkeypatch.setattr(server,'_inbox',lambda:inbox)
    assert server._scan_targets()==[('dsv1',legacy),(None,inbox)]


def test_exact_equipment_identity_and_legacy_filename_scope():
    rows = [dict(wafer_id='WUK370A_wafer'), dict(wafer_id='WUK370B*wafer'),
            dict(wafer_id='WUK370AB_wafer'), dict(wafer_id='old', tool='wuk370a'),
            dict(wafer_id='WUK370A_wafer', equipment='WUK370B')]
    original = copy.deepcopy(rows)
    assert len(equipment_rows(rows, 'wuk370a')) == 2
    assert len(equipment_rows(rows, 'WUK370B')) == 2
    assert equipment_rows(rows, '') is rows
    assert equipment_rows(rows, 'WUK370') == []
    assert row_equipment(rows[-1]) == 'WUK370B'
    assert rows == original


def test_overview_chamber_status_and_cache_isolated_per_equipment():
    a = row('WUK370A_wafer', tcn=component(.2))
    b = row('WUK370B_wafer', tcn=component(2))
    rows = [a, b]
    ns = fixture_api(rows)
    ns['equipment_rows'] = equipment_rows
    ns['_PRESET_HRS'] = {'1h': 1}
    cache = {}
    ns['_agg_cached'] = lambda kind, key, count: cache.get((kind, key, count))
    def store(kind, key, count, result):
        cache[(kind, key, count)] = result
        return result
    ns['_agg_store'] = store
    first = ns['api_overview'](rng='1h', scale='day', score_model='integrated', equipment='WUK370A')
    second = ns['api_overview'](rng='1h', scale='day', score_model='integrated', equipment='WUK370B')
    assert first['hour']['total'] == second['hour']['total'] == 1
    assert first['hour_chambers'][0]['ng'] == 0
    assert second['hour_chambers'][0]['ng'] == 1
    assert first['hour_chambers'][0]['total'] == second['hour_chambers'][0]['total'] == 1
    assert sum(key[0]=='overview' for key in cache) == 2
    assert sum(key[0]=='overview-cohort' for key in cache) == 2
    missing = ns['api_overview'](rng='1h', scale='day', score_model='integrated', equipment='UNKNOWN')
    assert missing['hour']['total'] == 0
    assert all(c['total'] == 0 for c in missing['hour_chambers'])
    assert rows == [a, b]


def test_equipment_scope_is_forwarded_to_selected_scores_and_exports():
    tree = ast.parse(Path('src/app/server.py').read_text())
    funcs = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ['api_overview','api_dispersion','api_scatter','api_wafer_list','chamber_overview']:
        assert any(a.arg == 'equipment' for a in funcs[name].args.args)
    calls = [n for n in ast.walk(funcs['api_overview_selection']) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id in ['api_overview','api_scatter']]
    assert len(calls) == 2 and all(any(k.arg == 'equipment' for k in c.keywords) for c in calls)
    call = next(n for n in ast.walk(funcs['api_export_html']) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'api_scatter')
    assert any(k.arg == 'equipment' for k in call.keywords)


def test_export_opens_overview_without_live_registration_assets():
    from src.app.export_html import build_export_html
    source = Path('src/app/static/index.html').read_text()
    result = build_export_html(source, [], {}, {'model_id':'fixture'})
    assert '<div class="view active" id="view-overview">' in result
    assert 'src="/static/equipment_dashboard.js"' not in result
    assert 'href="/static/equipment_dashboard.css"' not in result
    assert 'data-view="equipment-dashboard"' not in result
    assert 'id="equipmentFavoritesPanel"' not in result
    assert 'onclick="EquipmentDashboard.openCurrent()"' not in result


def test_live_routes_registration_overview_and_scatter(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    client = TestClient(server.app)
    monkeypatch.setattr(server, 'EQUIPMENT_REGISTRY', EquipmentRegistry(tmp_path / 'registry.json'))
    a = row('WUK370A_wafer', tcn=component(.2))
    b = row('WUK370B_wafer', tcn=component(2))
    for r, value in [(a,.2),(b,2)]:
        r.update(score=value, threshold=1., ratio_thr=value)
    monkeypatch.setattr(server, '_read_history', lambda: [a,b])
    monkeypatch.setattr(server, '_history_for_current_model', lambda equipment_ids=None: [a,b])
    monkeypatch.setattr(server, '_raw_history_for_current_model', lambda equipment_ids=None: [a,b])
    monkeypatch.setattr(server, '_relive_rows', lambda rows:rows)
    monkeypatch.setattr(server, '_model_id', lambda: 'fixture')
    monkeypatch.setattr(server, '_auxiliary_config', lambda: {})
    monkeypatch.setattr(server.ISCORE, 'status_versions', lambda *args: {})
    monkeypatch.setattr(server.ISCORE, 'current_components', lambda r,v: r.get('score_components',{}))
    monkeypatch.setattr(server, '_agg_cached', lambda *args: None)
    monkeypatch.setattr(server, '_agg_store', lambda *args: args[-1])
    monkeypatch.setattr(server, '_SCATTER_CACHE', {'sig':None,'map':{}})
    monkeypatch.setattr(server, '_recipe_mult_sig', lambda: '')
    monkeypatch.setattr(server, '_score_mode', lambda: 'sum')
    monkeypatch.setattr(server, '_display_rule', lambda: {'bands':{'warn':2,'crit':3}})
    assert len(client.get('/api/equipment-dashboard').json()['slots']) == 9
    for slot, identifier in [(0,'WUK370A'), (8,'WUK370B')]:
        assert client.put('/api/equipment-dashboard/slots/'+str(slot), json={'id':identifier,'name':identifier}).status_code == 200
    assert client.put('/api/equipment-dashboard/default', json={'equipment':'WUK370B'}).json()['default_equipment'] == 'WUK370B'
    assert client.put('/api/equipment-dashboard/slots/9', json={'id':'C','name':'C'}).status_code == 400
    for identifier, bad in [('WUK370A',0),('WUK370B',1)]:
        result=client.get('/api/overview', params={'range':'1h','scale':'day','score_model':'integrated','equipment':identifier})
        assert result.status_code == 200, result.text
        assert result.json()['hour']['total'] == 1
        assert result.json()['hour']['bad'] == bad
        result=client.get('/api/scatter', params={'equipment':identifier})
        assert result.status_code == 200, result.text
        assert [p['equipment'] for p in result.json()['points']] == [identifier]
    assert client.delete('/api/equipment-dashboard/slots/0',params={'equipment':'WUK370B'}).status_code==400
    deleted=client.delete('/api/equipment-dashboard/slots/8',params={'equipment':'WUK370B'})
    assert deleted.status_code==200
    assert deleted.json()['slots'][8] is None
    assert deleted.json()['default_equipment']=='WUK370A'
    assert server._read_history()==[a,b]


def test_optional_equipment_name_persists_empty_and_omitted_api(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server as s
    registry=EquipmentRegistry(tmp_path/'registry.json')
    monkeypatch.setattr(s,'EQUIPMENT_REGISTRY',registry)
    monkeypatch.setattr(s,'_cancel_for_path_change',lambda *args,**kwargs:None)
    registry.register(0,'A','   ')
    assert registry.load()['slots'][0]['name']==''
    req=s.EquipmentRegistrationReq(id='B')
    assert req.name==''
    registry.register(1,req.id,req.name)
    assert registry.load()['slots'][1]['name']==''
