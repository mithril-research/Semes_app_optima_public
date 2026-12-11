"""Direct detail filters before restoration and avoids measurement reads for metadata."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from src.app import server
from tests.test_history_search import history_setup


def test_direct_history_filters_equipment_date_and_wafer_before_restoring(history_setup,monkeypatch):
    engine,router,rows,client=history_setup
    engine.model=SimpleNamespace();engine.bundle_id='current-model'
    rows[:]=[
        dict(rows[0],model='current-model',date='2026-10-19',ts='2026-10-19T23:59:00',lot='LOT',wafer_id='A*first'),
        dict(rows[0],model='current-model',ts='2026-10-20T00:01:00',lot='LOT',wafer_id='A*target'),
        dict(rows[0],model='current-model',lot='OTHER',wafer_id='A*other'),
        dict(rows[0],model='current-model',equipment='B',wafer_id='B*target'),
    ]
    restored=[]
    def restore(selected):
        restored.extend(r['wafer_id'] for r in selected);return selected
    monkeypatch.setattr(server,'_relive_rows',restore)
    monkeypatch.setattr(server,'_archive_path',lambda *args:Path('/missing/archive'))
    response=client.get('/api/history/range',params=dict(start='2026-10-20',end='2026-10-20',wid='A*target',equipment='A'))
    assert response.status_code==200,response.text
    wafers=response.json()['wafers']
    assert [w['wafer_id'] for w in wafers]==restored==['A*target']
    assert not wafers[0]['lot_first']  # The previous day's first wafer still counts.
    restored.clear()
    response=client.get('/api/history/range',params=dict(start='2026-10-20',end='2026-10-20',equipment='A'))
    assert {w['wafer_id'] for w in response.json()['wafers']}=={'A*target','A*other'}
    assert set(restored)=={'A*target','A*other'}


def test_metadata_and_components_never_inflate_measurement_arrays(history_setup,tmp_path,monkeypatch):
    engine,router,rows,client=history_setup
    path=tmp_path/'wafer.npz';meta=dict(wafer_id='A*old',date='2026-10-20',chamber='dsv1',recipe='R',score_components={'cylinder':{'available':True,'ratio':1.2}})
    # Deliberately unreadable with allow_pickle=False: a full archive read must fail.
    np.savez_compressed(path,meta_json=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8),actual=np.array([{'forbidden':'measurement'}],dtype=object))
    monkeypatch.setattr(server,'_archive_path',lambda *args:path)
    def forbidden(*args):raise AssertionError('metadata API must not load full matrices')
    monkeypatch.setattr(server,'_load_archive',forbidden)
    monkeypatch.setattr(server,'_auxiliary_config',lambda:{})
    monkeypatch.setattr(server.ISCORE,'status_versions',lambda *args:{})
    monkeypatch.setattr(server.ISCORE,'current_components',lambda saved,current:saved['score_components'])
    response=client.get('/api/archive/2026-10-20/A*old?equipment=A')
    assert response.status_code==200 and response.json()['wafer_id']=='A*old'
    response=client.get('/api/archive/2026-10-20/A*old/score-components?equipment=A')
    assert response.status_code==200 and response.json()['cylinder']['ratio']==1.2


def test_selected_score_post_carries_equipment_context(history_setup,tmp_path,monkeypatch):
    from src.app import app_sensor_scores
    engine,router,rows,client=history_setup;scopes=[]
    monkeypatch.setattr(server,'_view_model_id',lambda:'fixture')
    monkeypatch.setattr(server,'_current_history_wafer_ids',lambda:(scopes.append(router.equipment) or frozenset(['A*old'])))
    monkeypatch.setattr(server,'_load_archive',lambda *args:{'meta':{'sensor_cols':['S']},'z':np.ones((2,1)),'step':np.ones(2)})
    model=SimpleNamespace(art=tmp_path,model=SimpleNamespace(sensor_cols=['S']),wafer_score_override=None)
    monkeypatch.setattr(server,'_engine_for_wafer',lambda *args:model)
    monkeypatch.setattr(app_sensor_scores,'load_reference',lambda *args:None)
    monkeypatch.setattr(app_sensor_scores,'sensor_scores',lambda *args,**kw:dict(total_ratio=.5,total_score=1,total_threshold=2,sensors=[{'sensor':'S','ratio':.5}]))
    monkeypatch.setattr(server,'apply_selected_override',lambda result,*args:result)
    response=client.post('/api/scatter/steps',json=dict(model_id='fixture',equipment='A',steps=[1],sensors=['S'],wafers=[{'date':'2026-10-20','wid':'A*old'}]))
    assert response.status_code==200,response.text
    assert scopes==['A'] and response.json()['wafers'][0]['ratio']==.5
