from test_equipment_models import equipment_setup, apply
from src.app import server
from src.app.inspection_control import InspectionControl


def test_manual_requests_use_registered_equipment_folders_and_own_models(equipment_setup,tmp_path,monkeypatch):
    router,store,busy,client=equipment_setup
    for key in ('A','B'):assert apply(client,tmp_path,key).status_code==200
    monkeypatch.setattr(server,'INSPECTION_CONTROL',InspectionControl())
    monkeypatch.setattr(server,'STATE',{'results':[],'recs':{},'folder':str(tmp_path)})
    monkeypatch.setattr(server,'_load_app_config',lambda:{})
    monkeypatch.setattr(server,'_weighted_view_results',lambda rows:rows)
    visited=[]
    def inspect(folder,**kwargs):
        eq=router.equipment;visited.append((eq,folder,router.bundle_id))
        return dict(n=1,results=[dict(wafer_id=eq+'*w',equipment=eq,chamber='dsv1',recipe='R',score=.5,threshold=1.,verdict='OK')])
    monkeypatch.setattr(server,'run_inspection',inspect)
    for key in ('A','B'):
        response=client.post('/api/inspect',json={'equipment':key})
        assert response.status_code==200,response.text
        assert response.json()['results'][0]['equipment']==key
    assert visited==[('A',tmp_path/'dataA','model-A'),('B',tmp_path/'dataB','model-B')]
    response=client.post('/api/inspect',json={'equipment':'B','folder':str(tmp_path/'custom')})
    assert response.status_code==200 and visited[-1]==('B',tmp_path/'custom','model-B')
