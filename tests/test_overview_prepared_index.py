"""Full startup preparation warms the history reused by date and card queries."""
import datetime as dt
from pathlib import Path
import numpy as np
import pytest
from src.app import server as s
from src.app.runtime_cache import HistoryIndex, JsonResponseCache
from test_chamber_status_store import write, scoped


@pytest.fixture
def prepared_setup(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'ARCHIVE_DIR',tmp_path)
    monkeypatch.setattr(s,'ENGINE',s.EquipmentEngineRouter(s.Engine()))
    monkeypatch.setattr(s,'_registered_equipment_models',lambda:{})
    monkeypatch.setattr(s,'_model_id',lambda:'fixture')
    monkeypatch.setattr(s,'_view_model_id',lambda:'fixture')
    monkeypatch.setattr(s,'_HIST_IDX',dict(built=False,rows={},by_stem={},sorted=None,revision=0,epoch=str(tmp_path)))
    monkeypatch.setattr(s,'_HISTORY_INDEX',HistoryIndex())
    monkeypatch.setattr(s,'_AGG_CACHE',JsonResponseCache())
    monkeypatch.setattr(s,'_OVERVIEW_OPTIONS_CACHE',JsonResponseCache(max_bytes=4096))
    monkeypatch.setattr(s,'_agg_sig',lambda:('fixture',))
    monkeypatch.setattr(s,'_display_rule',lambda:dict(mode='raw',bands={}))
    monkeypatch.setattr(s.ISCORE,'status_versions',lambda *args:{})
    monkeypatch.setattr(s,'_auxiliary_config',lambda:{})
    monkeypatch.setattr(s,'_overview_model_rows',lambda rows,mode:[dict(row,band='ok',ratio_thr=.5,score=.5,threshold=1.,verdict='OK') for row in rows])
    return tmp_path


def test_full_preparation_warms_dates_and_cards_without_more_npz_reads(prepared_setup,monkeypatch):
    root=prepared_setup;stamp=dt.datetime.now()-dt.timedelta(seconds=1);old=stamp-dt.timedelta(days=90)
    write(scoped(root,stamp)/'a.npz',stamp)
    for i in range(20):write(scoped(root,old)/f'old{i}.npz',old)
    write(scoped(root,stamp,'B')/'foreign.npz',stamp,'B')
    load=np.load;reads=[]
    def tracked(path,*args,**kwargs):reads.append(Path(path));return load(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',tracked)
    status=s.api_overview(rng='1h',scale='day',score_model='integrated',equipment='A')
    assert s._HIST_IDX['built'] and len(reads)==22 and status['hour']['total']==1
    reads.clear()
    day=stamp.date().isoformat()
    options=s.api_overview_options(equipment='A',rng='custom',start=day+'T00:00:00',end=day+'T23:59:59')
    assert options['count']==1 and options['chambers']==['dsv1'] and not reads
    card=s.api_overview(equipment='A',rng='custom',scale='day',start=day+'T00:00:00',end=day+'T23:59:59',score_model='integrated')
    assert card['summary']['total']==1 and not reads
    oldday=old.date().isoformat()
    assert s.api_overview_options(equipment='A',rng='custom',start=oldday,end=oldday+'T23:59:59')['count']==20
    assert not reads
