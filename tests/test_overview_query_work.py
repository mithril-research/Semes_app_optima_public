"""Only visible-period and live-hour rows reach expensive score restoration."""
import ast,copy,datetime as dt,json,subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.app import server as s
from test_overview_score_models import fixture_api,component
from test_overview_prepared_index import prepared_setup
from test_runtime_cache import aggregate_setup


class Clock(dt.datetime):
    current=dt.datetime(2026,12,9,12)
    @classmethod
    def now(cls,tz=None):return cls.fromisoformat(cls.current.isoformat())


def frozen(ns):
    ns['dt']=SimpleNamespace(**{**vars(dt),'datetime':Clock})
    ns['_PRESET_HRS']={'1h':1,'6h':6}
    return ns


def wafer(wid,stamp,chamber='dsv1',recipe='R',equipment='A'):
    return dict(wafer_id=wid,ts=stamp,recipe=recipe,equipment=equipment,chamber=chamber,
                verdict='OK',band='ok',ratio_thr=.5,score_components={'tcn':component(.5)})


def test_period_filters_precede_restore_and_include_independent_live_hour():
    rows=[wafer('old'+str(i),'2026-01-01T12:00:00') for i in range(4000)]
    rows += [wafer('target','2026-12-01T12:00:00'),wafer('live','2026-12-09T11:30:00'),
             wafer('other-chamber','2026-12-01T12:00:00','dsv2'),wafer('other-recipe','2026-12-01T12:00:00',recipe='OTHER'),
             wafer('other-equipment','2026-12-01T12:00:00',equipment='B')]
    ns=frozen(fixture_api(rows));restored=[]
    ns['equipment_rows']=lambda data,owner:[r for r in data if r['equipment']==owner]
    ns['_relive_rows']=lambda data:(restored.extend(r['wafer_id'] for r in data) or data)
    result=ns['api_overview'](rng='custom',scale='day',equipment='A',partition_chamber='dsv1',recipes='R',
                              start='2026-12-01T00:00:00',end='2026-12-01T23:59:59',score_model='integrated')
    assert restored==['target','live']
    assert result['summary']['total']==result['hour']['total']==1
    assert rows[0]['score_components']['tcn']['normalized_ratio']==.5


@pytest.mark.parametrize('rng',['custom','all','recent30','1h'])
@pytest.mark.parametrize('scale',['day','week','month'])
@pytest.mark.parametrize('mode',['original','integrated','tcn','cylinder','step_time'])
def test_counts_and_bounds_equal_previous_version(rng,scale,mode):
    rows=[wafer('w'+str(i),(Clock.current-dt.timedelta(days=i,hours=1)).isoformat(),'dsv1' if i%2 else 'dsv2') for i in range(45)]
    rows += [wafer('live','2026-12-09T11:50:00'),wafer('future','2026-12-09T12:00:10'),
             wafer('duplicate','2026-12-01T12:00:00'),wafer('duplicate','2026-12-10T12:00:00')]
    for r in rows:
        r['score_components'].update(cylinder=component(1.1),step_time=component(.6))
    current=frozen(fixture_api(rows));previous=frozen(fixture_api(rows))
    baseline=subprocess.check_output(['git','show','4796bc3:src/app/server.py'],text=True)
    names={'api_overview','_overview_model_rows','_range_window','_recent_n_window'}
    nodes=[n for n in ast.parse(baseline).body if isinstance(n,ast.FunctionDef) and n.name in names]
    for node in nodes:node.decorator_list=[]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<baseline>','exec'),previous)
    # The current fixture's range helper also needs the preset/recent30 helper.
    recent=next(n for n in nodes if n.name=='_recent_n_window')
    exec(compile(ast.Module(body=[recent],type_ignores=[]),'<recent>','exec'),current)
    for partition in ['', 'dsv1', 'dsv2']:
        args=dict(rng=rng,scale=scale,score_model=mode,chambers='dsv1,dsv2',partition_chamber=partition,
                  start='2026-12-01T00:00:00',end='2026-12-03T23:59:59')
        assert current['api_overview'](**args)==previous['api_overview'](**args)


def test_one_auxiliary_snapshot_per_request_and_new_request_detects_changed_contract(aggregate_setup,monkeypatch):
    server,aux=aggregate_setup;calls=[];processed=[]
    monkeypatch.setattr(server.ISCORE,'status_versions',lambda *args:(calls.append(1) or copy.deepcopy(aux)))
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda *args:[])
    monkeypatch.setattr(server,'_overview_model_rows',lambda rows,model:(processed.append(1) or rows))
    args=dict(rng='custom',scale='day',start='2026-12-01',end='2026-12-02',score_model='integrated')
    server.api_overview(**args);assert len(calls)==1 and len(processed)==1
    server.api_overview(**args);assert len(calls)==2 and len(processed)==1
    aux['version']=2
    server.api_overview(**args);assert len(calls)==3 and len(processed)==2


def test_changed_generation_during_calculation_does_not_publish_old_data(aggregate_setup,monkeypatch):
    server,aux=aggregate_setup
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda *args:[])
    processed=[]
    def calculate(rows,model):
        processed.append(1)
        if len(processed)==1:server._HIST_IDX['revision']+=1
        return rows
    monkeypatch.setattr(server,'_overview_model_rows',calculate)
    args=dict(rng='custom',scale='day',start='2026-12-01',end='2026-12-02',score_model='integrated')
    server.api_overview(**args);server.api_overview(**args)
    assert len(processed)==2


def test_live_hour_boundaries_remain_current_when_period_cohort_is_reused(aggregate_setup,monkeypatch):
    server,_=aggregate_setup;clock=[0.];server._AGG_CACHE.clock=lambda:clock[0]
    monkeypatch.setattr(server,'dt',SimpleNamespace(**{**vars(dt),'datetime':Clock}))
    Clock.current=dt.datetime(2026,12,9,12)
    rows=[wafer('target','2026-12-01T12:00:00'),wafer('leaves','2026-12-09T11:00:03'),wafer('enters','2026-12-09T12:00:05')]
    monkeypatch.setattr(server,'_raw_history_for_current_model',lambda *args:rows)
    monkeypatch.setattr(server,'_relive_rows',lambda rows:rows)
    processed=[]
    monkeypatch.setattr(server,'_overview_model_rows',lambda rows,model:(processed.append(len(rows)) or rows))
    args=dict(rng='custom',scale='day',start='2026-12-01',end='2026-12-01T23:59:59',score_model='integrated')
    try:
        first=server.api_overview(**args);assert first['summary']['total']==1 and first['hour']['total']==1
        clock[0]=6.;Clock.current+=dt.timedelta(seconds=6)
        second=server.api_overview(**args);assert second['summary']['total']==1 and second['hour']['total']==1
        assert processed==[3], 'fixed period calibration reuses a bounded clock-margin cohort'
    finally:Clock.current=dt.datetime(2026,12,9,12)


def test_legacy_missing_lengths_keep_full_population_estimation():
    rows=[wafer('old','2026-01-01T12:00:00'),wafer('target','2026-12-01T12:00:00')]
    ns=frozen(fixture_api(rows));requested=[]
    ns['_display_rule']=lambda:dict(mode='per_tp',ntp_estimate=True,bands={})
    ns['_history_for_current_model']=lambda:(requested.append('complete') or [dict(row,n_tp=12,ntp_est=True) for row in rows])
    ns['_relive_rows']=lambda rows:pytest.fail('legacy population estimates cannot be based only on selected dates')
    scored=[];original=ns['_overview_model_rows']
    ns['_overview_model_rows']=lambda rows,mode:(scored.extend(rows) or original(rows,mode))
    result=ns['api_overview'](rng='custom',scale='day',start='2026-12-01',end='2026-12-01T23:59:59',score_model='integrated')
    assert requested==['complete'] and result['summary']['total']==1
    assert [(r['wafer_id'],r['n_tp']) for r in scored]==[('target',12)]


def test_raw_membership_does_not_visit_other_registered_equipment(monkeypatch):
    from contextlib import contextmanager
    from src.app.equipment_models import EquipmentEngineRouter
    router=EquipmentEngineRouter(s.Engine());visited=[]
    for name in ['A','B']:
        engine=s.Engine();engine.model=SimpleNamespace();router._equipment_roots[name]=engine
    snapshot={'equipment':{name:[dict(wafer('wafer-'+name,'2026-12-01T12:00:00',equipment=name),model='model-'+name)] for name in ['A','B']},'matched':{}}
    @contextmanager
    def scope(name):
        visited.append(name)
        with router.using_equipment(name):yield
    monkeypatch.setattr(s,'ENGINE',router)
    monkeypatch.setattr(s,'_indexed_history',lambda:snapshot)
    monkeypatch.setattr(s,'_registered_equipment_models',lambda:{'A':{},'B':{}})
    monkeypatch.setattr(s,'_equipment_model_scope',scope)
    monkeypatch.setattr(s,'_model_id',lambda:'model-'+router.equipment)
    monkeypatch.setattr(s,'_archive_model_matches',lambda a,b:a==b)
    result=s._raw_history_for_current_model({'A'})
    assert [r['wafer_id'] for r in result]==['wafer-A'] and visited==['A']


def test_overview_request_context_is_released_after_failure(monkeypatch):
    def fails():
        assert s._OVERVIEW_CONTEXT.get()=={}
        raise ValueError('fixture')
    with pytest.raises(ValueError):s._overview_request(fails)()
    assert s._OVERVIEW_CONTEXT.get() is None
