"""Selected equipment bounds score restoration and all-sensor preparation."""
import ast
import datetime as dt
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from src.app.equipment_dashboard import row_equipment
from src.app.history_periods import HistoryPeriods
from tests.test_all_sensor_disk_cache import page


def test_unselected_router_equipment_never_enters_model_or_score_restoration():
    class Router:
        equipment = ''
    rows = {
        name: [dict(equipment=name, wafer_id=name+'_1', ts='2026-12-01T00:00:00')]
        for name in ('EQ_A', 'EQ_B')
    }
    snapshot = dict(equipment=rows)
    scopes, scored = [], []
    @contextmanager
    def scope(equipment):
        scopes.append(equipment)
        engine.equipment = equipment
        try:
            yield
        finally:
            engine.equipment = ''
    engine = Router()
    ns = dict(ENGINE=engine, EquipmentEngineRouter=Router, _HIST_LOCK=threading.RLock(),
              _indexed_history=lambda: snapshot, _model_id=lambda: 'fixture',
              _raw_history_matching_rows=lambda values, snapshot: values,
              _relive_rows=lambda values: scored.extend(values) or values,
              _registered_equipment_models=lambda: True, _equipment_model_scope=scope,
              row_equipment=row_equipment, _parse_ts=dt.datetime.fromisoformat)
    node = next(n for n in ast.parse(Path('src/app/server.py').read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == '_history_for_periods')
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<server>', 'exec'), ns)
    periods = HistoryPeriods(json.dumps([[1796083200000, 1796169600000]]), 'UTC')
    result = ns['_history_for_periods'](periods, frozenset(['EQ_A']))
    assert [r['equipment'] for r in result] == ['EQ_A']
    assert scopes == ['EQ_A']
    assert [r['equipment'] for r in scored] == ['EQ_A']
    scopes.clear(); scored.clear()
    assert ns['_history_for_periods'](periods, frozenset()) == []
    assert not scopes and not scored
    result = ns['_history_for_periods'](periods, frozenset(['EQ_A', 'EQ_B']))
    assert {r['equipment'] for r in result} == {'EQ_A', 'EQ_B'}


def test_foreground_and_background_only_request_selected_equipment(page):
    page.evaluate('''async()=>{
      window.metadataURLs=[];const base=window.fetch;
      window.fetch=async(url,opts)=>{if(url.startsWith('/api/scatter?'))metadataURLs.push(url);return base(url,opts);};
      const s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;
      FullAnalysis.setSelection({analysis:{points:waferHistory.filter(p=>p.tool==='EQ_A')}},'fixture');
      await FullAnalysis.init();
    }''')
    page.wait_for_function('FullAnalysis.state.backgroundQuery&&!FullAnalysis.state.backgroundQuery.active')
    assert page.evaluate("JSON.parse(new URL(metadataURLs.at(-1),'http://fixture.test').searchParams.get('equipments'))") == ['EQ_A']
    assert page.evaluate("FullAnalysis.state.history.every(p=>p.tool==='EQ_A')")
    assert page.evaluate("FullAnalysis.state.source._warmCohortCount") == 24
    assert page.evaluate("requests.every(r=>r.wafers.every(p=>waferHistory.find(w=>w.wafer_id===p.wid).tool==='EQ_A'))")
    # Explicitly selecting both allows both; changing scope must fetch fresh metadata.
    page.evaluate('''()=>{const s=FullAnalysis.state;s.equipments=['EQ_A','EQ_B'];s.equipmentInitialized=true;s.equipmentChambers.EQ_B=['dsv1','dsv2'];document.querySelector('.fa-query').click();}''')
    page.wait_for_function('FullAnalysis.state.backgroundQuery&&!FullAnalysis.state.backgroundQuery.active&&!FullAnalysis.state.pendingQuery')
    assert page.evaluate("JSON.parse(new URL(metadataURLs.at(-1),'http://fixture.test').searchParams.get('equipments'))") == ['EQ_A','EQ_B']
    assert page.evaluate("FullAnalysis.state.source._warmCohortCount") == 48
    assert page.evaluate("requests.some(r=>r.wafers.some(p=>waferHistory.find(w=>w.wafer_id===p.wid).tool==='EQ_B'))")
    page.evaluate("()=>{window.oldController=new AbortController();FullAnalysis.state.backgroundQuery={active:true,controller:oldController,points:waferHistory.slice(),source:FullAnalysis.state.source};document.querySelector('.fa-equipments input[value=EQ_B]').click();}")
    assert page.evaluate('oldController.signal.aborted')
    assert page.evaluate("FullAnalysis.state.display.current.every(p=>p.tool==='EQ_A')")
