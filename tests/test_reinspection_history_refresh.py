"""Reinspection must replace stale display projections without changing row count."""
import copy
import time
import threading
from src.app import integrated_scores as scoring
from test_score_normalization import contract
import test_wafer_score_override as helpers


def history_namespace():
    ns = helpers.OverrideTests().server()
    from src.app.equipment_models import EquipmentEngineRouter
    from src.app.equipment_dashboard import row_equipment
    ns.update(time=time,EquipmentEngineRouter=EquipmentEngineRouter,row_equipment=row_equipment,_view_model_id=lambda:ns['_model_id']())
    ns.update(_HIST_IDX=dict(built=True, rows={}, by_stem={}, sorted=None),
              _HIST_LOCK=threading.RLock(), _hist_index_ensure=lambda: None,
              _SCATTER_CACHE=dict(sig='old', map={'old': True}), _AGG_CACHE={},
              _load_ntp=lambda: None, _flush_ntp=lambda: None,
              _NTP={}, _NTP_LOCK=threading.RLock())
    return helpers.functions('src/app/server.py', {'_append_history', '_read_history'}, ns)


def record(version, score=0.8):
    return dict(wafer_id='wafer', chamber='DSV2', recipe='29a', score_raw=score,
                threshold_raw=1.0, score=score, threshold=1.0, verdict='OK',
                score_components={'step_time': dict(available=True, score=score,
                    threshold=1.0, ratio=score, group='all', artifact_digest=version,
                    selection_mode='per_chamber')})


def test_reinspection_replaces_version_mismatch_in_scatter_projection():
    ns = history_namespace()
    current = dict(step_time='current', legacy_step_time=['current'], selection_mode='per_chamber',
                   normalization={'step_time': {'groups': {'all': contract()}, 'digest': 'fixture'}})
    def projected():
        live = ns['_relive_rows'](ns['_read_history']())
        return scoring.current_components(live[0], current)
    ns['_append_history']([record('previous')])
    old = projected()
    assert old['step_time']['current_model_status'] == 'different'
    assert not old['step_time']['scaling_applied']
    ns['_append_history']([record('current')])
    assert len(ns['_read_history']()) == 1
    new = projected()
    assert new['step_time']['current_model_status'] == 'current'
    assert new['step_time']['scaling_applied']
    assert new['normalized_integrated']['available_models'] == ['step_time']
    assert new['normalized_integrated']['ratio'] == (0.8-0.4)/0.6


def test_reinspection_updates_same_model_scores_and_dashboard_aggregates():
    ns = history_namespace()
    ns['_append_history']([record('current', 0.5)])
    before = ns['_relive_rows'](ns['_read_history']())
    ns['_AGG_CACHE']['old-dashboard'] = copy.deepcopy(before)
    ns['_append_history']([record('current', 2.0)])
    after = ns['_relive_rows'](ns['_read_history']())
    assert after[0]['score_raw'] == 2.0
    assert after[0]['score_components']['step_time']['score'] == 2.0
    assert before[0]['score_components']['step_time']['score'] == 0.5
    assert not ns['_AGG_CACHE']
