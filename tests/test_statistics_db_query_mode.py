"""DB-first query, unchanged legacy fast path, and explicit-query graph release."""
import sqlite3
from unittest.mock import patch
from src.app.sensor_differences import difference_series
from src.app import persisted_trends as store
from tests.test_persisted_trends import fixture_archive, summary_reader
from tests.test_portable_step_summaries import legacy_database
from tests.test_all_sensor_disk_cache import page, prepare_all


def test_unchanged_bfa_legacy_db_is_read_without_npz_or_digest_or_rewrite(tmp_path):
    path,arch,arrays=fixture_archive(tmp_path)
    snapshot=store.make_snapshot(arch);legacy_database(path,snapshot)
    expected=difference_series(arch,summary_sensors=['T1'])
    def forbidden(*args,**kwargs):raise AssertionError('legacy DB hit must not inspect source contents or rewrite DB')
    with patch('numpy.load',side_effect=forbidden),patch.object(store,'content_digest',side_effect=forbidden),patch.object(store,'_write_store',side_effect=forbidden):
        assert summary_reader(path)['_trend_summary']('2026-12-01','w',summary_sensors=['T1'])['summary']==expected
    with sqlite3.connect(store.database_path(path)) as db:
        assert 'identity' not in {row[1] for row in db.execute('PRAGMA table_info(step_summaries)')}


def test_explicit_same_period_query_clears_graph_before_metadata_finishes(page):
    prepare_all(page)
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    before=page.evaluate('requests.length')
    page.evaluate('''()=>{
      window.previousQueryGraph=document.querySelector('.fa-row[data-sensor=T_950] svg');
      window.releaseQueryRevision=null;var base=window.fetch;
      window.fetch=async function(url,opts){if(url==='/api/full-analysis/revision')return await new Promise(resolve=>releaseQueryRevision=async()=>resolve(await base(url,opts)));return base(url,opts);};
      document.querySelector('.fa-query').click();
    }''')
    page.wait_for_function('releaseQueryRevision!==null')
    assert page.evaluate('!previousQueryGraph.isConnected')
    assert page.locator('.fa-rows svg').count()==0
    page.evaluate('releaseQueryRevision();void 0')
    page.wait_for_function("!FullAnalysis.state.pendingQuery&&!FullAnalysis.state.host.hasAttribute('aria-busy')")
    page.wait_for_selector('.fa-row[data-sensor=T_950] .fa-point')
    assert page.evaluate('requests.length')==before
    assert page.evaluate("document.querySelector('.fa-row[data-sensor=T_950] svg')!==previousQueryGraph")
