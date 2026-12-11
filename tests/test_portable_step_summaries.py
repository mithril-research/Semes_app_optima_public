"""Copied summaries must reuse measurements only after content identity checks."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
from unittest.mock import patch
import zlib

from src.app import persisted_trends as store
from tests.test_persisted_trends import fixture_archive, close_summary_handles, summary_reader


def copy_archives(tmp_path, source):
    store.close_stores()
    target=tmp_path/'copied';shutil.copytree(source.parent,target)
    return target/source.name


def no_recalculation():
    def forbidden(*args,**kwargs):raise AssertionError('copied statistics must not be recalculated')
    return forbidden


def legacy_database(path,snapshot,source=''):
    with sqlite3.connect(str(store.database_path(path))) as connection:
        connection.execute('CREATE TABLE step_summaries(archive TEXT PRIMARY KEY,signature TEXT,policy TEXT,source TEXT,source_signature TEXT,payload BLOB)')
        connection.execute('INSERT INTO step_summaries VALUES(?,?,?,?,?,?)',(path.name,store.signature(path),store.policy_key(),str(source),store.signature(source) if source else '',zlib.compress(json.dumps(snapshot).encode())))


def test_copy_reuses_without_npz_decode_or_statistics_and_rebinds_once(tmp_path,monkeypatch):
    path,archive,arrays=fixture_archive(tmp_path/'origin');snapshot=store.make_snapshot(archive)
    assert store.save(path,snapshot)
    target=copy_archives(tmp_path,path)
    expected=store.project(snapshot)
    monkeypatch.setattr('numpy.load',no_recalculation());monkeypatch.setattr(store.stats,'difference_series',no_recalculation())
    with patch.object(store,'content_digest',wraps=store.content_digest) as digest:
        assert summary_reader(target)['_trend_summary']('2026-11-30','w')==expected
        assert digest.call_count==1
        digest.reset_mock()
        assert store.load(target)==expected
        assert digest.call_count==0
    with sqlite3.connect(store.database_path(target)) as connection:
        assert connection.execute('SELECT signature FROM step_summaries').fetchone()[0]==store.signature(target)


def test_copied_legacy_row_is_not_trusted_by_name_size_or_timestamp(tmp_path):
    path,archive,_=fixture_archive(tmp_path/'origin');legacy_database(path,store.make_snapshot(archive))
    target=copy_archives(tmp_path,path)
    assert path.stat().st_size==target.stat().st_size and path.stat().st_mtime_ns==target.stat().st_mtime_ns
    assert store.load(target) is None


def test_valid_legacy_row_is_enriched_without_recomputing_and_then_portable(tmp_path,monkeypatch):
    path,archive,_=fixture_archive(tmp_path/'origin');snapshot=store.make_snapshot(archive);legacy_database(path,snapshot)
    monkeypatch.setattr('numpy.load',no_recalculation());monkeypatch.setattr(store.stats,'difference_series',no_recalculation())
    assert store.load(path)==store.project(snapshot)
    with sqlite3.connect(store.database_path(path)) as connection:
        assert json.loads(connection.execute('SELECT identity FROM step_summaries').fetchone()[0])['archive_sha256']
    target=copy_archives(tmp_path,path)
    assert store.load(target)==store.project(snapshot)


def test_same_size_changed_file_with_original_mtime_cannot_reuse(tmp_path):
    path,archive,_=fixture_archive(tmp_path/'origin');assert store.save(path,store.make_snapshot(archive))
    target=copy_archives(tmp_path,path);before=target.stat();data=bytearray(target.read_bytes());data[-5]^=1;target.write_bytes(data);os.utime(target,ns=(before.st_atime_ns,before.st_mtime_ns))
    assert target.stat().st_size==path.stat().st_size and target.stat().st_mtime_ns==path.stat().st_mtime_ns
    assert store.load(target) is None


def test_relocated_csv_dependency_uses_new_configured_source_and_preserves_invalidation(tmp_path,monkeypatch):
    source=tmp_path/'source';path,archive,_=fixture_archive(source/'archives');raw=source/'raw'/'w.csv';raw.parent.mkdir();raw.write_text('measured raw fixture\n')
    snapshot=store.make_snapshot(archive);snapshot['meta']['source_path']=str(raw)
    assert store.save(path,snapshot,source=raw)
    store.close_stores();targetroot=tmp_path/'target';shutil.copytree(source,targetroot);target=targetroot/'archives'/path.name;targetraw=targetroot/'raw'/'w.csv'
    resolved=[]
    def resolver(old):resolved.append(old);return targetraw
    monkeypatch.setattr('numpy.load',no_recalculation());monkeypatch.setattr(store.stats,'difference_series',no_recalculation())
    result=store.load(target,source_resolver=resolver)
    assert result['summary']==store.project(snapshot)['summary']
    assert result['meta']['source_path']==str(targetraw)
    assert resolved==['']
    # Rebinding updates both dependency signatures; no repeat file hashes.
    with patch.object(store,'content_digest',side_effect=AssertionError('unchanged rebound summary must use stat signatures')):
        assert store.load(target,source_resolver=resolver)==result
    targetraw.write_text('changed measurements\n')
    assert store.load(target,source_resolver=resolver) is None
    # Original matching copy still exists; it must not mask changed configured data.
    assert raw.read_text()=='measured raw fixture\n'


def test_relative_source_dependency_moves_with_tree_without_resolver(tmp_path):
    source=tmp_path/'origin';path,archive,_=fixture_archive(source/'archives');raw=source/'raw.csv';raw.write_text('raw');archive['meta']['source_path']=str(raw)
    assert store.save(path,store.make_snapshot(archive),source=raw)
    store.close_stores();shutil.copytree(source,tmp_path/'target');target=tmp_path/'target'/'archives'/path.name
    raw.unlink()
    assert store.load(target)['meta']['source_path']==str(tmp_path/'target'/'raw.csv')


def test_changed_policy_missing_source_and_copy_race_fall_back(tmp_path,monkeypatch):
    path,archive,_=fixture_archive(tmp_path/'origin');raw=path.parent/'raw.csv';raw.write_text('raw')
    assert store.save(path,store.make_snapshot(archive),source=raw)
    target=copy_archives(tmp_path,path);(target.parent/'raw.csv').unlink();raw.unlink()
    assert store.load(target) is None
    # A policy change never accepts old statistics even with identical bytes.
    monkeypatch.setattr(store,'policy_key',lambda:'new-policy');assert store.load(path) is None


def test_readonly_rebind_failure_still_returns_verified_summary(tmp_path,monkeypatch):
    path,archive,_=fixture_archive(tmp_path/'origin');snapshot=store.make_snapshot(archive);assert store.save(path,snapshot)
    target=copy_archives(tmp_path,path)
    monkeypatch.setattr(store,'_write_store',lambda *args:(_ for _ in ()).throw(sqlite3.OperationalError('readonly')))
    assert store.load(target)==store.project(snapshot)


def test_file_changing_during_copy_verification_is_rejected(tmp_path,monkeypatch):
    path,archive,_=fixture_archive(tmp_path/'origin');assert store.save(path,store.make_snapshot(archive));target=copy_archives(tmp_path,path)
    digest=store.content_digest
    def changing(file,before):
        result=digest(file,before)
        Path(file).write_bytes(Path(file).read_bytes()+b'changed')
        return result
    monkeypatch.setattr(store,'content_digest',changing)
    assert store.load(target) is None
