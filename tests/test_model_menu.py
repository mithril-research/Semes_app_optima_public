"""Model menu identity is a directory, while equal names still identify distinct folders."""
import json
import ntpath
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

from test_full_analysis_cache import load


def menu_namespace(tmp_path):
    app = tmp_path/'app'
    app.mkdir()
    pkg = tmp_path/'pkg'
    pkg.mkdir()
    custom, roots, subs = [], [], []
    def layout(path):
        return (Path(path)/'DSV1'/'net.onnx').is_file()
    ns = dict(Path=Path, List=list, Dict=dict, os=SimpleNamespace(path=os.path, environ={}), re=re,
              PKG=pkg, _WRITABLE=app, _model_storage_root=lambda: None,
              _model_roots=lambda: roots, _submodel_dirs=lambda: subs,
              _load_custom_dirs=lambda: custom, has_chamber_layout=layout,
              _has_model=lambda p: (Path(p)/'net.onnx').is_file() or layout(p))
    load({'_model_path_key', '_list_models'}, ns)
    return ns, custom, roots, subs


def model(path):
    path.mkdir(parents=True, exist_ok=True)
    (path/'net.onnx').write_bytes(b'fixture')
    return path


def test_same_folder_from_discovery_custom_dot_path_and_link_is_listed_once(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    actual = model(ns['_WRITABLE']/'model')
    alias = tmp_path/'linked'
    alias.symlink_to(actual, target_is_directory=True)
    ns['os'].environ['IO_ARTIFACTS'] = str(actual)
    custom.extend([str(actual), str(actual/'.'), str(actual/'..'/'model'), str(alias)])
    entries = ns['_list_models']()
    assert len(entries) == 1
    assert entries[0]['dir'] == str(actual.resolve())
    assert entries[0]['key'] == ns['_model_path_key'](alias)


def test_parent_and_external_model_folders_are_excluded(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    first = model(ns['_WRITABLE']/'model')
    second = model(tmp_path/'model')
    custom.append(str(second))
    ns['os'].environ['IO_ARTIFACTS']=str(second)
    ns['_model_storage_root']=lambda:second
    roots.append(second);subs.append(second)
    entries = ns['_list_models']()
    assert [entry['dir'] for entry in entries] == [str(first)]


def test_bundle_does_not_repeat_its_chamber_children(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    bundle = ns['_WRITABLE']/'models'/'bundle'
    child = model(bundle/'DSV1')
    roots.append(bundle)
    subs.append(child)
    custom.extend([str(bundle), str(child)])
    entries = ns['_list_models']()
    assert len(entries) == 1 and entries[0]['dir'] == str(bundle)


def test_windows_case_differences_share_the_same_identity(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    ns['os'].path = SimpleNamespace(normcase=ntpath.normcase)
    assert ns['_model_path_key'](tmp_path/'Models') == ns['_model_path_key'](tmp_path/'MODELS')


def test_menu_disambiguates_equal_names_and_matches_default_by_directory_key():
    html = Path('src/app/static/index.html').read_text()
    code = html[html.index('async function loadModels(){'):html.index('async function setDefaultModel(){')]
    payload = dict(models=[
        dict(name='Same', dir='C:/A/model', key='a', bundled=False),
        dict(name='Duplicate alias', dir='C:/A/MODEL', key='a', bundled=False),
        dict(name='📁 Same', dir='C:/B&Other/model', key='b', bundled=False)],
        current_dir='C:/B&Other/MODEL', current_key='b', default_dir='C:/B&Other/MODEL', default_key='b')
    js = "var payload="+json.dumps(payload)+r''';
var sel={innerHTML:''},MODELS_LOADED=false;
function $(id){return sel;}
function esc(value){return String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
async function fetch(){return {json:async function(){return payload;}};}
'''+code+r'''
loadModels().then(function(){
 var value=sel.innerHTML;
 if((value.match(/<option /g)||[]).length!==2)throw Error('duplicate directory');
 if(!value.includes('Same · 외장 · 1')||!value.includes('Same · 외장 · 2'))throw Error('ambiguous labels');
 if((value.match(/ selected/g)||[]).length!==1||!value.includes('★ ')||!value.includes(' (기본)'))throw Error('default/current directory alias');
 if(value.includes('title=')||!MODELS_LOADED)throw Error('path tooltip remains');
}).catch(function(error){printerr(String(error));imports.system.exit(1);});
'''
    result = subprocess.run(['gjs', '-c', js], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_models_api_exposes_matching_keys_for_current_and_default_aliases(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    actual = model(ns['_WRITABLE']/'model')
    alias = tmp_path/'alias'
    alias.symlink_to(actual, target_is_directory=True)
    ns.update(_load_app_config=lambda: {'default_model': 'saved-model'}, _path_load=lambda p: alias,
              ENGINE=SimpleNamespace(art=alias, root=SimpleNamespace(info=lambda: {'chamber_models': {}})))
    load({'api_models'}, ns)
    result = ns['api_models']()
    assert len(result['models']) == 1
    assert result['models'][0]['key'] == result['current_key'] == result['default_key']


def test_local_saved_model_and_local_discovery_still_work(tmp_path):
    ns, custom, roots, subs = menu_namespace(tmp_path)
    first=model(ns['_WRITABLE']/'models'/'version1')
    second=model(ns['_WRITABLE']/'extra'/'version2')
    external=model(tmp_path/'external')
    custom.extend([str(first),str(second),str(external)])
    (ns['_WRITABLE']/'models'/'external-link').symlink_to(external,target_is_directory=True)
    entries=ns['_list_models']()
    assert {e['dir'] for e in entries}=={str(first),str(second)}
    assert all(not e['name'].startswith('📁') for e in entries)
