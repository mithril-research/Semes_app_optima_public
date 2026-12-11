"""Initial schema display must not need a history query or active model session."""
import ast
from pathlib import Path
from types import SimpleNamespace
import threading
import numpy as np
from src.app.sensor_catalog import artifact_sensor_catalog
from tests.test_all_sensor_disk_cache import page


def load_functions(names, namespace):
    nodes=[node for node in ast.parse(Path('src/app/server.py').read_text()).body if isinstance(node,ast.FunctionDef) and node.name in names]
    for node in nodes:node.decorator_list=[]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<catalog>','exec'),namespace)
    return namespace


def test_metadata_catalog_reads_all_chambers_without_model_activation(tmp_path):
    for i in range(1,7):
        folder=tmp_path/f'DSV{i}';folder.mkdir()
        np.savez(folder/'recon_meta.npz',input_sensor_cols=[f'Input_{i}'],sensor_cols=[f'Output_{i}'],io_cols=['IO_1'])
    result=artifact_sensor_catalog(tmp_path)
    assert result['input_sensors']==[f'Input_{i}' for i in range(1,7)]
    assert result['recon_sensors']==[f'Output_{i}' for i in range(1,7)]
    assert result['io']==['IO_1']
    result['io'].append('must not contaminate cache')
    assert artifact_sensor_catalog(tmp_path)['io']==['IO_1']
    np.savez(tmp_path/'DSV1'/'recon_meta.npz',sensor_cols=['Changed'])
    assert 'Changed' in artifact_sensor_catalog(tmp_path)['recon_sensors']
    assert 'Output_1' not in artifact_sensor_catalog(tmp_path)['recon_sensors']


def test_initial_api_skips_archive_index_and_reads_unloaded_metadata(tmp_path):
    np.savez(tmp_path/'recon_meta.npz',sensor_cols=['Meta_Only'],input_sensor_cols=['Extra_Input'],io_cols=['Command'])
    def forbidden():raise AssertionError('initial controls cannot scan archives')
    root=SimpleNamespace(art=tmp_path,chamber_engines={})
    ns=dict(ENGINE=SimpleNamespace(model=None,root=root,ready=False),EquipmentEngineRouter=type('Unused',(),{}),
            _hist_index_ensure=forbidden,_load_app_config=lambda:{},_model_id=lambda:'fixture',
            _view_model_id=lambda:'fixture',_HIST_LOCK=threading.RLock(),_HIST_IDX={'sensor_catalog':{'fixture':{'Physical_Only'}}},
            _archive_model_matches=lambda a,b:a==b)
    load_functions({'api_sensors','api_full_analysis_sensor_catalog'},ns)
    result=ns['api_full_analysis_sensor_catalog']()
    assert result['model_id']=='fixture'
    assert result['sensors']['recon_sensors']==['Meta_Only']
    assert result['sensors']['input_sensors']==['Extra_Input']
    assert result['sensors']['all_sensors']==['Physical_Only']
    assert result['sensors']['io']==['Command']


def test_entire_installed_schema_visible_while_initial_catalog_is_delayed(page):
    page.evaluate('''()=>{
      const base=window.fetch;window.releaseCatalog=null;
      window.fetch=async(url,opts)=>url==='/api/full-analysis/sensor-catalog'?await new Promise(resolve=>releaseCatalog=async()=>resolve(await base(url,opts))):base(url,opts);
      window.initialEntry=FullAnalysis.init({entry:true});
    }''')
    page.wait_for_function('releaseCatalog!==null')
    assert page.evaluate("TREND_ROUTE_ORDER.every(name=>Array.from(document.querySelectorAll('.fa-sensors input')).some(input=>input.value===name))")
    assert page.locator('.fa-sensor-favorite:enabled').count()==0
    assert page.evaluate('metadataCalls===0&&revisionCalls===0&&requests.length===0')
    page.locator('.fa-sensors input[value=h_010_PV]').check()
    assert page.evaluate('requests.length')==0
    page.evaluate('releaseCatalog();initialEntry')
    assert page.locator('.fa-sensors input[value=h_010_PV]').is_checked()
    assert page.locator('.fa-sensors input[value=S_950]').count()==1
    assert page.locator('.fa-sensors input[value=V_950]').count()==0
    assert page.locator('.fa-sensor-favorite:enabled').count()>0
    assert page.evaluate('metadataCalls===0&&revisionCalls===0&&requests.length===0')


def test_saved_favorites_and_full_schema_survive_empty_model_catalog(page):
    page.evaluate('''async()=>{
      localStorage.setItem('semes-full-analysis-sensor-favorites-v1:'+JSON.stringify('empty'),JSON.stringify({Saved_Custom:true,h_010_PV:true}));
      const base=window.fetch;window.fetch=async(url,opts)=>url==='/api/full-analysis/sensor-catalog'?{ok:true,json:async()=>({model_id:'empty',sensors:{input_sensors:[],recon_sensors:[],io:[]}})}:base(url,opts);
      await FullAnalysis.init({entry:true});
    }''')
    assert page.evaluate("TREND_ROUTE_ORDER.every(name=>FullAnalysis.state.availableSensors.includes(name))")
    assert page.locator('.fa-sensor-favorite[data-sensor=Saved_Custom][aria-pressed=true]').count()==1
    assert page.locator('.fa-sensor-favorite[data-sensor=h_010_PV][aria-pressed=true]').count()==1
    assert page.evaluate('metadataCalls===0&&requests.length===0')


def test_new_catalog_refresh_preserves_previously_discovered_physical_sensors(page):
    page.evaluate('''async()=>{
      const base=window.fetch;window.catalogRequests=0;
      window.fetch=async(url,opts)=>{if(url==='/api/full-analysis/sensor-catalog'){
        catalogRequests++;return {ok:true,json:async()=>({model_id:'fixture',sensors:{input_sensors:['T_950'],recon_sensors:['T_950'],all_sensors:catalogRequests===1?['Previously_Discovered']:[],io:[]}})};
      }return base(url,opts);};
      await FullAnalysis.init({entry:true});await FullAnalysis.init({entry:true});
    }''')
    assert page.evaluate('catalogRequests')==2
    assert page.locator('.fa-sensors input[value=Previously_Discovered]').count()==1
    assert page.evaluate('metadataCalls===0&&requests.length===0')
