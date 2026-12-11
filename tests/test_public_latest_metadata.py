import json,hashlib,sqlite3
from copy import deepcopy
import numpy as np
from test_sensor_anonymization import private_names
from src import sensor_names as sn
from src.score_sensor_weights import profile_from_contract,KIND


def test_current_weight_contract_keeps_order_values_and_original_digest(private_names):
    doc=dict(version=1,kind=KIND,sensors=['VendorChannelAlpha','VendorChannelBeta'],default_weight=1.,weights={'VendorChannelBeta':.8},resolved_sensor_weights={'VendorChannelAlpha':1.,'VendorChannelBeta':.8})
    before=deepcopy(doc)
    profile=profile_from_contract(doc,['p_008_PV','h_0053_PV'])
    original=dict(version=1,kind=KIND,sensors=doc['sensors'],weights=[1.,.8])
    digest=hashlib.sha256(json.dumps(original,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    assert profile['sensors']==['p_008_PV','h_0053_PV'] and profile['weights']==[1.,.8]
    assert profile['digest']==digest and doc==before
    assert 'VendorChannel' not in json.dumps(profile)


def test_unloaded_model_catalog_uses_private_aliases(private_names,tmp_path,monkeypatch):
    from src.app.sensor_catalog import artifact_sensor_catalog
    np.savez(tmp_path/'recon_meta.npz',sensor_cols=['VendorChannelAlpha','VendorChannelBeta'],input_sensor_cols=['VendorChannelAlpha'],io_cols=['9000001'])
    catalog=artifact_sensor_catalog(tmp_path)
    assert catalog['recon_sensors']==['h_0053_PV','p_008_PV'] and catalog['input_sensors']==['p_008_PV']
    assert 'VendorChannel' not in json.dumps(catalog)
    monkeypatch.delenv('IO_SENSOR_NAME_MAP')
    assert artifact_sensor_catalog(tmp_path)['input_sensors']==[sn.name('VendorChannelAlpha')]


def test_saved_sensor_block_selects_alias_without_full_payload(private_names,tmp_path,monkeypatch):
    from src.app import summary_projection as blocks
    path=tmp_path/'blocks.sqlite3'
    snapshot={'meta':{},'sensor_keys':['vendorchannelalpha','vendorchannelbeta'],'summary':{'sensor_series':[{'sensor':'VendorChannelAlpha','step_stats':{'1':{'mean':2}}},{'sensor':'VendorChannelBeta','step_stats':{'1':{'mean':5}}}],'series':[]}}
    with sqlite3.connect(path) as db:
        blocks.publish(db,'wafer','token',blocks.blocks(snapshot))
        result=blocks.read(db,'wafer','token',['p_008_PV'],lambda x:str(x).lower().replace('_',''))
    assert result['summary']['sensor_series']==[{'sensor':'p_008_PV','step_stats':{'1':{'mean':2}}}]
    assert 'VendorChannel' not in json.dumps(result)


def test_cached_metric_maps_and_html_fields_are_anonymous(private_names):
    source={'sensor_metrics':{'mean':{'VendorChannelAlpha':{'1':2}}},'peaks':{'VendorChannelBeta':{'1':5}},'summary_sensors':['VendorChannelAlpha']}
    result=sn.normalize(source)
    assert result['sensor_metrics']['mean']=={'p_008_PV':{'1':2}}
    assert result['peaks']=={'h_0053_PV':{'1':5}} and result['summary_sensors']==['p_008_PV']
    assert source['summary_sensors']==['VendorChannelAlpha']
