"""Tab exports retain legacy options and omit unselected tabs' expensive payloads."""
import ast
import datetime as dt
import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch
import pytest
from fastapi import HTTPException
from src.app.export_html import normalize_export_tabs, export_tab_features, build_export_html, EXPORT_TABS


@pytest.mark.parametrize('bits',list(itertools.product((False,True),repeat=5))[1:])
def test_each_nonempty_tab_combination_resolves_its_data_dependencies(bits):
    tabs=[name for name,included in zip(EXPORT_TABS,bits) if included]
    assert normalize_export_tabs(','.join(reversed(tabs)))==tabs
    features=export_tab_features(tabs)
    assert features['detail']==('detail' in tabs)
    assert features['scores']==bool('overview' in tabs or 'detail' in tabs)
    assert features['trends']==('full-analysis' in tabs)
    assert features['equipment']==features['recipe']==features['differences']==('full-analysis' in tabs)


@pytest.mark.parametrize('value',['','overview,','settings','train','overview,nope',[],{},[1]])
def test_invalid_or_empty_selection_is_rejected(value):
    with pytest.raises(ValueError):normalize_export_tabs(value)


def test_legacy_export_has_no_tab_restriction():
    assert normalize_export_tabs(None) is None


def endpoint_namespace():
    tree=ast.parse(Path('src/app/server.py').read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='api_export_html');fn.decorator_list=[]
    namespace=dict(Optional=Optional,Dict=dict,dt=dt,json=json,re=re,HTTPException=HTTPException,STATIC=Path('src/app/static'),ENGINE=SimpleNamespace(),_require_applied_model=lambda:None,
        api_scatter=Mock(return_value={'points':[{'wafer_id':'w','ts':'2026-11-26T12:00:00'}]}),
        _lot_of=lambda wid:'lot',_model_id=lambda:'m',_view_model_id=lambda:'m',_today=lambda:'2026-11-26',_history_for_current_model=lambda:[],_display_rule=lambda:{},
        _load_archive=Mock(side_effect=AssertionError('must not load raw archives')),
        api_scatter_sensors=Mock(side_effect=AssertionError('must not compute score matrices')))
    for name in ['api_ui_config','api_sensors','api_status','api_get_retention','api_chamber_paths','api_models']:namespace[name]=lambda:{}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<tab-export-endpoint>','exec'),namespace)
    return namespace


@pytest.mark.parametrize('tabs',['search','manual','manual,search'])
def test_metadata_tabs_do_not_compute_unselected_scores_or_waveforms(tabs):
    ns=endpoint_namespace()
    with patch('src.app.export_html.build_export_html',return_value='snapshot') as build:
        result=ns['api_export_html'](export_tabs=tabs)
        cfg=build.call_args.args[3]
    assert result.status_code==200
    assert not cfg['export_features']['scores'] and not cfg['export_features']['detail'] and not cfg['export_features']['trends']
    assert cfg['export_tabs']==normalize_export_tabs(tabs)
    ns['_load_archive'].assert_not_called();ns['api_scatter_sensors'].assert_not_called()


def test_bad_tabs_fail_before_inspection_data_is_read():
    ns=endpoint_namespace()
    with pytest.raises(HTTPException) as error:ns['api_export_html'](export_tabs='')
    assert error.value.status_code==400;ns['api_scatter'].assert_not_called()


def test_build_strips_expensive_payloads_and_does_not_mutate_input():
    cfg=dict(export_tabs=['search'],export_features=dict(scores=True,trends=True,detail=True),scatter_scores={'marker':'UNUSED_MATRIX'},offline_scores={'marker':'UNUSED_TRAIN'},step_times={'marker':'UNUSED_TIMING'},sensor_differences={'marker':'UNUSED_DIFFERENCE'})
    html=build_export_html('<html><head></head><body><div class="view active" id="view-overview"></div><div class="view" id="view-search"></div><script></script></body></html>',[],{'marker':'UNUSED_DETAIL'},cfg)
    for marker in ['UNUSED_MATRIX','UNUSED_TRAIN','UNUSED_TIMING','UNUSED_DIFFERENCE','UNUSED_DETAIL']:assert marker not in html
    assert '<div class="view active" id="view-search">' in html
    assert 'data-export-excluded="true"' in html
    assert cfg['export_features']['scores'] and 'offline_scores' in cfg
