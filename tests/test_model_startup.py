"""UI and status stay available while initial model/history loading is blocked."""
import gc
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

from src.app.model_startup import ModelStartup


def wait_until(check):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        if check():return
        time.sleep(.01)
    raise AssertionError('background startup did not finish')


class Model:
    pass


def test_repeated_polling_starts_only_one_background_load():
    startup=ModelStartup();engine=Model();entered=threading.Event();release=threading.Event();calls=[]
    def load(root,phase):
        calls.append(root);entered.set();assert release.wait(3)
    try:
        assert not startup.requested.is_set()
        assert startup.request(engine,load)['loading']
        assert entered.wait(1)
        for _ in range(10):assert startup.request(engine,load)['loading']
        assert len(calls)==1
        release.set();wait_until(lambda:startup.status(engine)['phase']=='ready')
        assert not startup.request(engine,load)['loading'] and len(calls)==1
    finally:release.set()


def test_failure_is_reported_without_retrying_on_every_status_poll():
    startup=ModelStartup();engine=Model();calls=[]
    def fail(root,phase):
        calls.append(1);raise RuntimeError('모델 파일 없음')
    startup.request(engine,fail);wait_until(lambda:startup.status(engine)['phase']=='error')
    assert startup.status(engine)['error']=='모델 파일 없음'
    for _ in range(5):assert not startup.request(engine,fail)['loading']
    assert len(calls)==1


def test_completed_job_does_not_keep_a_replaced_model_in_memory():
    startup=ModelStartup();engine=Model();reference=weakref.ref(engine)
    startup.request(engine,lambda root,phase:None)
    wait_until(lambda:startup.status(engine)['phase']=='ready')
    startup._thread.join(1)
    del engine;gc.collect()
    assert reference() is None


def test_status_history_and_inspection_require_manual_application(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import server
    from src.app.chamber_models import EngineRouter
    root=server.Engine();root.art=tmp_path
    router=EngineRouter(root);calls=[]
    def unexpected_load():
        calls.append('automatic');raise AssertionError('implicit model load')
    def select(path):
        calls.append('apply');root.model=SimpleNamespace(active_provider='CPUExecutionProvider')
        return root.info()
    def restore(*args,**kwargs):calls.append('restore');return 0
    monkeypatch.setattr(root,'load',unexpected_load)
    monkeypatch.setattr(EngineRouter,'select',lambda self,path:select(path))
    monkeypatch.setattr(server,'ENGINE',router)
    monkeypatch.setattr(server,'STATE',{'folder':str(tmp_path),'results':[],'recs':{},'progress':{},'progress_bg':{}})
    monkeypatch.setattr(server,'AUTOPILOT',None)
    monkeypatch.setattr(server,'_restore_model_results',restore)
    monkeypatch.setattr(server,'_has_model',lambda path:True)
    monkeypatch.setattr(server,'_probe_model_dir',lambda path:(True,''))
    monkeypatch.setattr(server,'_add_custom_dir',lambda path:None)
    monkeypatch.setattr(server,'_model_sig',lambda *args:'fixture')
    monkeypatch.setattr(server,'_invalidate_ok_bands',lambda:None)
    client=TestClient(server.app)
    assert client.get('/').status_code==200
    for _ in range(3):
        status=client.get('/api/status').json()
        assert not status['model_ready'] and not status['model_loading']
        assert status['model_load_phase']=='idle'
        assert client.get('/api/results').status_code==200
        assert server._relive_rows([])==[]
    result=client.post('/api/inspect',json={'folder':str(tmp_path)})
    assert result.status_code==400 and '적용하기' in result.json()['detail']
    assert calls==[]
    result=client.post('/api/model/select',json={'dir':str(tmp_path)})
    assert result.status_code==200 and result.json()['ready']
    assert calls==['apply','restore']
    assert client.get('/api/status').json()['model_ready']


def test_model_discovery_is_not_performed_during_server_import():
    import ast
    tree=ast.parse(Path('src/app/server.py').read_text())
    value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ART' for t in n.targets))
    assert not isinstance(value,ast.Call)


def test_loading_banner_and_options_refresh_in_browser():
    from playwright.sync_api import sync_playwright
    html=Path('src/app/static/index.html').read_text()
    script=html.split('async function checkModel(){',1)[1].split('// LOT 칸 위치 저장',1)[0]
    script='var MODEL_READY_OBSERVED=false;async function checkModel(){'+script
    with sync_playwright() as playwright:
        browser=playwright.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page()
            page.set_content(''.join('<div id="'+name+'"></div>' for name in
                ('noModelBanner','noModelErr','modelLoadTitle','modelLoadHelp','thrModeInfo','thrWarnBanner','inspectDiagBanner')))
            page.add_script_tag(content='''
                var response={},refreshes=0,OVERVIEW_QUERY_READY=false;
                function overviewEquipment(){return '';}
                function mtEquipment(){return '';}
                function overviewIsActive(){return true;}
                async function prepareOverviewOptions(){refreshes++;}
                function esc(value){return String(value);}
                window.fetch=async function(){return {json:async function(){return response;}};};
            '''+script)
            def status(payload):
                page.evaluate('async payload=>{response=payload;await checkModel();}',payload)
            status({'model_loading':True,'model_load_phase':'loading','model_ready':False})
            assert page.locator('#modelLoadTitle').inner_text()=='모델을 불러오는 중입니다…'
            assert page.evaluate('refreshes')==0
            status({'model_loading':True,'model_load_phase':'restoring','model_ready':False})
            assert '복원' in page.locator('#modelLoadTitle').inner_text()
            status({'model_ready':True})
            assert page.locator('#noModelBanner').get_attribute('class')=='hide'
            status({'model_ready':True})
            assert page.evaluate('refreshes')==1
            status({'model_ready':False,'error':'모델 파일 없음'})
            assert page.locator('#noModelErr').inner_text()=='사유: 모델 파일 없음'
        finally:
            browser.close()
