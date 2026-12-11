"""Startup HTTP remains responsive before the backend import and model are available."""
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.app.startup_host import StartupHost
from src.app.ui_runtime import IDENTITY


def wait_ready(client):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        state=client.get('/api/startup').json()
        if state['ready'] or state['error']:return state
        time.sleep(.01)
    raise AssertionError('startup did not complete')


def test_window_and_identity_are_available_during_slow_import():
    entered=threading.Event();release=threading.Event();calls=[];life=[];watch=[]
    @asynccontextmanager
    async def lifespan(app):
        life.append('start')
        yield
        life.append('stop')
    backend=FastAPI(lifespan=lifespan)
    @backend.get('/')
    def home():return {'dashboard':True}
    def load():
        calls.append(1);entered.set();assert release.wait(4)
        return SimpleNamespace(app=backend,start_exit_watch=lambda:watch.append(1))
    host=StartupHost(load,watch_exit=True)
    try:
        with TestClient(host) as client:
            assert entered.wait(1)
            started=time.monotonic()
            for _ in range(3):
                response=client.get('/')
                assert response.status_code==200 and 'OPTIMA 앱을 준비' in response.text
                assert response.headers['cache-control']=='no-store'
                ping=client.get('/api/ping-app').json()
                assert ping['app']=='chamber-inspect'
                assert all(ping[k]==v for k,v in IDENTITY.items())
                assert not client.get('/api/startup').json()['ready']
            assert time.monotonic()-started<1 and calls==[1] and not life
            assert client.post('/api/inspect').status_code==503
            release.set();assert wait_ready(client)['ready']
            assert client.get('/').json()=={'dashboard':True}
            assert watch==[1] and life==['start']
        assert life==['start','stop']
    finally:release.set()


def test_backend_failure_is_reported_without_redirecting_to_broken_dashboard():
    def load():raise RuntimeError('backend failed')
    with TestClient(StartupHost(load)) as client:
        state=wait_ready(client)
        assert not state['ready'] and state['phase']=='error'
        assert state['error']=='RuntimeError: backend failed'
        assert client.get('/').status_code==200
        assert client.get('/api/status').status_code==503


def test_lifespan_failure_is_not_published_as_ready():
    @asynccontextmanager
    async def lifespan(app):
        raise RuntimeError('setup failed')
        yield
    backend=FastAPI(lifespan=lifespan)
    with TestClient(StartupHost(lambda:SimpleNamespace(app=backend))) as client:
        state=wait_ready(client)
        assert not state['ready'] and state['error']=='RuntimeError: setup failed'


def test_launchers_do_not_import_heavy_backend_before_window():
    # Running the launcher in another interpreter must remain usable without numerical libraries.
    import subprocess,sys
    code='''
import sys
class BlockBackend:
 def find_spec(self, fullname, path=None, target=None):
  if fullname in ('src.app.server','numpy','pandas','torch'):
   raise RuntimeError('heavy import before UI: '+fullname)
sys.meta_path.insert(0,BlockBackend())
from src.app import launcher,desktop,startup_host
assert 'src.app.server' not in sys.modules
'''
    subprocess.run([sys.executable,'-c',code],check=True,timeout=10)


def test_loading_screen_automatically_opens_dashboard_in_browser():
    import socket
    import uvicorn
    from fastapi.responses import HTMLResponse
    from playwright.sync_api import sync_playwright
    release=threading.Event();entered=threading.Event()
    backend=FastAPI()
    @backend.get('/')
    def home():return HTMLResponse('<title>Dashboard ready</title><h1>Ready</h1>')
    def load():
        entered.set();assert release.wait(10)
        return SimpleNamespace(app=backend)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(StartupHost(load),host='127.0.0.1',port=port,log_level='error'))
    worker=threading.Thread(target=server.run,daemon=True);worker.start()
    try:
        assert entered.wait(3)
        with sync_playwright() as p:
            browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
            try:
                page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(f'http://127.0.0.1:{port}/?build=test&open=test')
                assert page.title()=='OPTIMA 앱 준비'
                assert page.locator('progress').is_visible()
                release.set()
                page.wait_for_function('document.title==="Dashboard ready"')
                assert page.locator('h1').inner_text()=='Ready' and not errors
                assert '?build=test&open=test' in page.url
            finally:browser.close()
    finally:
        release.set();server.should_exit=True;worker.join(5)
    assert not worker.is_alive()
