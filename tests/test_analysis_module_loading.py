"""Production UI must retain stage/interval tools when an external script fails."""
from pathlib import Path
from fastapi.testclient import TestClient
from src.app import server
from src.app.ui_document import app_document


def test_home_contains_actual_analysis_module_without_external_dependency():
    client=TestClient(server.app)
    response=client.get('/')
    assert response.status_code==200
    assert response.headers['cache-control']=='no-store'
    assert '<script id="full-analysis-bundle">' in response.text
    assert '<script src="/static/full_analysis.js"></script>' not in response.text
    assert 'w.FullAnalysis={invalidateModel:' in response.text
    retry=client.get('/api/ui/full-analysis.js')
    assert retry.status_code==200
    assert retry.headers['cache-control']=='no-store'
    assert retry.headers['content-type'].startswith('application/javascript')
    assert retry.text==(server.STATIC/'full_analysis.js').read_text()


def test_script_tag_text_is_safe_and_missing_file_has_clear_error(tmp_path,monkeypatch):
    (tmp_path/'index.html').write_text('<script src="/static/full_analysis.js"></script>')
    (tmp_path/'full_analysis.js').write_text('window.example="</SCRIPT>";')
    assert '<\\/script>' in app_document(str(tmp_path))
    assert '</SCRIPT>' not in app_document(str(tmp_path))
    (tmp_path/'full_analysis.js').unlink()
    monkeypatch.setattr(server,'STATIC',tmp_path)
    response=TestClient(server.app).get('/api/ui/full-analysis.js')
    assert response.status_code==503
    assert '누락' in response.json()['detail']


def test_browser_inline_and_retry_loader_when_external_assets_are_blocked():
    import json
    from playwright.sync_api import sync_playwright
    static=Path(__file__).resolve().parents[1]/'src/app/static'
    module=(static/'full_analysis.js').read_text()
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page();errors=[];requests=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            def route(request):
                url=request.request.url;requests.append(url)
                if '/static/full_analysis.js' in url:request.abort()
                elif '/api/ui/full-analysis.js' in url:request.fulfill(content_type='application/javascript',body=module)
                elif '/api/' in url:request.fulfill(content_type='application/json',body=json.dumps({'slots':[None]*9,'default_equipment':'','recipes':[],'model_ready':False,'active':False,'bg':{},'physical':1,'threads':1,'paths':{},'models':[],'dates':[],'equipment_choices':[]}))
                elif '/static/' in url:
                    path=static/url.split('/static/',1)[1].split('?',1)[0]
                    if path.is_file():request.fulfill(content_type='application/javascript' if path.suffix=='.js' else 'text/css' if path.suffix=='.css' else 'application/octet-stream',body=path.read_bytes())
                    else:request.fulfill(status=404)
                else:request.fulfill(content_type='text/html',body=app_document(str(static)))
            page.route('http://optima.test/**',route)
            page.goto('http://optima.test/')
            # The live response includes this actual script inline, bypassing blocked static requests.
            assert page.evaluate('typeof FullAnalysis.renderOverviewPreview')=='function'
            assert not any('/static/full_analysis.js' in url for url in requests)
            page.evaluate('window.FullAnalysis=undefined')
            assert page.evaluate('async()=>{var results=await Promise.all([ensureFullAnalysis(),ensureFullAnalysis()]);return results[0]===results[1]&&typeof results[0].renderOverviewPreview==="function";}')
            assert sum('/api/ui/full-analysis.js' in u for u in requests)==1
            # A failed retry is recoverable on the next button press, without reopening the app.
            page.evaluate('window.FullAnalysis=undefined')
            page.route('http://optima.test/api/ui/full-analysis.js*',lambda request:request.abort())
            assert page.evaluate('async()=>{try{await ensureFullAnalysis();return false;}catch(error){return error.message.includes("분석 파일 요청 실패");}}')
            page.unroute('http://optima.test/api/ui/full-analysis.js*')
            assert page.evaluate('async()=>{return typeof (await ensureFullAnalysis()).renderOverviewPreview==="function";}')
            assert errors==[]
        finally:browser.close()
