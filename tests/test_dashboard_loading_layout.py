"""Measure actual loading text lines, including a cached pre-fix stylesheet."""
import json,re,hashlib
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright
from src.app.ui_document import app_document

STATIC=Path(__file__).resolve().parents[1]/'src/app/static'


@pytest.mark.parametrize('stale_css',[False,True])
def test_loading_message_one_line_then_six_chambers(stale_css,tmp_path):
    css=(STATIC/'equipment_dashboard.css').read_text()
    if stale_css:
        css=re.sub(r'\.ed-chambers>\.muted(?:,\.ed-chamber-status)?\{[^}]*\}','',css)
    registry={'slots':[{'id':'EXAMPLE_A','name':'설비 A','chamber_paths':{}}]+[None]*8,'default_equipment':'EXAMPLE_A'}
    stub=dict(slots=registry['slots'],default_equipment='EXAMPLE_A',models=[],equipments=[],recipes=[],active=False,bg={},physical=1,threads=1,paths={},dates=[],model_ready=False,equipment_choices=[])
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page(viewport={'width':1280,'height':1000});pending=[];errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            def route(request):
                url=request.request.url;path=url.split('optima.test',1)[1].split('?',1)[0]
                if path=='/api/equipment-dashboard':request.fulfill(json=registry)
                elif path=='/api/overview':pending.append(request)
                elif path=='/static/equipment_dashboard.css':request.fulfill(content_type='text/css',body=css)
                elif path.startswith('/static/'):
                    file=STATIC/path[len('/static/'):]
                    if file.is_file():request.fulfill(body=file.read_bytes(),content_type='application/javascript' if file.suffix=='.js' else 'text/css' if file.suffix=='.css' else 'application/octet-stream')
                    else:request.fulfill(status=404)
                elif path.startswith('/api/'):request.fulfill(json=stub)
                else:request.fulfill(content_type='text/html',body=app_document(str(STATIC)))
            page.route('http://optima.test/**',route)
            page.goto('http://optima.test/',wait_until='domcontentloaded')
            page.locator('.ed-chamber-status').wait_for()
            for width in [390,1024,1440]:
                page.set_viewport_size({'width':width,'height':1000})
                for theme in ['light','dark']:
                    page.evaluate('(theme)=>document.documentElement.dataset.theme=theme',theme)
                    metrics=page.locator('.ed-chamber-status').evaluate('''node=>{
                      var range=document.createRange();range.selectNodeContents(node);
                      var r=node.getBoundingClientRect(),p=node.parentElement.getBoundingClientRect();
                      return {lines:range.getClientRects().length,whiteSpace:getComputedStyle(node).whiteSpace,parentDisplay:getComputedStyle(node.parentElement).display,width:r.width,parentWidth:p.width,overflow:node.scrollWidth-node.clientWidth};
                    }''')
                    assert metrics['lines']==1,metrics
                    assert metrics['whiteSpace']=='nowrap' and metrics['parentDisplay']=='block'
                    assert abs(metrics['width']-metrics['parentWidth'])<1 and metrics['overflow']<=1
            assert page.locator('.ed-chamber-status').inner_text()=='챔버 상태 조회 중…'
            # The complete response restores the six-column layout and removes loading text.
            assert pending
            for request in pending:
                request.fulfill(json={'hour':{'total':6,'bad':1},'hour_chambers':[dict(chamber='dsv'+str(i),total=1,ng=int(i==1),level='normal') for i in range(1,7)]})
            page.wait_for_function("document.querySelectorAll('.ed-chamber').length===6")
            assert page.locator('.ed-chamber-status').count()==0
            assert page.locator('.ed-chambers').evaluate('el=>getComputedStyle(el).display')=='grid'
            assert not errors,errors
        finally:browser.close()


def test_dashboard_asset_urls_follow_content_hash(tmp_path):
    (tmp_path/'index.html').write_text('<link href="/static/equipment_dashboard.css"><script src="/static/equipment_dashboard.js"></script>')
    for name in ['equipment_dashboard.css','equipment_dashboard.js']:(tmp_path/name).write_text('first')
    first=app_document(str(tmp_path))
    assert first.count('?v='+hashlib.sha256(b'first').hexdigest()[:16])==2
    (tmp_path/'equipment_dashboard.css').write_text('second')
    app_document.cache_clear()
    second=app_document(str(tmp_path))
    assert '/static/equipment_dashboard.css?v='+hashlib.sha256(b'second').hexdigest()[:16] in second
    assert '/static/equipment_dashboard.js?v='+hashlib.sha256(b'first').hexdigest()[:16] in second
