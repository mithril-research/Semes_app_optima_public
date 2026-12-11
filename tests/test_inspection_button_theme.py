"""The real progress poll must keep pause/resume text readable in both themes."""
import re
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright
SOURCE=(Path(__file__).resolve().parents[1]/'src/app/static/index.html').read_text()
CSS=re.search(r'<style>([\s\S]*?)</style>',SOURCE).group(1)
MARKUP=SOURCE[SOURCE.index('<div id="progWrap"'):SOURCE.index('<div class="controls">',SOURCE.index('<div id="progWrap"'))]
POLL=SOURCE[SOURCE.index('async function pollProgress()'):SOURCE.index('var OVPROG=null')]
TOGGLE=SOURCE[SOURCE.index('async function togglePause()'):SOURCE.index('function syncSelectOptions(')]


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        yield browser
        browser.close()


@pytest.mark.parametrize('theme',['dark','light'])
@pytest.mark.parametrize('background',[False,True])
def test_pause_resume_label_contrast_after_poll_and_theme_switch(browser,theme,background):
    page=browser.new_page();errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    try:
        page.set_content('<html data-theme="'+theme+'"><head><style>'+CSS+'</style></head><body>'+MARKUP+'</body></html>')
        page.add_script_tag(content='''
var OVPROG=null,PROGRESS_REQUEST_SEQ=0,LIVE_UPDATE=false,_lastStreamRender=0,calls=[];
var progress={active:true,paused:false,total:10,done:2,phase:'검사',folder:'fixture',bg:{active:false,total:10,done:2,phase:'검사'}};
function overviewEquipment(){return 'EQUIPMENT_A';}function syncManualInspectButton(){}function progETA(){return '';}function render(){}
async function statusJSON(){return JSON.parse(JSON.stringify(progress));}
window.fetch=async function(url,opts){var body=JSON.parse(opts.body);calls.push({url:url,body:body});progress.paused=body.paused;return {ok:true};};
function contrast(){function l(color){return color.match(/[\\d.]+/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:Math.pow((v+.055)/1.055,2.4);}).reduce((sum,v,i)=>sum+v*[.2126,.7152,.0722][i],0);}var css=getComputedStyle(document.getElementById('pauseBtn')),a=l(css.color),b=l(css.backgroundColor);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);}
'''+POLL+TOGGLE)
        page.evaluate('(background)=>{progress.active=!background;progress.bg.active=background;return pollProgress();}',background)
        pause=page.locator('#pauseBtn')
        assert pause.is_visible() and '일시중단' in pause.inner_text()
        assert page.evaluate('contrast()')>=4.5
        pause.click();page.wait_for_function("document.getElementById('pauseBtn').textContent.includes('재개')")
        assert page.evaluate('contrast()')>=4.5
        page.evaluate("document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'")
        assert page.evaluate('contrast()')>=4.5
        pause.press('Enter');page.wait_for_function("document.getElementById('pauseBtn').textContent.includes('일시중단')")
        assert page.evaluate('contrast()')>=4.5
        assert page.evaluate('calls.map(c=>c.body)')==[{'paused':True,'equipment':'EQUIPMENT_A'},{'paused':False,'equipment':'EQUIPMENT_A'}]
        page.evaluate('progress.active=false;progress.bg.active=false;pollProgress()')
        assert pause.is_hidden() and page.locator('#abortBtn').is_hidden()
        assert not errors
    finally:page.close()


@pytest.mark.parametrize('theme',['dark','light'])
@pytest.mark.parametrize('category,value',[('tool','TOOL_A'),('chamber','DSV1'),('recipe','RECIPE_A')])
def test_added_inspection_options_remain_readable_when_selected(browser,theme,category,value):
    css='\n'.join(re.findall(r'<style[^>]*>([\s\S]*?)</style>',SOURCE)[:2])
    markup=SOURCE[SOURCE.index('<div id="pfxWrap"'):SOURCE.index('<div class="controls">',SOURCE.index('<div id="pfxWrap"'))]
    script=SOURCE[SOURCE.index('var PFX_KEYS='):SOURCE.index('function inspectEmptyMessage(')]
    page=browser.new_page();page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    try:
        page.route('http://optima.test/**',lambda route:route.fulfill(content_type='text/html',body='<html data-theme="'+theme+'"><head><style>'+css+'</style></head><body>'+markup+'</body></html>'))
        page.goto('http://optima.test/')
        page.add_script_tag(content='''
function $(s){return document.querySelector(s);}
function esc(s){var span=document.createElement('span');span.textContent=s;return span.innerHTML;}
function contrast(el){function luminance(color){return color.match(/[\\d.]+/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:Math.pow((v+.055)/1.055,2.4);}).reduce((sum,v,i)=>sum+v*[.2126,.7152,.0722][i],0);}var style=getComputedStyle(el),a=luminance(style.color),b=luminance(style.backgroundColor);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);}
'''+script)
        page.locator('#pfxInput-'+category).fill(value)
        page.locator('#pfxInput-'+category+' + button').click()
        label=page.locator('#pfxChecks-'+category+' label')
        assert ' '.join(label.inner_text().split())==value+' ×'
        assert label.locator('input').is_checked()
        assert label.evaluate('contrast')>=4.5
        label.locator('input').uncheck()
        assert label.evaluate('contrast')>=4.5
        label.locator('input').check()
        page.evaluate("document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'")
        assert label.evaluate('contrast')>=4.5
        page.reload();page.add_script_tag(content='function $(s){return document.querySelector(s);}function esc(s){return s;}'+script+'pfxRenderAll();')
        assert label.locator('input').is_checked() and value in label.inner_text()
        label.locator('a').click()
        assert label.count()==0 and page.evaluate('(cat)=>pfxChecked(cat)',category)==[]
        assert not errors
    finally:page.close()
