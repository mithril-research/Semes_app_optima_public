"""Actual offline documents expose selected tabs only, without network requests."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from src.app.export_html import build_export_html


def test_offline_each_tab_and_combined_exports(tmp_path):
    static=Path('src/app/static');source=(static/'index.html').read_text()
    wafer=dict(wafer_id='EXAMPLE*w',equipment='EXAMPLE',tool='EXAMPLE',chamber='dsv1',recipe='R',date='2026-11-26',ts='2026-11-26T12:00:00',ratio=.5,score=.5,threshold=1.,verdict='OK',band='ok')
    cfg=dict(model_id='demo',equipment='EXAMPLE',now='2026-11-26T13:00:00',sensors=['S1'],recon_sensors=['S1'],recipes=['R'],status={'model_ready':True},rule={'mode':'raw','bands':{'warn':2,'crit':3}},models={'models':[]},step_times={},export_manual_query=True)
    cases=[['overview'],['full-analysis'],['detail'],['manual'],['search'],['overview','detail'],['overview','full-analysis','detail','manual','search']]
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        for index,tabs in enumerate(cases):
            artifact=tmp_path/(str(index)+'.html');artifact.write_text(build_export_html(source,[wafer],{},dict(cfg,export_tabs=tabs),static))
            page=browser.new_page();errors=[];external=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('request',lambda request:external.append(request.url) if request.url.startswith(('http:','https:')) else None)
            page.goto(artifact.as_uri(),wait_until='load')
            page.wait_for_function("document.querySelector('.view.active').id === 'view-'+window.SEMES_EXPORT_TABS[0]")
            page.wait_for_timeout(150)
            actual=page.locator('.gnb [data-view]:visible').evaluate_all('(buttons)=>buttons.map(button=>button.dataset.view)')
            assert actual==tabs,(tabs,actual)
            assert page.locator('.view.active:visible').count()==1
            if 'manual' in tabs:assert page.locator('#mtBody tr').count()==1
            page.evaluate("switchView('settings')")
            assert page.locator('.view.active').get_attribute('id')=='view-'+tabs[0]
            for tab in tabs:
                page.locator('.gnb [data-view="'+tab+'"]').click()
                page.wait_for_function('(tab)=>document.querySelector(".view.active").id==="view-"+tab',arg=tab)
            assert not errors,(tabs,errors)
            assert not external,(tabs,external)
            page.close()
        browser.close()


def test_export_tab_controls_group_options_and_preserve_checked_values():
    source=Path('src/app/static/index.html').read_text()
    controls=source[source.index('      <div id="exportFeatures"'):source.index('      <button class="btn primary" id="exportHtmlBtn"')]
    script=source[source.index('function exportSelectedTabs()'):source.index('function wireSettings(){')]
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();page.set_content(controls);page.add_script_tag(content=script);page.evaluate('wireExportTabs()')
        assert len(page.evaluate('exportSelectedTabs()'))==5
        page.locator('[data-export-tab="full-analysis"]').uncheck()
        assert page.locator('#exportDifferences').is_disabled()
        assert page.locator('#exportTrendStats input').first.is_disabled()
        page.locator('[data-export-tab="full-analysis"]').check()
        assert page.locator('#exportDifferences').is_checked() and page.locator('#exportDifferences').is_enabled()
        page.locator('#exportBasic').click();assert page.evaluate('exportSelectedTabs()')==['overview']
        assert not page.locator('#exportScores').is_checked()
        page.locator('#exportAll').click();assert len(page.evaluate('exportSelectedTabs()'))==5
        assert page.locator('#exportTrendStats input:checked').count()==4
        browser.close()
