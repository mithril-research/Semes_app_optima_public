"""Visible settings stay available while a dashboard status refresh is pending."""
from pathlib import Path
from playwright.sync_api import sync_playwright


def test_settings_entry_during_pending_dashboard_status():
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page()
            page.set_content('<div id="view-equipment-dashboard" class="active"></div><div id="view-overview"></div><div id="view-settings"><select id="settingsEquipment"></select><div id="equipmentModels"></div><div id="equipmentDataFolders"></div></div>')
            page.add_script_tag(content=r'''
var modelCalls=0,resolveStatus;window.pickFolder=async()=>'';
window.fetch=async function(url){var data;
 if(url==='/api/equipment-dashboard')data={slots:[{id:'A',name:'Fixture A',chamber_paths:{}}],default_equipment:'A'};
 else if(url==='/api/equipment-models'){modelCalls++;data={models:[],equipments:[{equipment:'A',name:'Fixture A',uses_common:true,ready:false}]};}
 else return new Promise(resolve=>{resolveStatus=()=>resolve({ok:true,json:async()=>({hour:{total:12,bad:2},hour_chambers:[{chamber:'dsv1',total:12,ng:2,level:'normal'}]})});});
 return {ok:true,json:async()=>data};
};''')
            page.add_script_tag(content=Path('src/app/static/equipment_dashboard.js').read_text())
            page.wait_for_function('typeof resolveStatus==="function"')
            assert page.evaluate('modelCalls')==0
            page.evaluate('document.getElementById("view-settings").classList.add("active");EquipmentDashboard.refresh();void 0')
            page.locator('#equipmentModels [data-equipment=A] input').wait_for()
            assert page.evaluate('modelCalls')==1
            page.evaluate('resolveStatus();void 0')
            page.evaluate('EquipmentDashboard.ready')
            assert page.locator('.ed-chamber small').inner_text()=='2 / 12'
            assert page.locator('#equipmentModels [data-equipment=A] input').count()==1
            assert page.evaluate('modelCalls')==1
        finally:
            browser.close()
