from pathlib import Path
from playwright.sync_api import sync_playwright

def test_register_and_settings_six_chambers():
    root=Path(__file__).resolve().parents[1]
    js=(root/'src/app/static/equipment_dashboard.js').read_text()
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        try:
            page=browser.new_page(viewport={'width':1280,'height':900})
            page.set_default_timeout(7000)
            page.set_content('<div id="view-equipment-dashboard" class="active"></div><div id="view-settings" class="active"><select id="settingsEquipment"></select><div id="equipmentDataFolders"></div></div><div id="overviewEquipmentHeading"></div>')
            page.add_style_tag(content=(root/'src/app/static/equipment_dashboard.css').read_text())
            page.add_script_tag(content='''
              var registry={slots:Array(9).fill(null),default_equipment:''},fail=false;
              function invalidateOverviewQuery(){};
              async function pickFolder(){return '/picked/folder';}
              window.fetch=async function(url,options){
                if(url.startsWith('/api/overview'))return {ok:true,json:async()=>({hour_chambers:[],hour:{}})};
                if(options&&options.method==='PUT'){
                  if(fail)return {ok:false,json:async()=>({detail:'저장 실패'})};
                  var slot=Number(url.split('/').pop()),body=JSON.parse(options.body);
                  registry.slots[slot]=body;registry.default_equipment=body.id;
                }
                return {ok:true,json:async()=>JSON.parse(JSON.stringify(registry))};
              };
            '''+js)
            page.evaluate('()=>EquipmentDashboard.ready')
            page.locator('.ed-add').first.click()
            form=page.locator('.ed-dialog form')
            form.locator('[name=equipment]').fill('A')
            form.locator('[name=name]').fill('설비 A')
            assert form.locator('.ed-chamber-folder').count()==6
            for i in range(1,7):form.locator(f'[name=dsv{i}]').fill(f'/data/A/input{i}')
            form.locator('[type=submit]').click()
            page.wait_for_function('!document.querySelector(".ed-dialog")&&document.querySelectorAll("#equipmentDataFolders .ed-chamber-folder").length===6')
            assert page.evaluate('registry.slots[0].chamber_paths.dsv6')=='/data/A/input6'
            panel=page.locator('#equipmentDataFolders')
            panel.locator('[name=dsv2]').fill('/new/dsv2')
            panel.get_by_role('button',name='저장',exact=True).click()
            page.wait_for_function('registry.slots[0].chamber_paths.dsv2==="/new/dsv2"&&!document.querySelector("#equipmentDataFolders .primary").disabled')
            page.evaluate('fail=true')
            panel.locator('[name=dsv1]').fill('/unsaved')
            panel.get_by_role('button',name='저장',exact=True).click()
            page.wait_for_function('document.querySelector(".ed-folder-save-status").textContent==="저장 실패"')
            assert panel.locator('[name=dsv1]').input_value()=='/unsaved'
            assert page.evaluate('registry.slots[0].chamber_paths.dsv1')=='/data/A/input1'
            page.evaluate('fail=false')
            page.locator('.ed-edit').click()
            page.locator('.ed-dialog .ed-folder-browse').first.click()
            page.wait_for_function('document.querySelector(".ed-dialog[open] [name=dsv1]").value==="/picked/folder"')
            assert page.locator('.ed-dialog .ed-chamber-folder').count()==6
            # Actual Overview reinspection must send the currently opened equipment.
            html=(root/'src/app/static/index.html').read_text()
            manual='var MANUAL_INSPECTIONS='+html.split('var MANUAL_INSPECTIONS=',1)[1].split('setTimeout(pfxRenderAll,0);',1)[0]
            page.evaluate("document.body.insertAdjacentHTML('beforeend','<button id=manualInspectBtn>다시 검사</button>')")
            page.add_script_tag(content="""
                var inspectionBodies=[],selectedEquipment='B';
                function overviewEquipment(){return selectedEquipment;}
                function pfxChecked(){return [];}
                function $(selector){return document.querySelector(selector);}
                async function pollProgress(){}
                async function inspectionRequest(options){inspectionBodies.push(JSON.parse(options.body));return {ok:true,json:async()=>({n:1})};}
            """+manual)
            page.evaluate('()=>manualInspect()')
            page.evaluate("selectedEquipment='A'")
            page.evaluate('()=>manualInspect()')
            assert page.evaluate('inspectionBodies.map(body=>body.equipment)')==['B','A']
            # Keep A's request pending while switching to and starting B.
            page.evaluate("""() => {
              window.inspectionResolvers={};
              inspectionRequest=options=>new Promise(resolve=>{var key=JSON.parse(options.body).equipment;inspectionResolvers[key]=()=>resolve({ok:true,json:async()=>({n:1})});});
              selectedEquipment='A';window.pendingA=manualInspect();
            }""")
            assert page.locator('#manualInspectBtn').is_disabled()
            page.evaluate("selectedEquipment='B';syncManualInspectButton()")
            assert page.locator('#manualInspectBtn').is_enabled()
            page.evaluate('window.pendingB=manualInspect();void 0')
            assert page.locator('#manualInspectBtn').is_disabled()
            page.evaluate('inspectionResolvers.A();void 0')
            page.evaluate('()=>window.pendingA')
            assert page.locator('#manualInspectBtn').is_disabled()  # A finishing cannot unlock B.
            page.evaluate("selectedEquipment='A';syncManualInspectButton()")
            assert page.locator('#manualInspectBtn').is_enabled()
            page.evaluate("selectedEquipment='B';syncManualInspectButton();inspectionResolvers.B();void 0")
            page.evaluate('()=>window.pendingB')
            assert page.locator('#manualInspectBtn').is_enabled()
            stop='async function abortInspect(){'+html.split('async function abortInspect(){',1)[1].split('function syncSelectOptions(',1)[0]
            page.evaluate("document.body.insertAdjacentHTML('beforeend','<button id=abortBtn></button><button id=pauseBtn>일시중단</button><input id=apTgl type=checkbox checked><div id=watchToggle class=on></div>')")
            page.add_script_tag(content="""
                var stopBodies=[];window.confirm=()=>true;
                window.fetch=async function(url,options){stopBodies.push({url:url,body:JSON.parse(options.body)});return {ok:true};};
            """+stop)
            page.evaluate("selectedEquipment='B'")
            page.evaluate('()=>abortInspect()')
            assert page.evaluate('stopBodies[0].body.equipment')=='B'
            assert page.locator('#apTgl').is_checked()  # Global automatic monitoring remains enabled.
            page.evaluate('()=>togglePause()')
            assert page.evaluate('stopBodies[1].body')=={'paused':True,'equipment':'B'}
        finally:browser.close()
