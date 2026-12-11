from pathlib import Path
from playwright.sync_api import sync_playwright


def test_calendar_scoping_empty_first_load_recovery_and_visible_errors():
    source=Path('src/app/static/index.html').read_text()
    js=source[source.index("let CAL_MONTH='';"):source.index('// ===================== 설정 뷰')]
    markup='<select id="calEquipment" aria-label="이력 검색 설비 선택" onchange="calEquipmentChanged()"></select><div id="calLabel"></div><div id="calStatus"></div><div id="calGrid"></div><div id="dayPanel" class="hide"><span id="dayTitle"></span><span id="dayCount"></span><div id="dayScatter"></div><div id="dayList"></div></div>'
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(markup)
        page.add_script_tag(content=r'''
var equipment='OVERVIEW_OTHER',manual='MANUAL_OTHER',stage='empty',calls=[];
window.$=s=>document.querySelector(s);window.overviewEquipment=()=>equipment;window.overviewEquipmentQuery=()=>'&equipment='+equipment;
window.renderSensorBars=(g,base,list,opts)=>{window.archiveEquipment=opts.equipment;};
window.esc=s=>String(s);window.gradeOf=w=>'ok';window.gradeColor=g=>'grey';window.GLABEL={ok:'정상'};window.drawScatter=function(){};
window.fetch=async function(url){calls.push(url);var data={};
 if(url==='/api/equipment-dashboard')return {ok:true,json:async()=>({slots:[{id:'A',name:'설비 A'},{id:'B',name:'설비 B'}],default_equipment:'A'})};
 var selected=new URL(url,'http://localhost').searchParams.get('equipment')||'ALL';
 if(url.startsWith('/api/archive/'))return {ok:true,json:async()=>({sensors:[],recipe:'R'})};
 if(stage==='error')return {ok:false,json:async()=>({detail:'조회 실패 테스트'})};
 if(url.startsWith('/api/calendar/day/'))data={wafers:[{wafer_id:selected+'*w',equipment:selected,stored_only:true,has_archive:false,ratio:1.2,chamber:'dsv1',recipe:'R',ts:'2026-10-20T12:00:00'}]};
 else data=stage==='empty'?{days:[],latest_date:null}:{days:url.includes('2026-10')?[{date:'2026-10-20',count:1,avg:1.2}]:[],latest_date:'2026-10-20',stored_only_count:1};
 return {ok:true,json:async()=>data};
};
''')
        page.add_script_tag(content=js)
        page.evaluate('loadCalendar()')
        assert page.evaluate('_CAL_JUMPED') is False
        page.evaluate("stage='saved';loadCalendar()")
        assert page.locator('#calLabel').inner_text()=='2026-10'
        assert page.locator('.cal-cell.has').count()==1
        page.locator('.cal-cell.has').click()
        page.wait_for_function("document.querySelector('.day-row')")
        assert 'A*w' in page.locator('.day-row').inner_text()
        assert '검사 당시 저장 결과' in page.locator('.day-row').get_attribute('title')
        page.get_by_label('이력 검색 설비 선택').select_option('B')
        page.wait_for_function("document.querySelector('#calStatus').textContent.includes('B')&&!document.querySelector('#calStatus').textContent.includes('조회 중')")
        assert page.evaluate('calls[calls.length-1]').endswith('equipment=B')
        assert 'B' in page.locator('#calStatus').inner_text()
        assert page.locator('#dayList').inner_text()==''
        assert page.evaluate('equipment')=='OVERVIEW_OTHER' and page.evaluate('manual')=='MANUAL_OTHER'
        page.locator('.cal-cell.has').click();page.wait_for_selector('.day-row')
        assert 'B*w' in page.locator('.day-row').inner_text()
        page.evaluate("openArchive('2026-10-20','B*w',{equipment:'B',wafer_id:'B*w',ratio:1.2,verdict:'NG'},document.querySelector('.day-row'))")
        assert page.evaluate('archiveEquipment')=='B'
        assert page.evaluate("calls.filter(url=>url.startsWith('/api/archive/')).every(url=>url.endsWith('equipment=B'))")
        assert page.get_by_label('이력 검색 설비 선택').locator('option').all_text_contents()==['전체 설비','A · 설비 A','B · 설비 B']
        page.get_by_label('이력 검색 설비 선택').select_option('')
        page.wait_for_function("document.querySelector('#calStatus').textContent.startsWith('전체 설비')&&!document.querySelector('#calStatus').textContent.includes('조회 중')")
        assert 'equipment=' in page.evaluate('calls[calls.length-1]')
        page.evaluate("stage='error';loadCalendar()")
        assert '조회 실패 테스트' in page.locator('#calStatus').inner_text()
        assert '불러오지 못했습니다' in page.locator('#calGrid').inner_text()
        assert not errors
        browser.close()


def test_late_calendar_response_and_equipment_refresh_keep_selection_isolated():
    source=Path('src/app/static/index.html').read_text()
    js=source[source.index("let CAL_MONTH='';"):source.index('// ===================== 설정 뷰')]
    markup='<select id="calEquipment" aria-label="이력 검색 설비 선택" onchange="calEquipmentChanged()"></select><div id="calLabel"></div><div id="calStatus"></div><div id="calGrid"></div><div id="dayPanel"><span id="dayTitle"></span><span id="dayCount"></span><div id="dayScatter"></div><div id="dayList"></div></div>'
    with sync_playwright() as p:
        browser=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=browser.new_page();page.set_content(markup)
        page.add_script_tag(content=r'''
var registry={slots:[{id:'A',name:'설비 A'},{id:'B',name:'설비 B'}],default_equipment:'A'},hold=false,release=null;
window.$=s=>document.querySelector(s);window.overviewEquipment=()=>'OVERVIEW';window.esc=s=>String(s);window.gradeOf=()=> 'ok';window.gradeColor=()=> 'grey';window.drawScatter=()=>{};
window.fetch=async function(url){
 if(url==='/api/equipment-dashboard')return {ok:true,json:async()=>registry};
 var selected=new URL(url,'http://localhost').searchParams.get('equipment'),data;
 if(hold&&selected==='A'){hold=false;await new Promise(resolve=>release=resolve);}
 if(url.startsWith('/api/calendar/day/'))data={wafers:[]};
 else data={days:[{date:CAL_MONTH+'-01',count:selected==='A'?1:2,avg:.5}],latest_date:CAL_MONTH+'-01'};
 return {ok:true,json:async()=>data};
};
''')
        page.add_script_tag(content=js)
        page.evaluate('calLoadEquipments()')
        page.evaluate('hold=true;void loadCalendar()');page.wait_for_function('!!release')
        page.get_by_label('이력 검색 설비 선택').select_option('B')
        page.wait_for_function("document.querySelector('.cal-cell.has .cnt').textContent==='2장'")
        page.evaluate('release()');page.wait_for_timeout(100)
        assert page.locator('.cal-cell.has .cnt').inner_text()=='2장'
        page.evaluate("registry.slots.push({id:'C',name:'설비 C'});calSetEquipments(registry,true)")
        assert page.get_by_label('이력 검색 설비 선택').input_value()=='B'
        assert page.get_by_label('이력 검색 설비 선택').locator('option').count()==4
        page.evaluate("registry.slots=registry.slots.filter(e=>e.id!=='B');calSetEquipments(registry,true)")
        assert page.get_by_label('이력 검색 설비 선택').input_value()==''
        assert page.locator('#dayList').inner_text()==''
        browser.close()
