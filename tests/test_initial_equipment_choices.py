"""Registered equipment can be selected before any history query."""
from tests.test_all_sensor_disk_cache import page


def registry(page, entries):
    page.evaluate('''entries=>{window.registryEntries=entries;window.registryCalls=0;
      const base=window.fetch;window.fetch=async(url,opts)=>{
        if(url==='/api/equipment-dashboard'){registryCalls++;return {ok:true,json:async()=>({slots:registryEntries})};}
        return base(url,opts);
      };
    }''', entries)


def choices(page):
    return page.locator('.fa-equipments input').evaluate_all('(nodes)=>nodes.map(n=>n.value)')


def test_registered_equipment_without_history_selects_before_query(page):
    registry(page, [{'id':'EQ_EMPTY'}, None, {'id':'EQ_B'}, {'id':'EQ_A'}])
    page.evaluate('FullAnalysis.init({entry:true})')
    assert choices(page)==['EQ_A','EQ_B','EQ_EMPTY']
    assert page.evaluate('metadataCalls')==0
    page.locator('.fa-equipments input[value=EQ_A]').uncheck()
    page.locator('.fa-equipments input[value=EQ_B]').check()
    page.wait_for_timeout(250)
    assert page.evaluate('metadataCalls')==0
    assert page.evaluate('FullAnalysis.state.equipments')==['EQ_B']
    assert page.evaluate('FullAnalysis.state.equipmentChambers.EQ_B===undefined')
    page.locator('.fa-query').click()
    page.wait_for_function('FullAnalysis.state.loaded')
    assert page.evaluate('FullAnalysis.state.display.current.length')==24
    assert page.evaluate("FullAnalysis.state.display.current.every(p=>p.tool==='EQ_B')")
    assert choices(page)==['EQ_A','EQ_B','EQ_EMPTY']
    assert page.evaluate('FullAnalysis.state.equipments')==['EQ_B']


def test_tab_reentry_refreshes_registration_and_keeps_manual_selection(page):
    registry(page, [{'id':'EQ_B'}])
    page.evaluate('FullAnalysis.init({entry:true})')
    page.locator('.fa-equipments input[value=EQ_B]').uncheck()
    page.evaluate("registryEntries=[{id:'EQ_B'},{id:'EQ_NEW'}];FullAnalysis.init({entry:true})")
    assert choices(page)==['EQ_B','EQ_NEW']
    assert page.evaluate('FullAnalysis.state.equipments')==[]
    assert page.evaluate('metadataCalls')==0
    assert page.evaluate('registryCalls')==2


def test_failed_registry_can_retry_without_blocking_controls(page):
    page.evaluate('''()=>{const base=window.fetch;window.fetch=async(url,opts)=>url==='/api/equipment-dashboard'?{ok:false}:base(url,opts);}''')
    page.evaluate('FullAnalysis.init({entry:true})')
    assert page.locator('.fa-query').is_enabled()
    registry(page, [{'id':'EQ_A'}])
    page.evaluate('FullAnalysis.init({entry:true})')
    assert choices(page)==['EQ_A']
    assert page.evaluate('metadataCalls')==0
