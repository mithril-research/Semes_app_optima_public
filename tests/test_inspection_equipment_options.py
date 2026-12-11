"""Inspection prefixes and dates remain independent through real equipment navigation."""
from tests.test_overview_tab_retention import page, STATIC
from tests.test_overview_restart import BOOT


def boot_dashboard(page):
    page.add_script_tag(content=BOOT+'\n'+(STATIC/'equipment_dashboard.js').read_text())
    page.evaluate('EquipmentDashboard.ready')
    page.evaluate('''()=>{
      window.optionRequests=[];window.inspectionRequest=async function(options){optionRequests.push(JSON.parse(options.body));return {ok:true,json:async()=>({n:1})};};
    }''')


def add_filter(page,category,value):
    page.locator('#pfxInput-'+category).fill(value)
    page.locator('#pfxInput-'+category+' + button').click()


def set_dates(page,start,end):
    page.locator('#pfxDateFrom').fill(start);page.locator('#pfxDateFrom').dispatch_event('change')
    page.locator('#pfxDateTo').fill(end);page.locator('#pfxDateTo').dispatch_event('change')


def filters(page):
    return page.evaluate("({tool:pfxChecked('tool'),chamber:pfxChecked('chamber'),recipe:pfxChecked('recipe'),from:document.getElementById('pfxDateFrom').value,to:document.getElementById('pfxDateTo').value})")


def test_filters_dates_requests_and_reload_are_equipment_owned(page):
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    # Existing shared filters must not silently populate every registered tool.
    page.evaluate("localStorage.setItem('inspectPrefixes',JSON.stringify([{p:'OLD_SHARED',on:true}]));localStorage.setItem('inspectDateFrom','2020-01-01')")
    boot_dashboard(page);page.evaluate("EquipmentDashboard.open('EXAMPLE_A')")
    assert filters(page)==dict(tool=[],chamber=[],recipe=[],**{'from':'','to':''})
    for cat,value in [('tool','EXAMPLE_A'),('chamber','DSV1'),('recipe','R_A')]:add_filter(page,cat,value)
    set_dates(page,'2026-10-01','2026-10-15')
    a=filters(page)
    page.locator('#pfxInput-recipe').fill('unfinished A')
    page.evaluate("EquipmentDashboard.open('EXAMPLE_B')")
    assert filters(page)==dict(tool=[],chamber=[],recipe=[],**{'from':'','to':''})
    assert page.locator('#pfxInput-recipe').input_value()==''
    for cat,value in [('tool','EXAMPLE_B'),('chamber','DSV3'),('recipe','R_B')]:add_filter(page,cat,value)
    set_dates(page,'2026-11-01','2026-11-10')
    b=filters(page)
    page.evaluate('manualInspect()')
    assert page.evaluate('optionRequests.at(-1)')==dict(equipment='EXAMPLE_B',summary_only=True,tool_prefixes=['EXAMPLE_B'],chamber_prefixes=['DSV3'],recipe_prefixes=['R_B'],date_from='2026-11-01',date_to='2026-11-10')
    page.evaluate("EquipmentDashboard.open('EXAMPLE_A')");assert filters(page)==a
    page.evaluate('manualInspect()')
    assert page.evaluate('optionRequests.at(-1).equipment')=='EXAMPLE_A'
    assert page.evaluate('optionRequests.at(-1).recipe_prefixes')==['R_A']
    # Removing/toggling/clearing one equipment never changes the other equipment.
    page.locator('#pfxChecks-chamber input').uncheck()
    page.locator('#pfxChecks-recipe a').click();page.evaluate('pfxDateClear()')
    a_cleared=filters(page)
    assert a_cleared['chamber']==[] and a_cleared['recipe']==[] and a_cleared['from']==''
    page.evaluate("EquipmentDashboard.open('EXAMPLE_B')");assert filters(page)==b
    # A stale pre-fix snapshot must not restore another tool's inspection dates.
    page.evaluate('''()=>{var saved=captureOverviewEquipment();saved.controls.pfxDateFrom={value:'2020-01-01'};saved.controls.pfxDateTo={value:'2020-01-02'};OVERVIEW_EQUIPMENT_VIEWS.set('EXAMPLE_B',saved);restoreOverviewEquipment('EXAMPLE_B');}''')
    assert filters(page)==b
    assert not page.evaluate("Object.keys(captureOverviewEquipment().controls).some(k=>k.startsWith('pfx'))")
    # Reload the browser page, keeping its storage, then reopen each real tool.
    page.reload();boot_dashboard(page)
    page.evaluate("EquipmentDashboard.open('EXAMPLE_B')");assert filters(page)==b
    page.evaluate("EquipmentDashboard.open('EXAMPLE_A')");assert filters(page)==a_cleared
    assert page.evaluate("JSON.parse(localStorage.getItem('inspectPrefixes'))[0].p")=='OLD_SHARED'
    assert not errors
