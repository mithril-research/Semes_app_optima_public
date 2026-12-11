"""Registration must load, save and recover per-equipment auxiliary settings."""
from tests.test_settings_equipment_picker import page, STATIC


def open_slot(page,slot,edit=False):
    page.add_style_tag(content=(STATIC/'equipment_dashboard.css').read_text())
    page.locator('.ed-card[data-slot="'+str(slot)+'"] '+('.ed-edit' if edit else '.ed-add')).click()
    page.wait_for_selector('.ed-dialog select[aria-label="설비 등록 모델 선택"]')
    page.wait_for_function("!document.querySelector('.ed-dialog .ed-actions .primary').disabled")


def fill_new(page):
    open_slot(page,2)
    page.locator('.ed-dialog [name=equipment]').fill('C')
    page.locator('.ed-dialog [name=name]').fill('설비 C')


def submit(page):page.locator('.ed-dialog .ed-actions .primary').click()


def test_registration_saves_both_auxiliary_paths_for_new_equipment(page):
    fill_new(page)
    assert page.locator('.ed-dialog').get_by_role('button',name='보조모델 경로 다시 불러오기').is_hidden()
    page.locator('.ed-dialog [name=aux_step_time]').fill('/new/C/time')
    page.locator('.ed-dialog [name=aux_cylinder]').fill('/new/C/cylinder')
    submit(page);page.wait_for_selector('.ed-dialog',state='detached')
    assert page.evaluate('auxiliaryPaths.C')=={'step_time':'/new/C/time','cylinder':'/new/C/cylinder'}
    assert page.evaluate('auxiliaryPaths.A.step_time')=='/aux/A/time'
    assert page.evaluate('auxiliaryPaths.B.cylinder')=='/aux/B/cylinder'
    open_slot(page,2,edit=True)
    assert page.locator('.ed-dialog [name=aux_step_time]').input_value()=='/new/C/time'
    assert page.locator('.ed-dialog [name=aux_cylinder]').input_value()=='/new/C/cylinder'


def test_edit_preserves_existing_paths_and_blank_clears_only_changed_equipment(page):
    open_slot(page,0,edit=True)
    assert page.locator('.ed-dialog [name=aux_step_time]').input_value()=='/aux/A/time'
    submit(page);page.wait_for_selector('.ed-dialog',state='detached')
    assert not page.evaluate("calls.some(c=>c.url==='/api/equipment-auxiliary-models/A'&&c.method==='PUT')")
    open_slot(page,0,edit=True)
    page.locator('.ed-dialog [name=aux_step_time]').fill('')
    submit(page);page.wait_for_selector('.ed-dialog',state='detached')
    assert page.evaluate('auxiliaryPaths.A')=={'step_time':'','cylinder':'/aux/A/cylinder'}
    assert page.evaluate('auxiliaryPaths.B.step_time')=='/aux/B/time'


def test_failed_auxiliary_save_keeps_dialog_inputs_and_allows_retry(page):
    fill_new(page)
    assert page.locator('.ed-dialog').get_by_role('button',name='보조모델 경로 다시 불러오기').is_hidden()
    page.locator('.ed-dialog [name=aux_step_time]').fill('/new/C/time')
    page.evaluate('failAux=true');submit(page)
    page.wait_for_function("document.querySelector('.ed-dialog [role=alert]').textContent.includes('aux save failed')")
    assert page.locator('.ed-dialog [name=aux_step_time]').input_value()=='/new/C/time'
    assert page.evaluate('slots[2].id')=='C'
    page.evaluate('failAux=false');submit(page);page.wait_for_selector('.ed-dialog',state='detached')
    assert page.evaluate('auxiliaryPaths.C.step_time')=='/new/C/time'


def test_edit_waits_for_auxiliary_loading_before_saving(page):
    page.evaluate('deferAuxA=true')
    page.locator('.ed-card[data-slot="0"] .ed-edit').click()
    page.wait_for_function('releaseAuxA!==null')
    assert page.locator('.ed-dialog .ed-actions .primary').is_disabled()
    page.evaluate('releaseAuxA();void 0')
    page.wait_for_function("!document.querySelector('.ed-dialog .ed-actions .primary').disabled")
    assert page.locator('.ed-dialog [name=aux_cylinder]').input_value()=='/aux/A/cylinder'
