"""Option queries show immediate status even before the first card exists."""
from tests.test_overview_tab_retention import page, select_all


def hold_cards(page, fail=False):
    page.evaluate('''fail=>{
      var previous=window.fetch;window.releaseCards=[];
      window.fetch=async function(url,options){
        if(String(url).startsWith('/api/overview?')){
          await new Promise(resolve=>releaseCards.push(resolve));
          if(fail)return {ok:false,status:503};
        }
        return previous(url,options);
      };
    }''',fail)


def release_cards(page):
    page.evaluate('releaseCards.splice(0).forEach(resolve=>resolve())')


def test_first_option_query_shows_loading_until_cards_arrive(page):
    hold_cards(page)
    # Checking only one required category keeps the selection prompt.
    page.locator('#chkChambers label').first.click()
    assert page.locator('#overviewScoreStatus').inner_text()=='챔버와 유형을 선택하세요.'
    page.locator('#chkRecipes label').first.click()
    assert page.locator('#overviewScoreStatus').inner_text()=='조회 중…'
    page.wait_for_function('releaseCards.length>0')
    assert page.evaluate('OV===null')
    assert page.locator('#overviewScoreStatus').is_visible()
    assert page.locator('#overviewScoreStatus').inner_text()=='조회 중…'
    release_cards(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    assert page.locator('#overviewScoreStatus').inner_text()!='조회 중…'


def test_option_change_shows_loading_and_error_replaces_it(page):
    select_all(page);page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    hold_cards(page,fail=True)
    for checkbox in page.locator('#chkRecipes input').all():
        if checkbox.is_checked():checkbox.locator('..').click()
    assert page.locator('#overviewScoreStatus').inner_text()=='챔버와 유형을 선택하세요.'
    page.locator('#chkRecipes label').first.click()
    assert page.locator('#overviewScoreStatus').inner_text()=='조회 중…'
    page.wait_for_function('releaseCards.length>0')
    release_cards(page)
    page.wait_for_function("document.getElementById('overviewScoreStatus').textContent.includes('실패')")
    assert page.locator('#overviewScoreStatus').inner_text()!='조회 중…'


def test_clearing_options_during_loading_restores_prompt_not_old_result(page):
    hold_cards(page);select_all(page)
    page.wait_for_function('releaseCards.length>0')
    for checkbox in page.locator('#chkRecipes input').all():
        if checkbox.is_checked():checkbox.locator('..').click()
    assert page.locator('#overviewScoreStatus').inner_text()=='챔버와 유형을 선택하세요.'
    release_cards(page)
    page.wait_for_timeout(300)
    assert page.evaluate('OV===null')
    assert page.locator('#overviewScoreStatus').inner_text()=='챔버와 유형을 선택하세요.'
