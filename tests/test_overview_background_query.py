"""An option query starts in the background even when its debounce has not fired."""
import pytest
from tests.test_overview_tab_retention import page, select_all
from tests.test_overview_loading_status import hold_cards, release_cards


def hold_background_cards(page):
    hold_cards(page)
    page.evaluate("""()=>{
      var previous=window.fetch;window.backgroundQueryRequests=[];
      window.fetch=function(url,options){
        if(String(url).startsWith('/api/overview?')&&!String(url).includes('range=1h'))backgroundQueryRequests.push(String(url));
        return previous(url,options);
      };
    }""")


@pytest.mark.parametrize('tab',['settings','manual','search'])
def test_leaving_before_debounce_keeps_same_query_running(page,tab):
    hold_background_cards(page)
    page.evaluate("Object.keys(CHK_CH).forEach(k=>CHK_CH[k]=true);Object.keys(CHK_RC).forEach(k=>CHK_RC[k]=true);renderChecks();onCheckChange();switchView('"+tab+"');")
    page.wait_for_function('releaseCards.length>0')
    assert page.locator('.view.active').get_attribute('id')=='view-'+tab
    assert page.evaluate('OVERVIEW_QUERY_READY&&!OVERVIEW_AUTO_PENDING')
    release_cards(page)
    page.wait_for_function('OVERVIEW_DEFERRED_RENDER!==null')
    calls=page.evaluate("backgroundQueryRequests.length")
    page.evaluate("switchView('overview')")
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    assert page.evaluate("backgroundQueryRequests.length")==calls
    assert page.locator('#overviewScoreStatus').inner_text()!='조회 중…'


def test_return_while_query_pending_keeps_loading_and_does_not_restart(page):
    hold_background_cards(page);select_all(page)
    page.wait_for_function('releaseCards.length>0')
    calls=page.evaluate("backgroundQueryRequests.length")
    page.evaluate("switchView('settings');switchView('overview')")
    assert page.locator('#overviewScoreStatus').inner_text()=='조회 중…'
    assert page.evaluate("backgroundQueryRequests.length")==calls
    release_cards(page)
    page.wait_for_function('OV&&OVERVIEW_APPLIED_QUERY===window._overviewPaintedQuery')
    assert page.evaluate("backgroundQueryRequests.length")==calls


def test_reset_while_hidden_prevents_background_query_from_painting(page):
    hold_background_cards(page)
    page.evaluate("Object.keys(CHK_CH).forEach(k=>CHK_CH[k]=true);Object.keys(CHK_RC).forEach(k=>CHK_RC[k]=true);renderChecks();onCheckChange();switchView('settings');")
    page.wait_for_function('releaseCards.length>0')
    page.evaluate('invalidateOverviewQuery(true)');release_cards(page)
    page.wait_for_timeout(250);page.evaluate("switchView('overview')")
    assert page.evaluate('OV===null&&OVERVIEW_DEFERRED_RENDER===null&&!OVERVIEW_QUERY_READY')
