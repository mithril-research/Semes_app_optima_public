"""Manual browser benchmark. Set OPTIMA_BASELINE, OPTIMA_BENCH_OUT, OPTIMA_FIREFOX."""
import json,statistics,os
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright

ROOTS={'before':Path(os.environ.get('OPTIMA_BASELINE','/tmp/optima_perf_round2_baseline_3ca0959')),'after':Path(__file__).resolve().parents[1]}
OUT=Path(os.environ.get('OPTIMA_BENCH_OUT','/tmp/optima-round2-benchmark'));OUT.mkdir(parents=True,exist_ok=True)

@pytest.mark.parametrize('phase',['before','after'])
def test_dashboard_repeat_refresh(phase):
 with sync_playwright() as p:
  browser=p.firefox.launch(executable_path=os.environ.get('OPTIMA_FIREFOX','/tmp/semes-optima-browsers/firefox-1555/firefox/firefox'),headless=True)
  page=browser.new_page();page.set_content('<div id="view-equipment-dashboard" class="active"></div><div id="view-overview"></div><div id="equipmentFavorites"></div><div id="view-settings"><select id="settingsEquipment"></select><div id="equipmentModels"></div><div id="equipmentDataFolders"></div></div>')
  page.add_script_tag(content=r'''
var calls=[],tick=0;var slots=Array.from({length:9},(_,i)=>({id:'EQ_'+i,name:'Fixture '+i,chamber_paths:{},favorite:i===0}));
function registry(){return JSON.parse(JSON.stringify({slots:slots,default_equipment:'EQ_0',chamber_path_exists:{}}));}
window.fetch=async function(url){calls.push(url);var data;
 if(url==='/api/equipment-dashboard'){tick++;data=registry();}
 else if(url==='/api/equipment-models')data={models:[],equipments:[]};
 else data={hour:{total:tick*10,bad:tick},hour_chambers:Array.from({length:6},(_,i)=>({chamber:'dsv'+(i+1),total:tick*10,ng:tick,level:'normal'}))};
 return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};};
''')
  page.add_script_tag(content=(ROOTS[phase]/'src/app/static/equipment_dashboard.js').read_text())
  page.evaluate('EquipmentDashboard.ready');page.wait_for_function("document.querySelectorAll('.ed-chamber').length===54")
  result=page.evaluate(r'''async()=>{
 var card=document.querySelector('.ed-card[data-equipment=EQ_0]'),tile=card.querySelector('.ed-chamber'),favorite=document.querySelector('.ed-favorite-link'),times=[];
 for(var i=0;i<5;i++){var start=performance.now();await EquipmentDashboard.refresh();times.push(performance.now()-start);}
 await new Promise(r=>setTimeout(r,20));
 var hiddenCalls=calls.filter(u=>u==='/api/equipment-models').length,totalCalls=calls.filter(u=>u.startsWith('/api/overview?')).length;
 var afterTile=document.querySelector('.ed-card[data-equipment=EQ_0] .ed-chamber'),currentTick=tick;
 var result={refresh_median_ms:times.sort((a,b)=>a-b)[2],models_hidden_calls:hiddenCalls,status_calls:totalCalls,card_preserved:card===document.querySelector('.ed-card[data-equipment=EQ_0]'),tile_preserved:tile===afterTile,favorite_preserved:favorite===document.querySelector('.ed-favorite-link'),latest_count:afterTile.querySelector('small').textContent,expected_count:tick+' / '+tick*10};
 document.getElementById('view-settings').classList.add('active');await EquipmentDashboard.refresh();await new Promise(r=>setTimeout(r,20));result.models_on_settings_entry=calls.filter(u=>u==='/api/equipment-models').length-hiddenCalls;
 return result;
}''')
  assert result['status_calls']==54
  assert result['latest_count']==result['expected_count']
  if phase=='after':assert result['card_preserved'] and result['tile_preserved'] and result['favorite_preserved'] and result['models_hidden_calls']==0 and result['models_on_settings_entry']==1
  (OUT/(phase+'_dashboard.json')).write_text(json.dumps(result,indent=2))
  browser.close()

@pytest.mark.parametrize('phase',['before','after'])
def test_dom_scheduler_work(phase):
 source=(ROOTS[phase]/'src/app/static/index.html').read_text();start=source.index('(function installOptimaChoices(){');script=source[start:source.index('</script>',start)]
 with sync_playwright() as p:
  browser=p.firefox.launch(executable_path=os.environ.get('OPTIMA_FIREFOX','/tmp/semes-optima-browsers/firefox-1555/firefox/firefox'),headless=True)
  page=browser.new_page();page.set_content('<div class="trend-sensor-area"></div>')
  page.add_script_tag(content="var perf={enhance_calls:0,sync_calls:0,contains_calls:0};function optEnhanceChoices(node){perf.enhance_calls++;}document.querySelector('.trend-sensor-area')._optSync=function(){perf.sync_calls++;};var oldContains=Element.prototype.contains;Element.prototype.contains=function(node){perf.contains_calls++;return oldContains.call(this,node);};")
  page.add_script_tag(content=script)
  result=page.evaluate(r'''async()=>{
 var fragment=document.createDocumentFragment();for(var i=0;i<1000;i++){var node=document.createElement('div');node.innerHTML='<label><input type="checkbox">item</label>';fragment.appendChild(node);}var start=performance.now();document.body.appendChild(fragment);
 for(var i=0;i<32;i++)document.dispatchEvent(new Event(i%2?'change':'click',{bubbles:true}));
 await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));return Object.assign({settled_ms:performance.now()-start},perf);
}''')
  assert result['enhance_calls']==1001
  if phase=='after':assert result['contains_calls']==0 and result['sync_calls']==1
  (OUT/(phase+'_dom.json')).write_text(json.dumps(result,indent=2))
  browser.close()


if __name__=="__main__":
 for phase in ("before","after"):
  test_dashboard_repeat_refresh(phase)
  test_dom_scheduler_work(phase)
 print("4 synthetic browser comparisons passed")
