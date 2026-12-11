"""Exercise real registration UI plus real Overview generation/scoping in Firefox."""
import json, subprocess, tempfile, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Share the existing Overview HTTP fixtures and extracted production functions.
base = Path('tests/check_overview_manual_query_ui.py').read_text().split("checks=r'''")[0]
exec(compile(base, '<overview-fixtures>', 'exec'))
dashboard = Path('src/app/static/equipment_dashboard.js').read_text()
css = Path('src/app/static/equipment_dashboard.css').read_text()
extra = r'''
// Complete the display globals retained by equipment snapshots; paint remains a fixture.
var BANDS={warn:2,crit:3},BAND_VIEW='all',DISP_DATA=null,SC_RULE=null;
var registry={slots:Array(9).fill(null),default_equipment:'',equipment_choices:['WUK370A','WUK370B']},requests=[],failSave=false,slowStatus=null,failStatus=false;
var overviewFetch=window.fetch;
window.fetch=async function(url,options){
 requests.push(url);var path=url.split('?')[0],p=new URL(url,location.href).searchParams;
 if(path==='/api/equipment-models')return {ok:true,json:async()=>({models:[],equipments:[]})};
 if(path.startsWith('/api/equipment-models/'))return {ok:true,json:async()=>({})};
 if(path==='/api/equipment-dashboard')return {ok:true,json:async()=>JSON.parse(JSON.stringify(registry))};
 if(path.startsWith('/api/equipment-dashboard/')){
  if(failSave)return {ok:false,json:async()=>({detail:'저장 실패'})};
  var body=JSON.parse(options.body||'{}');
  if(options.method==='DELETE'){var slot=Number(path.split('/').pop());registry.slots[slot]=null;if(!registry.slots.some(e=>e&&e.id===registry.default_equipment))registry.default_equipment=(registry.slots.find(Boolean)||{}).id||'';}
  else if(path.includes('/favorites/')){var equipment=registry.slots.find(e=>e&&e.id===decodeURIComponent(path.split('/').pop()));if(!equipment)return {ok:false,json:async()=>({detail:'등록된 설비 없음'})};equipment.favorite=body.favorite;}
  else if(path.endsWith('/default'))registry.default_equipment=body.equipment;
  else{var slot=Number(path.split('/').pop()),id=body.id.trim().toUpperCase();
   if(registry.slots.some((e,i)=>e&&i!==slot&&e.id===id))return {ok:false,json:async()=>({detail:'이미 등록된 장비 ID입니다.'})};
   registry.slots[slot]={id:id,name:body.name};if(!registry.default_equipment)registry.default_equipment=id;
  }return {ok:true,json:async()=>JSON.parse(JSON.stringify(registry))};
 }
 if(path==='/api/overview/options')return {ok:true,json:async()=>({model_id:'m',recipes:['A'],chambers:Array.from({length:6},(_,i)=>'dsv'+(i+1))})};
 if(path==='/api/overview'&&slowStatus&&p.get('equipment')==='WUK370B')await slowStatus;
 if(path==='/api/overview'&&failStatus&&p.get('equipment')==='WUK370B')return {ok:false,json:async()=>({detail:'준비 실패'})};
 if(path==='/api/overview'||path==='/api/chamber-status'){
  var eq=p.get('equipment');return {ok:true,json:async()=>({bounds:['2026-11-22T00:00:00','2026-11-23T00:00:00'],recipes:['A'],
   hour:{total:eq==='WUK370A'?10:20,bad:eq==='WUK370A'?1:2},hour_chambers:Array.from({length:6},(_,i)=>({chamber:'dsv'+(i+1),total:eq==='WUK370A'?10:20,ng:eq==='WUK370A'?1:2,level:i===0?'defect':'normal'}))})};
 }
 if(path==='/api/scatter')return {ok:true,json:async()=>({model_id:'m',points:[{wafer_id:p.get('equipment')+'_wafer',equipment:p.get('equipment'),chamber:'dsv1'}]})};
 return overviewFetch(url,options);
};
function initSettings(){} function checkModel(){} function mtLoadEquipments(){return Promise.resolve();}function calLoadEquipments(){return Promise.resolve(false);}function detailReady(){}
async function queryAndSelect(chamber){await queryOverviewPeriod();Object.keys(CHK_CH).forEach(c=>CHK_CH[c]=!chamber||c===chamber);Object.keys(CHK_RC).forEach(r=>CHK_RC[r]=true);renderChecks();onCheckChange();await waitFor(()=>OVERVIEW_QUERY_READY&&OV&&OVERVIEW_APPLIED_QUERY===overviewQueryKey());var before=plots;document.getElementById('drawScatterBtn').click();await waitFor(()=>plots>before);}
async function registerDevice(slot,id,name){document.querySelector('.ed-card[data-slot="'+slot+'"] .ed-add').click();var dialog=document.querySelector('.ed-dialog'),bounds=dialog.getBoundingClientRect();ok(Math.abs(bounds.left-(document.documentElement.clientWidth-bounds.width)/2)<2&&Math.abs(bounds.top-(innerHeight-bounds.height)/2)<2,'registration dialog is centered despite the global margin reset '+JSON.stringify({bounds:bounds.toJSON(),width:innerWidth,height:innerHeight}));await waitFor(()=>dialog.querySelector('select[aria-label="설비 등록 모델 선택"]'));var f=dialog.querySelector('form');f.elements.equipment.value=id;f.elements.name.value=name;f.requestSubmit();await waitFor(()=>!document.querySelector('.ed-dialog')&&registry.slots[slot]);await waitFor(()=>document.querySelectorAll('.ed-card[data-equipment] .ed-chamber').length===registry.slots.filter(Boolean).length*6);}
'''
checks = r'''
(async function(){
 await EquipmentDashboard.ready;
 ok(document.querySelectorAll('.ed-card').length===9&&document.querySelectorAll('.ed-empty').length===9,'starts with exactly nine empty registration slots');
 ok(!requests.some(u=>u.startsWith('/api/overview?')),'no status/score work is requested for empty slots');
 await registerDevice(0,'wuk370a','');
 ok(registry.slots[0].name==='', 'equipment registers with a blank optional display name');
 ok(document.querySelectorAll('.ed-empty').length===8&&registry.default_equipment==='WUK370A','first registration fills one slot and becomes default');
 ok(document.querySelector('.ed-default input').checked,'registered device has a default Overview checkbox');
 var identity=document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-card-identity'),title=identity.querySelector('.ed-open'),star=identity.querySelector('.ed-favorite'),titleBounds=title.getBoundingClientRect(),starBounds=star.getBoundingClientRect();
 ok(title.nextElementSibling===star&&starBounds.left-titleBounds.right>=0&&starBounds.left-titleBounds.right<=8&&Math.abs(starBounds.width-parseFloat(getComputedStyle(title).fontSize))<1&&Math.abs(starBounds.height-parseFloat(getComputedStyle(title).fontSize))<1,'favorite sits beside the equipment title and matches its font size');
 ok(document.querySelector('.ed-chamber').textContent.includes('1 / 10')&&document.querySelector('.ed-chamber').dataset.level==='defect','chamber figures and colors use the actual overview response');
 document.querySelector('.ed-card[data-slot="1"] .ed-add').click();await waitFor(()=>document.querySelector('.ed-dialog select[aria-label="설비 등록 모델 선택"]'));var f=document.querySelector('.ed-dialog form');f.elements.equipment.value='WUK370A';f.elements.name.value='중복';f.requestSubmit();await waitFor(()=>document.querySelector('.ed-dialog [role=alert]').textContent);
 ok(registry.slots.filter(Boolean).length===1,'duplicate registration leaves the slot empty');document.querySelector('.ed-dialog .ed-actions button[type="button"]').click();await waitFor(()=>!document.querySelector('.ed-dialog'));
 await registerDevice(8,'WUK370B','장비 B <img src=x onerror=alert(1)>');
 ok(document.querySelectorAll('.ed-card').length===9&&document.querySelectorAll('.ed-empty').length===7,'second registration keeps nine total slots');
 ok(!hostHasImage()&&alerts.length===0,'equipment names are text, not executable HTML');
 document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-favorite').click();await waitFor(()=>registry.slots[0].favorite&&!document.querySelector('.ed-favorite').disabled);
 ok(document.querySelectorAll('.ed-favorite-link').length===1&&document.querySelector('.ed-favorite-link').dataset.equipment==='WUK370A','favorite button immediately adds its equipment to the sidebar');
 document.querySelector('.ed-card[data-equipment="WUK370B"] .ed-favorite').click();await waitFor(()=>registry.slots[8].favorite&&!document.querySelector('.ed-favorite').disabled);
 ok(document.querySelectorAll('.ed-favorite-link').length===2&&!document.querySelector('#equipmentFavorites img')&&alerts.length===0,'multiple favorites show safe equipment labels');
 await EquipmentDashboard.refresh();ok(document.querySelectorAll('.ed-favorite-link').length===2,'favorites survive registry reload');
 failSave=true;document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-favorite').click();await waitFor(()=>document.querySelector('.ed-error').textContent.includes('저장 실패'));failSave=false;
 ok(document.querySelectorAll('.ed-favorite-link').length===2&&document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-favorite').getAttribute('aria-pressed')==='true','failed favorite save preserves the list and pressed state');
 var b=document.querySelector('.ed-card[data-equipment="WUK370B"] .ed-default input');b.click();await waitFor(()=>registry.default_equipment==='WUK370B'&&!document.querySelector('.ed-default input').disabled);
 ok(document.querySelectorAll('.ed-default input:checked').length===1,'checking another equipment selects exactly one default');
 failStatus=true;await EquipmentDashboard.refresh();await EquipmentDashboard.open('WUK370B');
 ok(!document.getElementById('view-overview').classList.contains('active')&&document.querySelector('.ed-error').textContent.includes('준비 실패'),'failed full preparation keeps Overview closed and reports the error');
 failStatus=false;await EquipmentDashboard.refresh();
 var originalPersistence=window.OverviewPersistence,releaseSaved,savedAccepted,storedSignal;
 window.OverviewPersistence={load:async function(id,accept,signal){storedSignal=signal;await new Promise(resolve=>releaseSaved=resolve);savedAccepted=accept();},markActive:function(){},hydrate:async function(){},scheduleData:function(){},saveData:async function(){},releaseMemory:function(){},forget:function(){},clear:function(){}};
 var openingSaved=EquipmentDashboard.open('WUK370B');await waitFor(()=>releaseSaved&&overviewEquipment()==='WUK370B');
 ok(!document.getElementById('view-overview').classList.contains('active')&&document.querySelector('.ed-card[data-equipment="WUK370B"] .ed-chamber-status').textContent==='챔버별 상태 조회 중…','Overview stays closed and chamber loading is shown while the saved view is preparing');
 await EquipmentDashboard.open('WUK370B');ok(!storedSignal.aborted&&!document.getElementById('view-overview').classList.contains('active'),'same equipment click cannot open an unfinished view');
 releaseSaved();await openingSaved;ok(savedAccepted===true&&document.getElementById('view-overview').classList.contains('active'),'Overview opens after saved-view preparation completes');window.OverviewPersistence=originalPersistence;await queryAndSelect();
 ok(overviewEquipment()==='WUK370B'&&document.getElementById('view-overview').classList.contains('active'),'Overview tab opens the checked device');
 ok(document.getElementById('overviewEquipmentHeading').textContent.includes('WUK370B'),'Overview heading identifies the device');
 ok(requests.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0].includes('equipment=WUK370B'),'real scatter generation carries selected equipment scope');
 switchView('equipment-dashboard');document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-open').click();await waitFor(()=>overviewEquipment()==='WUK370A');await queryAndSelect();
 ok(registry.default_equipment==='WUK370B'&&overviewEquipment()==='WUK370A','card navigation opens its own device without changing the saved default');
 var prior=paints;document.querySelectorAll('#chkChambers input')[1].click();await waitFor(()=>paints>prior);ok(requests.filter(u=>u.startsWith('/api/overview?')).slice(-1)[0].includes('equipment=WUK370A'),'automatic card refresh stays scoped to the opened equipment');var beforePlot=plots;document.getElementById('drawScatterBtn').click();await waitFor(()=>plots>beforePlot);
 var savedOverview=OV,savedQuery=OVERVIEW_APPLIED_QUERY,savedChambers=JSON.stringify(CHK_CH),savedRecipes=JSON.stringify(CHK_RC),savedPlots=plots,savedDates=[document.getElementById('startDate').value,document.getElementById('endDate').value],savedRequests=requests.filter(u=>u.startsWith('/api/scatter?')||u.startsWith('/api/overview?')).length;
 var retained=document.createElement('div');retained.className='sc-scroll';retained.style.cssText='width:120px;overflow:auto';retained.innerHTML='<div style="width:1000px;height:20px"></div>';document.getElementById('view-overview').appendChild(retained);retained.scrollLeft=180;
 var savedAnalysis=window.FullAnalysis;window.FullAnalysis={init:function(){},hideTooltip:function(){}};
 for(var menu of ['settings','manual','search','detail','full-analysis']){
   switchView(menu);document.querySelector('.gnb [data-view="overview"]').click();await tick();
   ok(overviewEquipment()==='WUK370A'&&OV===savedOverview&&OVERVIEW_APPLIED_QUERY===savedQuery&&JSON.stringify(CHK_CH)===savedChambers&&JSON.stringify(CHK_RC)===savedRecipes,'returning from '+menu+' preserves the last queried equipment, data and filters');
 }
 window.FullAnalysis=savedAnalysis;
 await tick();ok(plots===savedPlots&&requests.filter(u=>u.startsWith('/api/scatter?')||u.startsWith('/api/overview?')).length===savedRequests&&retained.scrollLeft===180&&document.getElementById('startDate').value===savedDates[0]&&document.getElementById('endDate').value===savedDates[1],'menu return keeps graph DOM, scroll and dates without new queries');
 switchView('equipment-dashboard');document.querySelector('.ed-favorite-link[data-equipment="WUK370B"]').click();await waitFor(()=>overviewEquipment()==='WUK370B');await queryAndSelect();
 ok(document.querySelector('.ed-favorite-link[data-equipment="WUK370B"]').getAttribute('aria-current')==='page'&&requests.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0].includes('equipment=WUK370B'),'favorite navigation opens its own scoped Overview and marks the current equipment');
 switchView('equipment-dashboard');document.querySelector('.ed-card[data-equipment="WUK370B"] .ed-favorite').click();await waitFor(()=>!registry.slots[8].favorite&&!document.querySelector('.ed-favorite').disabled);
 ok(!document.querySelector('.ed-favorite-link[data-equipment="WUK370B"]')&&registry.default_equipment==='WUK370B','unfavoriting removes only the shortcut and leaves the default unchanged');
 await EquipmentDashboard.openDefault();ok(overviewEquipment()==='WUK370B','Overview navigation returns to the checked default');
 switchView('equipment-dashboard');failSave=true;document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-default input').click();await waitFor(()=>document.querySelector('.ed-error').textContent.includes('저장 실패'));failSave=false;
 ok(registry.default_equipment==='WUK370B'&&document.querySelector('.ed-card[data-equipment="WUK370B"] input').checked,'failed default save preserves the persisted selection');
 await EquipmentDashboard.refresh();ok(document.querySelectorAll('.ed-card[data-equipment]').length===2,'refresh preserves registrations');
 var releaseSlow;slowStatus=new Promise(resolve=>releaseSlow=resolve);
 var fastCard=document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-chamber small');fastCard.textContent='waiting';
 var refreshDone=false,delayedRefresh=EquipmentDashboard.refresh({startup:Promise.resolve('WUK370A')}).then(()=>refreshDone=true);await waitFor(()=>fastCard.textContent==='1 / 10');
 ok(fastCard.textContent==='1 / 10','fast equipment paints before slow equipment status completes');
 ok(!refreshDone,'startup preparation waits for all full Overview responses');releaseSlow();await delayedRefresh;await waitFor(()=>document.querySelector('.ed-card[data-equipment="WUK370B"] .ed-chamber small').textContent==='2 / 20');slowStatus=null;
 ok(requests.some(u=>u.startsWith('/api/overview?range=1h&scale=day&score_model=integrated&equipment='))&&!requests.some(u=>u.startsWith('/api/chamber-status?')),'dashboard prepares full Overview history and scores before entry');

 document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-chamber[data-chamber="dsv3"]').click();await waitFor(()=>overviewEquipment()==='WUK370A');await queryAndSelect('dsv3');
 ok(Object.keys(CHK_CH).filter(c=>CHK_CH[c]).join()==='dsv3','chamber tile opens the corresponding equipment and chamber');
 switchView('equipment-dashboard');failSave=true;document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-delete').click();await waitFor(()=>document.querySelector('.ed-error').textContent.includes('저장 실패'));failSave=false;
 ok(document.querySelectorAll('.ed-card[data-equipment]').length===2,'failed deletion retains registered cards and displays an error');
 document.querySelector('.ed-card[data-equipment="WUK370A"] .ed-delete').click();await waitFor(()=>document.querySelectorAll('.ed-empty').length===8&&!document.querySelector('.ed-delete').disabled);
 ok(!OV&&!OVERVIEW_QUERY_READY,'deleting the currently viewed equipment invalidates its old Overview');
 ok(document.querySelectorAll('.ed-favorite-link').length===0&&document.querySelector('.ed-favorites-empty'),'deleting a favorite removes its shortcut and restores the empty hint');
 ok(registry.default_equipment==='WUK370B'&&document.querySelectorAll('.ed-card').length===9,'deletion preserves other equipment and total slot count');
 await EquipmentDashboard.openDefault();await queryAndSelect();ok(overviewEquipment()==='WUK370B'&&OVERVIEW_QUERY_READY,'remaining default equipment can still be opened');
 switchView('equipment-dashboard');document.querySelector('.ed-delete').click();await waitFor(()=>document.querySelectorAll('.ed-empty').length===9);
 ok(registry.default_equipment===''&&document.querySelectorAll('.ed-delete').length===0,'last deletion restores nine empty slots and clears default equipment');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks})});
 function hostHasImage(){return !!document.querySelector('#view-equipment-dashboard img');}
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,requests:requests})}));
'''
navigation = s[s.index('function closeWaferModal(){'):s.index('// ===================== 학습 탭')]
overview_link = re.search(r'<button type="button" data-view="overview"[^>]*>[\s\S]*?</button>', s).group()
html = ('<!doctype html><meta charset="utf-8"><style>'+styles+css+'</style>'
        +'<nav class="gnb"><div id="equipmentFavoritesPanel"><div class="opt-nav-group">즐겨찾기</div><div id="equipmentFavorites"></div></div>'+overview_link+'</nav>'
        +'<div id="view-settings" class="view"></div><div id="view-manual" class="view"></div><div id="view-search" class="view"></div><div id="view-detail" class="view"></div><div id="view-full-analysis" class="view"></div>'
        +'<div id="view-equipment-dashboard" class="view active"></div><div id="view-overview" class="view">'
        +'<div id="overviewEquipmentHeading"></div>'+markup+'</div><script>'+setup+js+extra+navigation+dashboard+checks+'</script>')
result = {}
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(html.encode())
    def do_POST(self):
        result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))));self.send_response(200);self.end_headers()
server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='equipment-ui-') as profile:
    with open(Path(profile)/'browser.log','w') as log:
        proc=subprocess.Popen([args.firefox,'--headless','--no-remote','--profile',profile,'http://127.0.0.1:'+str(server.server_port)],stdout=log,stderr=log)
        try:
            for _ in range(160):
                if result:break
                time.sleep(.25)
        finally:proc.terminate();proc.wait(timeout=10)
print(json.dumps(result,ensure_ascii=False));server.shutdown()
if not result.get('ok'):raise SystemExit(1)
