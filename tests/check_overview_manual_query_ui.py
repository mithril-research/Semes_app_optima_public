"""Date edits apply filters immediately; scatter generation requires the draw button."""
import argparse,json,re,subprocess,tempfile,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
parser=argparse.ArgumentParser();parser.add_argument('--firefox',required=True);args=parser.parse_args()
s=Path('src/app/static/index.html').read_text()
js=s[s.index('var OVERVIEW_SCORE_ABORT='):s.index('function overviewScoreStatus(')]
js=s[s.index('function renderChamberGrid('):s.index('var OVERVIEW_SCORE_ABORT=')]+js
js+=s[s.index('var CHK_CH={}'):s.index('// ── 다시검사 필터:')]
js+=s[s.index('async function refreshHourCard(){'):s.index('setInterval(refreshHourCard,')]
js+=s[s.index("document.getElementById('drawScatterBtn').addEventListener("):s.index('function clockOf(')]
js+=s[s.index('function clockOf('):s.index('// ===== 챔버 실시간 상태 =====')]
js+=s[s.index("document.getElementById('scaleSeg').addEventListener("):s.index('// ★ 산점도 생성:')]
js+=s[s.index('function bucketWindow('):s.index('var SC_RULE=null;')]
js+=s[s.index('function scatterChamberLegend('):s.index('function mountScatterModes(')]
markup='<div id="overviewSelectionOptions" hidden><div id="chkChambers"></div><div id="chkRecipes"></div><button id="drawScatterBtn" disabled>전체 산점도 생성</button><button id="allScatterBtn"></button></div><div id="status"></div><div id="chamberGrid"></div><div id="overviewSummaryTitle"></div><div id="overviewSummaryCards"></div><div id="overviewLaneResults"><div id="laneNames"></div><div id="laneScroll"><div id="timeaxis"></div><div id="lanes"></div></div></div><div id="overviewLaneLegend"></div><div id="drill"><div id="drillTitle"></div><div id="drillStats"></div><div id="drillTrendChart"></div></div>'
markup+=re.search(r'<select id="overviewScoreModel"[\s\S]*?</select>',s).group(0)
controls=s[s.index('<div class="controls">'):s.index('<div class="panel">\n  <h2>챔버별 불량률 추이')]
markup+=controls+'<div id="rangeSeg"></div>'
styles=s[s.index('<style>')+len('<style>'):s.index('</style>')]

setup=r'''
var checks=0,calls=[],paints=0,plots=0,alerts=[],OV=null,curRange='7d',curScale='day',curRecipe='all',monthStartMode='default',monthStartDay=1,customStart=null,customEnd=null,SC_SENSOR_VIEW_STATE=null;
var rangeConf={'7d':{label:'최근 7일'}},catalog=['A'],releaseOverview=null,holdOverview=false,releaseScatter=null,holdScatter=false,failOverview=false,failScatter=false,holdOptions=false,releaseOptions=null,failOptions=false,optionChambers=['dsv1','dsv2'];
function ok(v,msg){checks++;if(!v)throw Error(msg);}function alert(msg){alerts.push(msg);}
function esc(v){return String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');}function chamberColor(){return '#2563eb';}
function monthStartQuery(){return '&month_start_day='+(monthStartMode==='custom'?monthStartDay:1);}function toLocalISO(d){return d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0')+'T'+String(d.getHours()).padStart(2,'0')+':'+String(d.getMinutes()).padStart(2,'0')+':'+String(d.getSeconds()).padStart(2,'0');}
function overviewScoreStatus(s){document.getElementById('status').textContent=s;}
function color(){return '#ddd';}function closeDrill(){OVERVIEW_DRILL_SEQ++;document.getElementById('drill').classList.remove('open');window._lastDrill=null;}
function applyScaleAvailability(){}function setTxt(){}function renderChamberGrid(){paints++;}
function drawScatter(box,data,opts){box._opts=opts;plots++;box.innerHTML='<div class="sc-legend">'+scatterChamberLegend(box,data)+'</div><div class="sc-scroll">plot '+data.points.length+'</div>';bindScatterChamberLegend(box);}
function dispFirstOn(){return true;}
async function paintOverview(d,qs,id){if(id!==window._overviewSelectionSeq)return;renderChecks(d.recipes||[]);paints++;OV=d;overviewResultsVisible(true);renderChamberGrid(d.hour_chambers||[]);overviewResultsStale(false);window._overviewPaintedQuery=qs;renderEmptyOverviewLanes();(d.lanes||[]).filter(l=>CHK_CH[l.chamber]).forEach(l=>{var lane=document.querySelector('#lanes [data-chamber='+l.chamber+']');lane.classList.remove('overview-empty-lane');lane.textContent='';(l.cells||[]).forEach((c,i)=>{var b=document.createElement('button');b.className='wtbucket';b.textContent=l.chamber+' '+c.bad+'/'+c.total;b.dataset.chamber=l.chamber;b.dataset.index=i;b.onclick=()=>openDrill(l.chamber,d.buckets[i],c,b,i);lane.appendChild(b);});});}
var nativeFetch=window.fetch;
window.fetch=async function(url,opts){calls.push(String(url));
 if(url.startsWith('/api/overview/options')){var metadata={model_id:'m',recipes:catalog.slice(),chambers:optionChambers.slice()};if(holdOptions){holdOptions=false;await new Promise(r=>releaseOptions=r);}return {ok:!failOptions,json:async()=>metadata};}
 if(url.startsWith('/api/overview?')){var params=new URL(url,location.href).searchParams;if(failOverview)return {ok:false};if(holdOverview)await new Promise(r=>releaseOverview=r);var start=params.get('start')||'2026-11-18T00:00:00',end=params.get('end')||'2026-11-19T23:59:59',mid=toLocalISO(new Date(new Date(start).getTime()+86400000)),chambers=params.get('chambers')?params.get('chambers').split(','):optionChambers.slice();if(params.get('partition_chamber'))chambers=chambers.filter(c=>c===params.get('partition_chamber'));return {ok:true,json:async()=>({bounds:[start,mid,toLocalISO(new Date(new Date(end).getTime()+1000))],buckets:['첫째 날','나머지 기간'],recipes:catalog.slice(),lanes:chambers.filter(ch=>ch!=='__NONE__').map(ch=>({chamber:ch,cells:[{total:2,bad:1,crit:1,caution:0,warn:0},{total:1,bad:0,crit:0,caution:0,warn:0}]})),hour:{total:1},hour_chambers:[{chamber:'dsv1',total:1,ng:1,score_model:'integrated',level:'defect'}]})};}
 if(url.startsWith('/api/scatter?')){if(failScatter)return {ok:false};if(holdScatter)await new Promise(r=>releaseScatter=r);return {ok:true,json:async()=>({model_id:'m',points:(new URL(url,location.href).searchParams.get('chambers')||Object.keys(CHK_CH).join(',')).split(',').filter(ch=>ch!=='__NONE__').map(ch=>({wafer_id:'w-'+ch,chamber:ch}))})};}
 throw Error('unexpected API '+url);
};
function heavy(){return calls.filter(u=>u.startsWith('/api/overview?')||u.startsWith('/api/scatter?')).length;}
function visible(){return !document.getElementById('overviewSummaryCards').hidden;}
function tick(){return new Promise(r=>setTimeout(r,30));}
async function waitFor(fn){for(var i=0;i<100;i++){if(fn())return;await tick();}throw Error('timeout '+fn);}
'''
checks=r'''
(async function(){
 var grid=document.getElementById('chamberGrid'),tiles=Array.from(grid.children);
 await render();ok(calls.length===0&&tiles.length===6&&!grid.hidden,'startup shows six empty chamber cards without querying options or scores');
 ok(document.getElementById('overviewSelectionOptions').hidden&&document.getElementById('drawScatterBtn').disabled,'options and whole scatter stay unavailable until a date query');
 ok(!document.getElementById('overviewLaneResults').hidden&&Array.from(document.querySelectorAll('#laneNames [data-chamber]')).map(n=>n.textContent).join()==='DSV1,DSV2,DSV3,DSV4,DSV5,DSV6'&&document.querySelectorAll('#lanes .overview-empty-lane').length===6,'six ordered blank defect-card rows are visible before lookup');
 ok(document.querySelectorAll('#lanes .overview-empty-bucket').length===42&&Array.from(document.querySelectorAll('#lanes .overview-empty-bucket')).every(b=>!b.onclick&&!b.textContent),'initial blank chamber rows consist of separate empty boxes without scores or click actions');
 function dates(from,to){document.getElementById('startDate').value=from;document.getElementById('endDate').value=to;document.getElementById('startDate').dispatchEvent(new Event('change'));document.getElementById('endDate').dispatchEvent(new Event('change'));}
 function select(ch,rc){var chamber=document.querySelector('#chkChambers input[data-k="'+ch+'"]'),recipe=document.querySelector('#chkRecipes input[data-k="'+rc+'"]');if(!chamber.checked)chamber.click();if(!recipe.checked)recipe.click();}
 dates('2026-11-01','2026-11-19');await tick();ok(calls.length===0,'editing dates alone never queries');
 // Reproduce an older persisted screen whose checkboxes were automatically all selected.
 CHK_CH={dsv1:true,dsv2:true};CHK_RC={A:true};OVERVIEW_OPTIONS_READY=true;renderChecks();
 ok(!OVERVIEW_OPTION_CHOICES.get(overviewEquipment()).explicit,'restored checked controls do not count as explicit user choices');
 await queryOverviewPeriod();
 var meta=new URL(calls[0],location.href).searchParams;
 ok(meta.get('range')==='custom'&&meta.get('start')==='2026-11-01T00:00:00'&&meta.get('end')==='2026-11-19T23:59:59','date query preserves the exact full-day boundaries');
 ok(calls.length===1&&heavy()===0&&plots===0,'date query loads only metadata, no card aggregation or scatter');
 ok(!document.getElementById('overviewSelectionOptions').hidden&&Object.keys(CHK_CH).join()==='dsv1,dsv2'&&Object.keys(CHK_RC).join()==='A','only the returned period chambers and recipes are offered');
 ok(!Object.values(CHK_CH).some(Boolean)&&!Object.values(CHK_RC).some(Boolean)&&Array.from(document.querySelectorAll('#chkChambers input,#chkRecipes input')).every(c=>!c.checked),'first period leaves all chambers and recipes explicitly unselected');
 document.querySelector('#chkChambers input[data-k=dsv1]').click();renderChecks();ok(CHK_CH.dsv1&&!CHK_CH.dsv2,'rendering existing options preserves manual chamber selection and exclusion');await new Promise(r=>setTimeout(r,240));ok(heavy()===0,'a chamber alone waits for the required recipe selection');
 holdOverview=true;releaseOverview=null;document.querySelector('#chkRecipes input').click();await waitFor(()=>releaseOverview);
 ok(!grid.hidden&&tiles.every(t=>t.isConnected&&t.dataset.pending==='true'),'empty chamber cards remain during the first card query');
 holdOverview=false;releaseOverview();await waitFor(()=>OVERVIEW_QUERY_READY&&OV&&paints>0);
 ok(heavy()===1&&plots===0&&!document.getElementById('drill').classList.contains('open'),'selecting options automatically loads defect cards without a scatter');
 ok(tiles.every(t=>t.isConnected&&t.dataset.pending==='false')&&document.querySelector('#chamberGrid .chstate').textContent==='이상','query results update the existing chamber cards');
 ok(document.querySelectorAll('.wtbucket').length===2&&!document.getElementById('drawScatterBtn').disabled,'queried chamber-period defect cards enable whole scatter');
 ok(document.querySelectorAll('#lanes .overview-chamber-lane').length===6&&document.querySelectorAll('#lanes .overview-empty-lane').length===5,'one selected chamber fills its row while the five other chamber rows remain blank');
 document.querySelector('.wtbucket').click();await waitFor(()=>plots===1);
 var cardQuery=new URL(calls.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0],location.href).searchParams;
 ok(cardQuery.get('chamber')==='dsv1'&&cardQuery.get('start')===OV.bounds[0]&&cardQuery.get('end')===OV.bounds[1],'card click generates only its chamber and bucket scatter');
 document.getElementById('drawScatterBtn').click();await waitFor(()=>plots===2);
 var wholeQuery=new URL(calls.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0],location.href).searchParams;
 ok(wholeQuery.get('chamber')==='all'&&wholeQuery.get('chambers')==='dsv1'&&wholeQuery.get('start')===OV.bounds[0]&&wholeQuery.get('end')===OV.bounds[2],'whole scatter includes the entire queried card range and selected chambers');
 var previousPlots=plots,previousCards=paints;document.querySelector('#chkChambers input[data-k=dsv2]').click();await waitFor(()=>document.querySelectorAll('.wtbucket').length===4);
 ok(plots===previousPlots&&!document.getElementById('drill').classList.contains('open')&&document.querySelectorAll('.wtbucket').length===4,'option changes refresh only cards and close the previous scatter');
 document.getElementById('drawScatterBtn').click();await waitFor(()=>plots>previousPlots);
 ok(new URL(calls.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0],location.href).searchParams.get('chambers')==='','whole scatter includes all selected period chambers');
 document.getElementById('allScatterBtn').click();await waitFor(()=>!OVERVIEW_QUERY_READY&&!OV);
 ok(document.querySelectorAll('#lanes .overview-empty-lane').length===6&&document.getElementById('drawScatterBtn').disabled&&!document.getElementById('drill').classList.contains('open'),'unselecting all clears cards and scatter');
 previousCards=paints;document.getElementById('allScatterBtn').click();await waitFor(()=>paints>previousCards&&OVERVIEW_QUERY_READY);
 ok(OVERVIEW_AUTO_ENABLED&&document.querySelectorAll('.wtbucket').length===4,'selecting options again automatically restores cards');
 var before=heavy();dates('2026-12-01','2026-11-01');await queryOverviewPeriod();ok(heavy()===before&&alerts.length===1,'invalid period never starts a query');
 dates('2026-11-20','2026-11-25');optionChambers=['dsv3'];catalog=['C'];await queryOverviewPeriod();
 ok(Object.keys(CHK_CH).join()==='dsv3'&&Object.keys(CHK_RC).join()==='C'&&!OV&&!OVERVIEW_QUERY_READY,'new date query replaces previous period options and cards');
 previousCards=paints;select('dsv3','C');await waitFor(()=>paints>previousCards&&OVERVIEW_QUERY_READY);
 ok(!calls.filter(u=>u.startsWith('/api/scatter?')).slice(-1)[0].includes('chamber=dsv3'),'newly selected period still does not create a scatter implicitly');
 // An older metadata request cannot overwrite a more recent period.
 dates('2026-10-01','2026-10-02');optionChambers=['dsv1'];catalog=['OLD'];holdOptions=true;releaseOptions=null;
 var older=queryOverviewPeriod();await waitFor(()=>releaseOptions);
 dates('2026-11-21','2026-11-22');optionChambers=['dsv4'];catalog=['NEW'];await queryOverviewPeriod();releaseOptions();await older;
 ok(Object.keys(CHK_CH).join()==='dsv4'&&Object.keys(CHK_RC).join()==='NEW','late metadata is discarded after a period change');
 // A pending card scatter cannot return after option deselection.
 previousCards=paints;select('dsv4','NEW');await waitFor(()=>paints>previousCards&&OVERVIEW_QUERY_READY);
 previousPlots=plots;holdScatter=true;releaseScatter=null;document.querySelector('.wtbucket').click();await waitFor(()=>releaseScatter);
 document.getElementById('allScatterBtn').click();holdScatter=false;releaseScatter();await new Promise(r=>setTimeout(r,250));
 ok(plots===previousPlots&&!document.getElementById('drill').classList.contains('open'),'late card scatter does not reopen after options changed');
 dates('2026-11-23','2026-11-24');optionChambers=[];catalog=[];await queryOverviewPeriod();
 ok(!Object.keys(CHK_CH).length&&!Object.keys(CHK_RC).length&&!OV&&document.getElementById('drawScatterBtn').disabled&&document.getElementById('status').textContent.includes('데이터가 없습니다'),'empty periods offer no stale options or cards');
 // Period lookups preserve both checked and unchecked options, even after an empty period.
 dates('2026-09-01','2026-09-02');optionChambers=['dsv1','dsv2'];catalog=['A','B'];await queryOverviewPeriod();
 if(CHK_CH.dsv2)document.querySelector('#chkChambers input[data-k=dsv2]').click();
 if(!CHK_CH.dsv1)document.querySelector('#chkChambers input[data-k=dsv1]').click();
 if(!CHK_RC.A)document.querySelector('#chkRecipes input[data-k=A]').click();
 await waitFor(()=>OVERVIEW_QUERY_READY&&OV);
 previousCards=paints;dates('2026-09-03','2026-09-04');await queryOverviewPeriod();
 ok(CHK_CH.dsv1&&!CHK_CH.dsv2&&CHK_RC.A&&!CHK_RC.B,'new period keeps selected and excluded chambers and recipes');
 ok(!document.getElementById('status').textContent.includes('선택하세요'),'retained valid selection is not accompanied by a prompt to select options');
 await waitFor(()=>OVERVIEW_QUERY_READY&&paints>previousCards);
 var keptQuery=new URL(calls.filter(u=>u.startsWith('/api/overview?')).slice(-1)[0],location.href).searchParams;
 ok(keptQuery.get('chambers')==='dsv1'&&keptQuery.get('recipes')==='A','kept choices automatically refresh only the newly requested period cards');
 dates('2026-09-05','2026-09-06');optionChambers=[];catalog=[];await queryOverviewPeriod();
 dates('2026-09-07','2026-09-08');optionChambers=['dsv1','dsv2'];catalog=['A','B'];await queryOverviewPeriod();
 ok(CHK_CH.dsv1&&!CHK_CH.dsv2&&CHK_RC.A&&!CHK_RC.B,'an unavailable period does not forget earlier choices');
 await waitFor(()=>OVERVIEW_QUERY_READY&&OV);
 window.EquipmentDashboard={equipment:function(){return 'OTHER_EQUIPMENT';}};
 dates('2026-09-09','2026-09-10');await queryOverviewPeriod();
 ok(!CHK_CH.dsv1&&!CHK_CH.dsv2&&!CHK_RC.A&&!CHK_RC.B,'another equipment also starts with no selected options');
 delete window.EquipmentDashboard;
 dates('2026-09-11','2026-09-12');await queryOverviewPeriod();
 ok(CHK_CH.dsv1&&!CHK_CH.dsv2&&CHK_RC.A&&!CHK_RC.B,'returning equipment reuses only its own remembered choices');
 await waitFor(()=>OVERVIEW_QUERY_READY&&OV);
 failOptions=true;dates('2026-11-01','2026-11-02');await queryOverviewPeriod();failOptions=false;
 ok(!OVERVIEW_OPTIONS_READY&&document.getElementById('status').textContent.includes('실패'),'metadata failures leave selection unavailable with a visible error');
 ok(tiles.every(t=>t.isConnected)&&grid.children.length===6,'chamber card shells remain stable throughout the workflow');
 await nativeFetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks,heavy_requests:heavy()})});
})().catch(e=>nativeFetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack,calls:calls})}));
'''
html='<!doctype html><meta charset="utf-8"><style>'+styles+'</style><div id="view-overview" class="view active">'+markup+'</div>'+'<script>'+setup+js+checks+'</script>'
result={}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):
  self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(html.encode())
 def do_POST(self):
  result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))));self.send_response(200);self.end_headers()
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='overview-manual-') as profile:
 with open(Path(profile)/'browser.log','w') as log:
  proc=subprocess.Popen([args.firefox,'--headless','--no-remote','--profile',profile,'http://127.0.0.1:'+str(server.server_port)],stdout=log,stderr=log)
  try:
   for _ in range(160):
    if result:break
    time.sleep(.25)
  finally:proc.terminate();proc.wait(timeout=10)
print(json.dumps(result,ensure_ascii=False));server.shutdown()
if not result.get('ok'):raise SystemExit(1)
