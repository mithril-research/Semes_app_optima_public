"""Fixture-only browser test: --firefox /path/to/firefox (no production data)."""
import argparse
import json,subprocess,tempfile,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
parser=argparse.ArgumentParser()
parser.add_argument('--firefox',required=True)
args=parser.parse_args()
s=(Path(__file__).resolve().parents[1]/'src/app/static/index.html').read_text()
import re
scripts=re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',s)
js='var checks=0;function ok(v,m){checks++;if(!v)throw Error(m);}function flr2(x){return Math.floor(x*100)/100;}'
js+=re.search(r'^const esc = .+;$',s,re.M).group(0)
js+='new Function('+json.dumps('\n'.join(scripts))+');'
js+=s[s.index("var INTEGRATED_SCORE_MODE="):s.index("var SC_SENSOR_VIEW_STATE=")]
js+=s[s.index("function causeCandidates("):s.index("var _scUID=")]
js+=s[s.index('function stepGuides('):s.index('// 센서 그래프 뷰',s.index('function stepGuides('))]
js+=s[s.index('var DETAIL_SCORE_SEQ=0;'):s.index('// 센서별 이상점수 바 뷰',s.index('var DETAIL_SCORE_SEQ=0;'))]
js+=s[s.index('function renderChamberGrid('):s.index('var OVERVIEW_SCORE_ABORT=')]
js+=s[s.index('function overviewScoreModel()'):s.index('async function inspectionRequest(')]
js+='var cardModelMarkup='+json.dumps(re.search(r'<select id="overviewScoreModel"[\s\S]*?</select>',s).group(0))+';'
setup=r'''
function normalizedFixture(c,value){c.scaling_applied=true;c.normalized_ratio_infinite=c.ratio_infinite===true;c.normalized_ratio=c.normalized_ratio_infinite?null:(value===undefined?c.ratio:value);if(c.raw_ratio==null)c.raw_ratio=c.ratio;return c;}
(async function(){
 ok(esc(0)==='0'&&esc(3)==='3'&&esc(2.5)==='2.5','real HTML escaping supports numeric step IDs, zero and scores');
 ok(esc(null)===''&&esc(undefined)===''&&esc(false)==='false','HTML escaping preserves false and handles missing values');
 ok(esc('<sensor & "value">')==='&lt;sensor &amp; &quot;value&quot;&gt;','real escaping still protects HTML text and attributes');

 // Contradictory diagnostic values must not change the recorded model decision.
 var decisionHost=document.createElement('div');document.body.appendChild(decisionHost);
 function tcnFixture(ratio){return {available:true,contribution_available:true,inspection_ratio:ratio,inspection_score:ratio*10,inspection_threshold:10,total_ratio:ratio,sensors:[{index:0,sensor:'A',ratio:ratio*.6,score:ratio*.6,diagnostic_ratio:9},{index:1,sensor:'B',ratio:ratio*.4,score:ratio*.4,diagnostic_ratio:.1}]};}
 renderTcnContributions(decisionHost,'/unused',tcnFixture(.8),{});
 ok(decisionHost.textContent.includes('TCN 정상')&&!decisionHost.querySelector('[data-candidate="true"]'),'normal TCN ignores diagnostic ratio nine');
 ok(!decisionHost.innerHTML.includes('정상 상한(1.0)')&&!decisionHost.title.includes('3.5'),'contribution chart has no independent sensor cutoff or sigma help');
 renderTcnContributions(decisionHost,'/unused',tcnFixture(1.2),{});
 ok(decisionHost.textContent.includes('TCN 불량')&&decisionHost.querySelectorAll('[data-candidate="true"]').length===2,'abnormal TCN highlights contributions even when each is below one');
 var unavailableFixture={available:true,contribution_available:false,inspection_ratio:.8,total_ratio:.8,contribution_note:'강제 점수는 분해 불가',sensors:[{index:0,sensor:'A',ratio:9}]};renderTcnContributions(decisionHost,'/unused',unavailableFixture,{});
 ok(decisionHost.textContent.includes('강제 점수는 분해 불가')&&!decisionHost.querySelector('[data-candidate="true"]'),'old or forced score has an explicit reason without fabricated contribution');
 ['process_step','process_stage'].forEach(function(unit){
   var rows=[{step:1,stage:'supply',actual:12,median:10,q25:9,q75:11,robust_deviation:9,contribution:.3},{step:2,stage:'wait',actual:9,median:10,q25:9,q75:11,robust_deviation:.2,contribution:-.1}];
   renderStepTimeOverview(decisionHost,rows,{analysisUnit:unit,ratio:.8});ok(!decisionHost.querySelector('.step-time-anomaly'),'normal '+unit+' ignores high robust deviation');
   rows[0].robust_deviation=.1;renderStepTimeOverview(decisionHost,rows,{analysisUnit:unit,ratio:1.2});ok(decisionHost.querySelectorAll('.step-time-anomaly').length===1&&decisionHost.textContent.includes('기여 +0.3'),'abnormal '+unit+' uses positive IF contribution even with all deviations below one');
   rows.forEach(r=>delete r.contribution);renderStepTimeOverview(decisionHost,rows,{analysisUnit:unit,ratio:1.2});ok(!decisionHost.querySelector('.step-time-anomaly')&&decisionHost.textContent.includes('확인할 수 없습니다'),'missing IF attribution is explicit for '+unit);
 });
 var cyRows=[{step:1,sensor:'c1',ratio:9,raw:[1,2],golden:[1,1]},{step:2,sensor:'c2',ratio:.1,raw:[1,2],golden:[1,1]}];
 function cyFixture(score,diagnostic){cyRows.forEach(r=>r.ratio=diagnostic);return {available:true,scaling_applied:true,normalized_ratio:score,ratio:score,feature_names:['c1','c2'],step_sensor_details:cyRows,channel_contributions:[{sensor:'c1',step:1,component:'shape',raw_ratio:score,normalized_ratio:score},{sensor:'c2',step:2,component:'offset',raw_ratio:score*.5,normalized_ratio:score*.5}]};}
 renderCylinderChannels(decisionHost,cyRows,cyFixture(.8,9));ok(!decisionHost.textContent.includes('9.00')&&decisionHost.textContent.includes('0.80')&&decisionHost.textContent.includes('스텝 1 · Shape'),'normal cylinder decision bars use global threshold and keep peak step/component');
 renderCylinderChannels(decisionHost,cyRows,cyFixture(1.2,.1));ok(decisionHost.textContent.includes('1.20'),'abnormal cylinder score stays abnormal with low cell diagnostics');
 var consistent=integratedPoint({score_components:{tcn:normalizedFixture({available:true,ratio:.8}),step_time:normalizedFixture({available:true,ratio:1.2}),cylinder:cyFixture(.8,9)}},false);ok(consistent.ratio===1.2&&consistent._integrated.source_model==='step_time','integrated winner follows the actual abnormal model, not detail diagnostic maxima');
 decisionHost.remove();
 // Real theme CSS: already-rendered sensor names must stay readable after switching.
 var themeHost=document.createElement('div');document.body.appendChild(themeHost);
 renderSensorBars(themeHost,'',[{index:0,sensor:'Temperature sensor',score:.5},{index:1,sensor:'Cylinder sensor',score:1.2}],{appScore:true});
 function luminance(color){var channels=color.match(/[\d.]+/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:Math.pow((v+.055)/1.055,2.4);});return channels[0]*.2126+channels[1]*.7152+channels[2]*.0722;}
 ['dark','light','dark'].forEach(theme=>{
   document.documentElement.dataset.theme=theme;
   themeHost.querySelectorAll('button').forEach(button=>{var label=button.querySelector('span'),foreground=luminance(getComputedStyle(label).color),background=luminance(getComputedStyle(button).backgroundColor);ok((Math.max(foreground,background)+.05)/(Math.min(foreground,background)+.05)>=4.5,'sensor label contrast remains readable in '+theme);});
   var probe=document.createElement('div');probe.style.background='var(--panel)';document.body.appendChild(probe);ok(getComputedStyle(themeHost.querySelector('button')).backgroundColor===getComputedStyle(probe).backgroundColor,'sensor score card follows '+theme+' panel background');probe.remove();
 });
 ok(themeHost.textContent.includes('Temperature sensor')&&themeHost.textContent.includes('Cylinder sensor'),'theme switching preserves sensor names');themeHost.remove();delete document.documentElement.dataset.theme;
 var modelControl=document.createElement('div');modelControl.innerHTML=cardModelMarkup;document.body.appendChild(modelControl);
 ok(overviewScoreModel()==='integrated'&&Array.from(modelControl.querySelectorAll('option')).map(o=>o.value).join()==='integrated,tcn,cylinder,step_time','card selector defaults to integrated and exposes exactly four models');
 ['integrated','tcn','cylinder','step_time'].forEach(mode=>{modelControl.querySelector('select').value=mode;ok(overviewScoreModel()===mode,'card selector chooses '+mode);});modelControl.remove();
 var grid=document.createElement('div');grid.id='chamberGrid';document.body.appendChild(grid);
 renderChamberGrid([{chamber:'dsv1',score_model:'integrated',total:10,ng:3,crit:1,warn:2,level:'defect'}]);
 ok(grid.textContent.includes('3 / 10 불량')&&grid.textContent.includes('30%'),'chamber cards count all integrated NG wafers rather than severe TCN grades');
 renderChamberGrid([{chamber:'dsv1',score_model:'tcn',total:10,ng:2,crit:0,level:'warn3'}]);ok(grid.textContent.includes('2 / 10 불량'),'TCN card also uses its selected-model threshold one');grid.remove();
 var infinite={available:true,ratio:null,ratio_infinite:true,threshold_zero_exceeded:true,step_sensor_details:[{step:1,sensor:'C1',label:'C1',ratio:null,ratio_infinite:true,ratios:{shape:null}}]};
 normalizedFixture(infinite);
 var infPoint=integratedPoint({ratio:999,score_components:{cylinder:infinite}},false);
 ok(infPoint.ratio===Infinity&&infPoint.verdict==='NG','zero threshold wins');
 ok(!infPoint._integrated.missing_models.cylinder,'infinite cylinder available');
 ok(integratedTooltip(infPoint).includes('임계값 0 초과'),'infinite tooltip');
 var infHost=document.createElement('div');document.body.appendChild(infHost);
 renderSensorBars(infHost,'',auxiliarySensorItems({cylinder:infinite}),{appScore:true});
 ok(infHost.textContent.includes('∞'),'infinite bar text');
 ok(infHost.querySelector('button').innerHTML.includes('width:100%'),'infinite bar capped');
 var savedInf=integratedPoint({ratio:2,score_components:{cylinder:infinite,integrated:{ratio:null,ratio_infinite:true,stored_result:true,source_model:'cylinder'}}},false);
 ok(savedInf.ratio===Infinity,'saved infinite restored');
 var p={ratio:.99,ratio_x:.99999,score_components:{step_time:{available:true,ratio:1.12},cylinder:{available:false,reason:'DSV2 모델 없음'}}};
 normalizedFixture(p.score_components.step_time);p.score_components.tcn=normalizedFixture({available:true,ratio:.99999});
 var merged=integratedPoint(p,false,{warn:1.05,crit:1.2});
 ok(merged.ratio===1.12&&merged.band==='warn','max and existing bands');
 ok(merged._integrated.source_model==='step_time','winner tracked');
 ok(p.ratio===.99,'TCN fields unmodified');
 ok(integratedPoint(Object.assign({},p,{ratio:1.25}),true).ratio===1.12,'selected display value cannot override calibrated model score');
 ok(integratedTooltip(merged).includes('DSV2 모델 없음'),'missing model tooltip');
 ok(auxiliaryMissingText({step_time:'long model error',cylinder:'DSV2 model absent'})==='미적용: 스텝시간, 실린더','short model status');
 ok(auxiliaryMissingDetail({step_time:'long model error'}).includes('long model error'),'full reason retained for tooltip');
 ok(auxiliaryMissingText({})==='','no missing status when all available');
 var medianScaled={available:true,raw_ratio:.3,ratio:.3,normalized_ratio:.5,scaling_applied:true,scaling_version:2};
 var medianPoint=integratedPoint({ratio:.3,score_components:{cylinder:medianScaled}},false);
 ok(medianPoint.ratio===.5&&medianPoint.verdict==='OK','piecewise median normalized ratio drives integrated display');
 ok(modelScoreTooltip(medianScaled).includes('정규화 점수: '+scoreText(.5))&&modelScoreTooltip(medianScaled).includes('원래 비율: '+scoreText(.3)),'median tooltip preserves normalized and raw ratios separately');
 var aboveMedian=Object.assign({},medianScaled,{raw_ratio:1.7,normalized_ratio:1.5});
 ok(integratedPoint({ratio:1.7,score_components:{cylinder:aboveMedian}},false).ratio===1.5,'piecewise ratio above one remains uncapped in score data');
 ok(medianScaled.ratio===.3&&aboveMedian.raw_ratio===1.7,'normalized display keeps original component score fields intact');

 var historical={tcn:{available:true,ratio:.7,stored_result:true},step_time:{available:true,ratio:1.4,stored_result:true,current_model_status:'missing',current_model_reason:'검사 당시 저장 결과 · 현재 보조모델 없음'},cylinder:{available:true,ratio:2.3,stored_result:true,current_model_status:'different',current_model_reason:'검사 당시 저장 점수 · 현재 계산 계약과 다름'},integrated:{ratio:2.31,source_model:'cylinder',stored_result:true}};
 historical.tcn=normalizedFixture(historical.tcn);historical.step_time.normalization_reason=historical.step_time.current_model_reason;historical.cylinder.normalization_reason=historical.cylinder.current_model_reason;
 var historyPoint=integratedPoint({ratio:99,score_components:historical},true);
 ok(historyPoint.ratio===.7&&historical.integrated.ratio===2.31,'normalized display ignores stale saved integrated while preserving original');
 ok(historyPoint._integrated.ratios.tcn===.7,'stored TCN used');
 ok(integratedTooltip(historyPoint).includes('검사 당시')&&integratedTooltip(historyPoint).includes('계산 계약과 다름'),'historical basis and contract mismatch visible');
 var summaries=auxiliarySensorItems(historical);ok(summaries.length===2,'stored summaries visible without current models or detail arrays');
 ok(summaries[0]._tooltip.includes('보조모델 없음'),'model status on group tooltip');
 var summaryHost=document.createElement('div');renderAuxiliaryDetail(summaryHost,summaries[0]);ok(summaryHost.textContent.includes('저장된 상세 자료 없음'),'missing arrays explained without synthesis');
 var components={step_time:{available:true,ratio:1.12,step_details:[{step:3,label:'ProcessStep 3 소요시간',actual:10,median:5,q25:4,q75:6,robust_deviation:5,contribution:.2}]},cylinder:{available:true,ratio:1.23,step_sensor_details:[{step:3,sensor:'d_004_PV',label:'C1 / ProcessStep 3',ratio:3.14,ratios:{shape:3.14},raw:[2,3],golden:[1,1]}]}};
 normalizedFixture(components.step_time);normalizedFixture(components.cylinder);
 var scaledFixture=JSON.parse(JSON.stringify(components));scaledFixture.cylinder.ratio=2.3;scaledFixture.cylinder.raw_ratio=1.78;scaledFixture.cylinder.scaling_applied=true;scaledFixture.cylinder.normalized_ratio=2.3;
 var scaledItem=auxiliarySensorItems(scaledFixture).find(function(item){return item._kind==='cylinder_group';});
 ok(scaledItem.ratio===2.3,'scaled cylinder group score above one retained');
 ok(scaledItem._children[0].ratio===3.14,'cell diagnostic ratio remains unscaled');
 ok(scaledItem._tooltip.includes('정규화 점수: 2.3')&&scaledItem._tooltip.includes('threshold ratio: 1.78'),'scaled and raw scores both in tooltip');
 ok(integratedPoint({ratio:.5,score_components:scaledFixture},false).ratio===2.3,'integrated uses scaled wafer ratio');
 var items=auxiliarySensorItems(components);ok(items.length===2,'auxiliary items share one list');
 var g=document.createElement('div');document.body.appendChild(g);renderSensorBars(g,'/unused',items,{appScore:true});
 ok(g.querySelectorAll('button').length===2,'unified bars');
 ok(g.textContent.includes('1.23'),'group uses cylinder total ratio');ok(!g.textContent.includes('3.14'),'cell scores initially collapsed');
 var stepToggle=g.querySelector('.step-time-group-toggle');
 ok(!g.querySelector('.step-time-overview'),'step list initially collapsed');
 ok(stepToggle.textContent.includes('1.12'),'step group shows total IF ratio');
 stepToggle.click();ok(stepToggle.getAttribute('aria-expanded')==='true','step group expands');
 ok(g.querySelector('.step-time-overview-svg'),'all step durations plotted immediately');
 var toggle=g.querySelector('.cylinder-group-toggle');toggle.click();
 ok(toggle.getAttribute('aria-expanded')==='true','group expands');ok(stepToggle.getAttribute('aria-expanded')==='false'&&!g.querySelector('.step-time-overview'),'switching groups closes step group');
 ok(g.textContent.includes('3.14'),'above-two cell score retained');
 g.querySelector('.cylinder-items button').click();ok(g.querySelectorAll('polyline').length===2,'raw and fixed golden plotted');
 toggle.click();ok(!g.querySelector('.cylinder-items'),'group collapses');ok(toggle.getAttribute('aria-expanded')==='false','collapsed accessibility state');
 toggle.click();ok(g.querySelector('.cylinder-items button'),'group reopens');
 g.querySelectorAll('button')[0].click();ok(!g.querySelector('.cylinder-items')&&toggle.getAttribute('aria-expanded')==='false','switching to step time resets group');

 ok(g.querySelector('.step-time-overview')&&!g.querySelector('.step-pv-detail'),'old archive keeps duration trends without PV notice');
 stepToggle.click();ok(!g.querySelector('.step-time-overview')&&stepToggle.getAttribute('aria-expanded')==='false','step group collapses');
 stepToggle.click();ok(g.querySelector('.step-time-overview-svg'),'step group reopens with unified graph');
 // Legacy PV payloads must never re-enable removed influence displays.
 components.step_time.pv={available:true,primary_step:3,events:[{available:true,step:3,
   target_sensor:'p_008_PV',candidates:[{sensor:'A',contribution_seconds:1.5,impact_windows:[]}]}]};
 components.step_time.step_details.push({step:4,label:'ProcessStep 4 소요시간',actual:7,median:6,q25:5,q75:7,robust_deviation:.4,contribution:.1});
 items=auxiliarySensorItems(components);
 ok(items[0]._children.every(function(item){return !Object.prototype.hasOwnProperty.call(item,'_pv');}),'step entries do not carry PV influence data');
 renderSensorBars(g,'/unused',items,{appScore:true});g.querySelector('.step-time-group-toggle').click();
 ok(g.querySelectorAll('.step-time-point').length===2,'every step duration remains visible');
 ok(g.querySelector('.step-time-overview').textContent.includes('스텝 3')&&g.querySelector('.step-time-overview').textContent.includes('스텝 4'),'duration labels retained');
 ok(g.querySelectorAll('.step-time-overview-svg').length===1,'all actual and normal durations share one plot');
 ok(g.querySelectorAll('rect.step-time-median').length===2&&g.querySelectorAll('rect.step-time-actual-bar').length===2,'actual and normal medians are paired vertical bars');ok(!g.querySelector('.step-time-overview polyline,.step-time-overview circle'),'step overview is a bar chart');
 ok(!g.querySelector('.step-pv-detail,.pv-impact,.pv-candidates,.pv-plot,table'),'only duration trends appear in step detail');
 ok(g.textContent.includes('원인 후보')&&!g.textContent.includes('Robust deviation'),'influence and contribution text removed');
 ok(!g.querySelector('.step-time-point title').textContent.includes('기여도'),'influence removed from step tooltip');
 ok(!g.querySelector('.step-time-overview button,.step-time-overview .aux-more'),'individual step drilldowns removed');
 ok(g.querySelectorAll('.step-time-anomaly').length===2&&g.querySelector('.step-time-anomaly').dataset.step==='3','only anomalous step is emphasized');
 ok(g.querySelectorAll('.step-time-score-label').length===2&&g.querySelector('.step-time-score-label').textContent==='기여 +0.2','step anomaly score written beside point');
 ok(typeof renderStepPV==='undefined'&&typeof renderPVEvent==='undefined','PV rendering functions removed');

 var guideHost=document.createElement('div');guideHost.innerHTML=stepGuides([{i:0,step:1}],i=>i*10,0,100,3);var guideLabel=guideHost.querySelector('text');
 function hoverCylinderStep(chart,step,fraction){var area=chart.querySelector('.cylinder-step[data-step="'+step+'"] rect'),point=chart.createSVGPoint();point.x=Number(area.getAttribute('x'))+Number(area.getAttribute('width'))*(fraction==null?.5:fraction);point.y=Number(area.getAttribute('y'))+100;point=point.matrixTransform(chart.getScreenCTM());chart.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:point.x,clientY:point.y}));}
 var cylinderRows=[];[8,2,6,1,7,4,3,5].forEach(function(step){['d_004_PV','d_001_PV','VC1_Right_minus_Left'].forEach(function(channel,j){cylinderRows.push({step:step,sensor:channel,label:channel+' / ProcessStep '+step,ratio:step===2?2.5:step===4?1:.2,ratio_infinite:channel==='d_004_PV'&&step===8,raw:step===6?[]:[j-2,0,j+2],golden:[j-1,0,j+1]});});});
 var originalCylinder=JSON.stringify(cylinderRows),cylinderFixture=auxiliarySensorItems({cylinder:{available:true,ratio:1.8,step_sensor_details:cylinderRows}})[0],cylinderHost=document.createElement('div');document.body.appendChild(cylinderHost);renderAuxiliaryDetail(cylinderHost,cylinderFixture);
 ok(cylinderHost.querySelectorAll('.cylinder-channel-toggle').length===3,'three channel choices replace per-step entries');
 ok(Array.from(cylinderHost.querySelectorAll('.cylinder-channel-toggle')).map(el=>el.dataset.channel).join()==='d_004_PV,d_001_PV,VC1_Right_minus_Left','artifact feature ordering');
 ok(!cylinderHost.querySelector('.aux-more,.aux-top-five'),'per-step ranking and more controls removed');
 ['d_004_PV','d_001_PV','VC1_Right_minus_Left'].forEach(function(channel){
   cylinderHost.querySelector('[data-channel="'+channel+'"]').click();var chart=cylinderHost.querySelector('.cylinder-overview-svg');
   ok(!!chart&&cylinderHost.querySelectorAll('.cylinder-overview-svg').length===1,'one all-step waveform chart per selected channel');
   ok(chart.getAttribute('aria-label').startsWith(channel+' '),'graph belongs to selected channel');
   ok(Array.from(chart.querySelectorAll('.cylinder-step')).map(el=>el.dataset.step).join()==='1,2,3,4,5,6,7,8','all eight steps shown in process order');
   ok(Array.from(chart.querySelectorAll('.cylinder-step-label')).map(el=>el.textContent).join()==='1,2,3,4,5,6,7,8','cylinder step labels show numbers only');
   ok(Array.from(chart.querySelectorAll('.cylinder-step-label')).every(el=>el.getAttribute('font-size')===guideLabel.getAttribute('font-size')&&el.getAttribute('font-weight')===guideLabel.getAttribute('font-weight')),'all cylinder step labels match native sensor label typography');
   ok(Array.from(chart.querySelectorAll('.cylinder-step')).every(step=>{var label=step.querySelector('.cylinder-step-label'),area=step.querySelector('rect');return Number(label.getAttribute('y'))===Number(area.getAttribute('y'))+Number(guideLabel.getAttribute('y'))&&Number(label.getAttribute('y'))<Number(area.getAttribute('y'))+Number(area.getAttribute('height'));}),'step numbers sit inside the plot at the same top inset as sensor graphs');
   ok(Array.from(chart.querySelectorAll('.cylinder-step-label')).every(el=>el.getAttribute('fill')===guideLabel.getAttribute('fill')),'cylinder step number color matches standard sensor guides');
   ok(Array.from(chart.querySelectorAll('.cylinder-step-boundary')).every(el=>el.getAttribute('stroke')==='#7b8aa0'&&el.getAttribute('stroke-width')==='1.6'&&el.getAttribute('opacity')==='0.9'),'cylinder step boundaries use standard sensor guide styling');


   ok(!chart.querySelector('.cylinder-step-score'),'scores are not printed above cylinder steps');
   ok(chart.querySelectorAll('.cylinder-step desc').length===8,'every step retains its score tooltip');
   ok(chart.querySelector('.cylinder-step[data-step="2"] desc').textContent.includes('스텝별 진단 비율 2.5'),'score is not capped at bar maximum');
   hoverCylinderStep(chart,2);
   var cylinderTip=cylinderHost.querySelector('.cylinder-tooltip');ok(cylinderTip.style.opacity==='1'&&cylinderTip.dataset.step==='2'&&cylinderTip.dataset.score==='2.5'&&cylinderTip.textContent.includes('타임포인트')&&cylinderTip.textContent.includes('실제')&&cylinderTip.textContent.includes('기대')&&cylinderTip.textContent.includes('스텝별 진단 비율'),'cylinder hover shows step score and actual/expected values in a sensor-style tooltip');
   ok(cylinderTip.style.background==='rgba(17, 17, 17, 0.88)'&&cylinderTip.style.fontSize==='11px'&&chart.querySelector('.cx').getAttribute('opacity')!== '0'&&chart.querySelector('.cd').getAttribute('opacity')==='1','cylinder tooltip matches native sensor styling with crosshair and point marker');
   chart.dispatchEvent(new MouseEvent('mouseleave'));ok(cylinderTip.style.opacity==='0'&&chart.querySelector('.cx').getAttribute('opacity')==='0'&&chart.querySelector('.cd').getAttribute('opacity')==='0','cylinder hover elements hide on mouse leave');

   ok(!chart.querySelector('.cylinder-step-anomaly,.optima-anomaly-emphasis')&&Array.from(chart.querySelectorAll('.cylinder-step>rect')).every(e=>e.getAttribute('fill')==='transparent'),'cylinder steps have no abnormal shading or blinking');
   ok(!chart.classList.contains('optima-animate')&&!cylinderHost.textContent.includes('음영: 이상 스텝'),'cylinder opens as a static waveform without an obsolete highlight legend');
   hoverCylinderStep(chart,6);ok(cylinderTip.textContent.includes('실제 자료 없음')&&cylinderTip.dataset.step==='6'&&chart.querySelector('.cd').getAttribute('fill')==='#ea580c','missing actual waveform still shows score and the expected value without fabricating actual data');chart.dispatchEvent(new MouseEvent('mouseleave'));
   ok(chart.querySelector('.cylinder-step[data-step="6"]').textContent.includes('실제 파형 없음'),'missing raw waveforms explained per step');
   ok(chart.querySelectorAll('.cylinder-raw').length===2&&chart.querySelectorAll('.cylinder-golden').length===1,'waveforms join across adjacent steps and only missing raw step breaks the actual line');
   ok(Array.from(chart.querySelectorAll('polyline.cylinder-raw')).reduce((n,el)=>n+el.getAttribute('points').split(' ').length,0)===21&&chart.querySelector('polyline.cylinder-golden').getAttribute('points').split(' ').length===24,'continuous waveforms retain every stored actual and Golden sample');
   ok(chart.querySelectorAll('.cylinder-step-boundary').length===7&&Array.from(chart.querySelectorAll('.cylinder-step-boundary')).every(el=>el.getAttribute('stroke-dasharray')==='4 3'),'dashed step boundaries replace separate waveform panels');
   var firstRaw=chart.querySelector('polyline.cylinder-raw').getAttribute('points').split(' ').map(p=>Number(p.split(',')[0])),firstBoundary=Number(chart.querySelector('.cylinder-step-boundary').getAttribute('x1'));
   ok(firstRaw[0]<firstBoundary&&firstRaw[firstRaw.length-1]>firstBoundary,'actual waveform crosses the first step boundary continuously');
   var cylinderPlot=chart.parentNode;ok(cylinderPlot.scrollWidth<=cylinderPlot.clientWidth+1,'entire cylinder process waveform fits without horizontal scrolling');
   ok(!chart.innerHTML.includes('NaN')&&!chart.innerHTML.includes('Infinity'),'no invalid SVG coordinates');
 });
 cylinderHost.querySelector('[data-channel="d_004_PV"]').click();ok(cylinderHost.querySelector('.cylinder-step[data-step="8"] desc').textContent.includes('스텝별 진단 비율 ∞'),'infinite step score retained');
 ok(cylinderHost.querySelector('[data-channel="d_004_PV"]').textContent.includes('∞'),'channel summary uses maximum stored cell score');
 hoverCylinderStep(cylinderHost.querySelector('.cylinder-overview-svg'),8);ok(cylinderHost.querySelector('.cylinder-tooltip').dataset.score==='∞','hover preserves an infinite step anomaly score');
 ok(JSON.stringify(cylinderRows)===originalCylinder,'stored waveforms and row order are unchanged');
 ok(typeof cylinderChannel==='undefined'&&!cylinderHost.textContent.includes('C1: 오른쪽'),'no positional channel identity guessing');
 var legacyHost=document.createElement('div');renderCylinderOverview(legacyHost,'C1',[{step:1,ratio:2.1,raw:[],golden:[]}]);ok(legacyHost.textContent.includes('스텝별 진단 비율 2.1')&&legacyHost.textContent.includes('파형 없음'),'summary-only waveform archive retains step score');
 document.body.appendChild(legacyHost);legacyHost.style.width='360px';
 hoverCylinderStep(legacyHost.querySelector('svg'),1);ok(legacyHost.querySelector('.cylinder-tooltip').dataset.score==='2.1'&&legacyHost.querySelector('.cylinder-tooltip').textContent.includes('실제 자료 없음')&&legacyHost.querySelector('.cylinder-tooltip').textContent.includes('기대 자료 없음')&&legacyHost.querySelector('.cd').getAttribute('opacity')==='0','summary-only step keeps its score tooltip without plotting a fake point');
 var unequalSteps=[{step:1,raw:[0,1],golden:[0,1],ratio:.2},{step:2,raw:[1,2,null,4,5,6],golden:[1,2,3,4,5,6],ratio:2},{step:3,raw:[6,0],golden:[6,0],ratio:.2}],unequalCopy=JSON.stringify(unequalSteps);
 renderCylinderOverview(legacyHost,'C1',unequalSteps);
 var weighted=legacyHost.querySelector('svg'),weightedBounds=Array.from(weighted.querySelectorAll('.cylinder-step-boundary')).map(el=>Number(el.getAttribute('x1')));
 ok(Math.abs(weightedBounds[0]-(65+1010*.2))<.01&&Math.abs(weightedBounds[1]-(65+1010*.8))<.01,'boundary positions follow cumulative saved sample counts rather than equal-width step panels');
 ok(weighted.querySelectorAll('.cylinder-raw').length===2&&weighted.querySelectorAll('.cylinder-golden').length===1,'invalid actual samples break only actual waveform while Golden stays continuous');
 ok(Array.from(weighted.querySelectorAll('.cylinder-step-label')).every(el=>el.getAttribute('font-size')===guideLabel.getAttribute('font-size')),'short and long step regions use the same font size');

 ok(weighted.parentNode.scrollWidth<=weighted.parentNode.clientWidth+1&&weighted.getBoundingClientRect().width<=360,'narrow screen preserves a single fitted process graph');
 ok(JSON.stringify(unequalSteps)===unequalCopy&&!weighted.innerHTML.includes('NaN'),'continuous rendering preserves archived data without invalid coordinates');
 hoverCylinderStep(weighted,2,2.5/6);ok(legacyHost.querySelector('.cylinder-tooltip').dataset.step==='2'&&legacyHost.querySelector('.cylinder-tooltip').dataset.score==='2'&&legacyHost.querySelector('.cylinder-tooltip').textContent.includes('실제 자료 없음')&&legacyHost.querySelector('.cylinder-tooltip .reference strong').textContent==='3','responsive hover maps to the correct step and missing sample in unequal-length step regions');
 legacyHost.remove();
 renderCylinderOverview(legacyHost,'C2',[]);ok(legacyHost.textContent.includes('저장된 상세 자료 없음'),'channel with no saved steps explained');cylinderHost.remove();
 var overviewHost=document.createElement('div');document.body.appendChild(overviewHost);
 var storedSteps=[{step:10,actual:null,median:2,q25:1,q75:3,robust_deviation:null},{step:2,actual:0,median:0,q25:0,q75:0,robust_deviation:0},{step:4,actual:9,median:3,q25:2,q75:4,robust_deviation:2.25,contribution:.4},{step:3,actual:3,median:3,q25:2,q75:4,robust_deviation:.2}];
 var originalSteps=JSON.stringify(storedSteps);renderStepTimeOverview(overviewHost,storedSteps,{ratio:1.3});
 ok(overviewHost.querySelectorAll('svg').length===1,'one plot for complete step set');
 var timeLegend=Array.from(overviewHost.querySelectorAll('.step-time-legend-item'));
 ok(timeLegend.length===4&&timeLegend.map(el=>el.textContent).join('|')==='빨강: 정상 중앙값보다 길다|초록: 정상 중앙값보다 짧다|실제 시간 = 정상 중앙값 / 기준 없음|정상 중앙값','duration legend distinguishes longer and shorter times and omits gray IQR entry');
 ok(timeLegend.map(el=>el.querySelector('i').style.backgroundColor).join()==='rgb(220, 38, 38),rgb(22, 163, 74),rgb(37, 99, 235),rgb(148, 163, 184)','legend swatches match actual duration bars and normal reference colors');
 ok(timeLegend[0].style.color==='rgb(220, 38, 38)'&&timeLegend[1].style.color==='rgb(22, 163, 74)','red and green descriptions use their own distinct colors');

 ok(Array.from(overviewHost.querySelectorAll('.step-time-step-label')).map(el=>el.textContent).join()==='스텝 2,스텝 3,스텝 4,스텝 10','step order follows numeric process order');
 ok(overviewHost.querySelectorAll('.step-time-point').length===3&&overviewHost.querySelector('.step-time-point[data-step="2"]'),'zero duration retained and missing duration not fabricated');
 ok(overviewHost.textContent.includes('시간 자료 없음')&&!overviewHost.innerHTML.includes('NaN'),'missing measurements visibly handled');
 ok(overviewHost.querySelector('.step-time-score-label').textContent==='기여 +0.4','noninteger score displayed beside anomaly');
 ok(JSON.stringify(storedSteps)===originalSteps,'saved step order and measurements unchanged');
 var directionRows=[{step:11,actual:6,median:5,robust_deviation:.1},{step:12,actual:2,median:5,robust_deviation:3,contribution:.3},{step:13,actual:5,median:5,robust_deviation:2},{step:14,actual:3,median:null,robust_deviation:2},{step:15,actual:0,median:1,robust_deviation:.1},{step:16,actual:1,median:0,robust_deviation:.1}],directionCopy=JSON.stringify(directionRows);
 renderStepTimeOverview(overviewHost,directionRows,{ratio:1.2});
 function durationBar(step){return overviewHost.querySelector('.step-time-actual-bar[data-step="'+step+'"]');}
 ok(durationBar(11).getAttribute('fill')==='#dc2626'&&durationBar(11).dataset.comparison==='longer'&&!durationBar(11).classList.contains('step-time-anomaly'),'longer actual duration is red even below anomaly threshold');
 ok(durationBar(12).getAttribute('fill')==='#16a34a'&&durationBar(12).dataset.comparison==='shorter'&&durationBar(12).classList.contains('step-time-anomaly'),'shorter actual duration is green even with an anomaly score');
 ok(durationBar(13).getAttribute('fill')==='#2563eb'&&durationBar(13).dataset.comparison==='equal','equal duration keeps default color');
 ok(durationBar(14).getAttribute('fill')==='#2563eb'&&durationBar(14).dataset.comparison==='unknown','missing median does not invent a longer or shorter direction');
 ok(durationBar(15).getAttribute('fill')==='#16a34a'&&durationBar(16).getAttribute('fill')==='#dc2626','zero actual and zero reference durations are compared correctly');
 ok(overviewHost.querySelector('.step-time-score-label[data-step="12"]').textContent==='기여 +0.3'&&Array.from(overviewHost.querySelectorAll('.step-time-median')).every(el=>el.getAttribute('fill')==='#94a3b8'),'anomaly labels remain and normal median bars are gray');
 ok(JSON.stringify(directionRows)===directionCopy,'direction colors do not modify times or scores');

 overviewHost.style.width='920px';
 var manySteps=Array.from({length:40},(_,i)=>({step:i+1,actual:3+i%7,median:5,q25:4,q75:6,robust_deviation:i%9===0?2.25:.2,contribution:i%9===0?.4:0})),manyOriginal=JSON.stringify(manySteps);
 renderStepTimeOverview(overviewHost,manySteps,{ratio:1.4});
 function stepPlotFits(){var plot=overviewHost.querySelector('.step-time-overview-chart'),svg=plot.querySelector('svg');return plot.scrollWidth<=plot.clientWidth+1&&svg.getBoundingClientRect().width<=plot.clientWidth+1&&Math.abs(svg.viewBox.baseVal.width-plot.clientWidth)<1;}
 ok(stepPlotFits(),'all 40 steps fit the available width without horizontal scroll');
 ok(overviewHost.querySelectorAll('.step-time-point').length===40&&overviewHost.querySelectorAll('.step-time-median').length===40,'fit layout keeps all actual and normal bars');
 ok(overviewHost.querySelectorAll('.step-time-anomaly').length===3&&overviewHost.querySelectorAll('.step-time-score-label').length===3,'fit layout preserves anomalous steps and their scores');
 overviewHost.style.width='360px';await new Promise(r=>setTimeout(r,200));
 ok(stepPlotFits()&&overviewHost.querySelectorAll('.step-time-point').length===40,'resizing to a narrow panel still shows every step without scrolling');
 ok(overviewHost.querySelector('.step-time-step-label').hasAttribute('transform'),'dense step names tilt instead of expanding chart width');
 ok(Array.from(overviewHost.querySelectorAll('.step-time-actual-bar')).every(el=>Number(el.getAttribute('width'))>0&&Number(el.getAttribute('width'))<14),'dense charts adapt bar widths');
 overviewHost.style.width='1100px';await new Promise(r=>setTimeout(r,200));ok(stepPlotFits(),'chart expands again when more screen width is available');
 ok(JSON.stringify(manySteps)===manyOriginal,'responsive layout preserves original durations and scores');
 renderStepTimeOverview(overviewHost,[]);ok(overviewHost.textContent.includes('저장된 상세 자료 없음'),'summary-only archives handled');overviewHost.remove();

 // Saved analysis unit, rather than the current artifact, defines historical time plots.
 var stageHost=document.createElement('div');stageHost.style.width='750px';document.body.appendChild(stageHost);
 var stageResult={available:true,ratio:1.2,analysis_unit:'process_stage',stored_result:true,current_analysis_unit:'process_step',stage_definition_version:2,current_model_status:'different',current_model_reason:'검사 당시 저장 결과 · 현재 보조모델과 버전 다름',stage_details:[
 {stage:'process',label:'공정',steps:[5,6],start_step:5,end_step:6,actual:20,median:18,q25:17,q75:19,robust_deviation:2,contribution:.3},
 {stage:'discharge',label:'배출',steps:[7,8],start_step:7,end_step:8,actual:10,median:12,q25:11,q75:13,robust_deviation:2,contribution:.1},
 {stage:'supply',label:'가압',steps:[1,2],start_step:1,end_step:2,actual:20,median:20,q25:19,q75:21,robust_deviation:0,contribution:0},
 {stage:'wait',label:'대기',steps:[3,4],start_step:3,end_step:4,actual:20,median:20,q25:19,q75:21,robust_deviation:0,contribution:0}]};
 normalizedFixture(stageResult);var savedStageJSON=JSON.stringify(stageResult),stageItem=auxiliarySensorItems({step_time:stageResult})[0];
 ok(stageItem.sensor==='공정 단계 소요시간'&&stageItem._children.length===4,'stage payload creates a single four-stage group');
 renderDetailAuxiliary(stageHost,{step_time:stageResult});ok(!stageHost.querySelector('.step-time-overview-svg')&&stageHost.querySelector('.step-time-group-toggle'),'stage graph is initially collapsed with its model score bar');stageHost.querySelector('.step-time-group-toggle').click();
 ok(stageHost.querySelectorAll('.step-time-actual-bar').length===4&&stageHost.querySelectorAll('rect.step-time-median').length===4&&stageHost.querySelectorAll('.step-time-iqr').length===4,'four stages have paired actual and normal bars plus IQR');
 ok(Array.from(stageHost.querySelectorAll('.step-time-step-label'),e=>e.textContent).join()==='가압,대기,공정,배출','four-stage x axis follows process order even when artifact vector order differs');
 ok(stageHost.querySelector('.step-time-point[data-step="process"]').getAttribute('fill')==='#dc2626'&&stageHost.querySelector('.step-time-point[data-step="discharge"]').getAttribute('fill')==='#16a34a','stage actual bars retain longer red and shorter green');
 ok(Array.from(stageHost.querySelectorAll('.step-time-median')).every(e=>e.getAttribute('fill')==='#94a3b8'),'stage normal medians remain gray');
 ok(Array.from(stageHost.querySelectorAll('.step-time-iqr')).every(function(band,i){var median=stageHost.querySelectorAll('.step-time-median')[i];return band.getAttribute('x')===median.getAttribute('x')&&band.getAttribute('width')===median.getAttribute('width');}), 'normal IQR stays within its median bar without a horizontal extension over the actual bar');
 var collapsedIQR=document.createElement('div');collapsedIQR.style.width='750px';document.body.appendChild(collapsedIQR);
 var flatStage={stage:'wait',actual:12,median:10,q25:10,q75:10,steps:[3,4],robust_deviation:2};
 renderStepTimeOverview(collapsedIQR,[flatStage],{analysisUnit:'process_stage',ratio:2});
 ok(!collapsedIQR.querySelector('.step-time-iqr')&&collapsedIQR.querySelectorAll('.step-time-median').length===1,'zero-width normal range does not become a synthetic horizontal line');
 ok(collapsedIQR.querySelector('.step-time-median title').textContent.includes('10초')&&collapsedIQR.querySelector('.step-time-actual-bar title').textContent.includes('IQR 10~10'),'median and tooltip preserve the actual degenerate normal statistics');collapsedIQR.remove();

 var processTip=stageHost.querySelector('.step-time-point[data-step="process"] title').textContent;
 ok(processTip.includes('포함 스텝 5, 6')&&processTip.includes('기여도 0.3')&&processTip.includes('정상 시간 대비 편차 2'),'stage tooltip preserves actual included steps, deviation and contribution');
 ok(stageHost.querySelectorAll('.step-time-anomaly').length===2&&stageHost.textContent.includes('소요시간 (초)'),'stage deviations emphasize anomalous stages with seconds axis');
 ok(stageHost.textContent.includes('현재 보조모델과 버전 다름')&&stageHost.querySelectorAll('.step-time-point').length===4,'current step model mismatch never hides stored stage details');
 ok(JSON.stringify(stageResult)===savedStageJSON,'display cannot mutate saved stage order, ranges or scores');
 var selectedStage=JSON.parse(savedStageJSON);selectedStage.model_stages=['supply','process'];selectedStage.stage_details=selectedStage.stage_details.filter(d=>selectedStage.model_stages.includes(d.stage));
 renderDetailAuxiliary(stageHost,{step_time:selectedStage});stageHost.querySelector('.step-time-group-toggle').click();
 ok(Array.from(stageHost.querySelectorAll('.step-time-step-label'),e=>e.textContent).join()==='가압,공정'&&stageHost.querySelectorAll('.step-time-actual-bar').length===2,'selected stage model shows only saved supply and process without WAIT or DISCHARGE');
 renderDetailAuxiliary(stageHost,{step_time:stageResult});stageHost.querySelector('.step-time-group-toggle').click();
 ok(stageHost.querySelectorAll('.step-time-actual-bar').length===4,'switching to a two-stage model never removes stages from an older four-stage result');
 var oldStep=JSON.parse(JSON.stringify(components.step_time));delete oldStep.analysis_unit;oldStep.current_analysis_unit='process_stage';renderDetailAuxiliary(stageHost,{step_time:oldStep});stageHost.querySelector('.step-time-group-toggle').click();
 ok(stageHost.querySelector('.step-time-step-label').textContent==='스텝 3'&&!stageHost.textContent.includes('전체 공정 단계'),'old payload without analysis_unit remains a step plot under a current stage model');
 var summaryStage=Object.assign({},stageResult);delete summaryStage.stage_details;summaryStage.step_details=components.step_time.step_details;
 renderAuxiliaryDetail(stageHost,auxiliarySensorItems({step_time:summaryStage})[0]);ok(stageHost.textContent.includes('저장된 상세 자료 없음')&&!stageHost.querySelector('.step-time-point'),'missing saved stage details are never reconstructed from step details or a current model');
 var unavailableStage=Object.assign({},stageResult,{available:false});renderDetailAuxiliary(stageHost,{step_time:unavailableStage});stageHost.querySelector('.step-time-group-toggle').click();ok(stageHost.querySelectorAll('.step-time-point').length===4,'saved stage detail is visible even if current model is unavailable');
 stageHost.remove();

 // Auxiliary graphs must not depend on TCN selection validity, availability or response speed.
 var fixture=document.createElement('div');fixture.innerHTML='<div id="detailEmpty"></div><div id="detailBody"><div id="dTitle"></div><div id="dVerdict"></div><div id="dScore"></div><div id="dAuxModels"></div><div id="dSensors"></div></div>';document.body.appendChild(fixture);
 function openDetailAux(){['.step-time-group-toggle','.cylinder-channel-toggle'].forEach(function(selector){var button=fixture.querySelector(selector);if(button&&button.getAttribute('aria-expanded')!=='true')button.click();});}
 window.DETAIL_LIST_BUSY=false;window.DWAFERS=[{wafer_id:'detail',date:'2026-11-09',recipe:'A',chamber:'dsv1',verdict:'NG',ratio:1.2}];
 window.gradeOf=w=>'ok';window.detailVerdict=w=>w.verdict;window.detailScoreText=w=>String(w.ratio);INTEGRATED_SCORE_MODE='original';
 var detailFetch=window.fetch,releaseSensor,sensorCalls=0,detailComponents=JSON.parse(JSON.stringify(components));
 window.fetch=function(url,opts){if(url.endsWith('/score-components'))return Promise.resolve({ok:true,json:async()=>detailComponents});if(url.includes('/sensors-app-score')){sensorCalls++;return new Promise(r=>releaseSensor=r);}return detailFetch(url,opts);};
 var loadError=null;var loading=loadDetail('detail').catch(e=>loadError=e);for(var i=0;i<100&&!fixture.querySelector('.step-time-group-toggle');i++)await new Promise(r=>setTimeout(r,10));
 ok(!!fixture.querySelector('.step-time-group-toggle')&&!!fixture.querySelector('.cylinder-channel-toggle'),'auxiliary score bars render while TCN response is pending');
 ok(!fixture.querySelector('.step-time-overview-svg,.cylinder-overview-svg'),'duration and cylinder waveforms are collapsed by default');
 ok(Array.from(fixture.querySelectorAll('#dAuxModels button')).every(b=>b.getAttribute('aria-expanded')==='false'),'auxiliary bars expose their initially collapsed state');
 openDetailAux();
 ok(!!fixture.querySelector('.step-time-overview-svg')&&!!fixture.querySelector('.cylinder-overview-svg'),'both auxiliary graphs are visible before slow TCN response finishes '+(loadError&&(loadError.message+' '+loadError.stack))+' '+fixture.querySelector('#dAuxModels').innerHTML.slice(0,180));
 ok(fixture.querySelectorAll('.detail-auxiliary-model').length===2,'two independent model sections remain visible');releaseSensor({ok:false,status:500});await loading;
 ok(fixture.querySelector('#dSensors').textContent.includes('불러오지 못')&&fixture.querySelector('.cylinder-overview-svg'),'TCN fetch error does not hide cylinder or duration graph');
 DWAFERS[0]._selectionMissing='선택 스텝 점수 없음';var sensorCallsBefore=sensorCalls;var missingLoad=loadDetail('detail');await new Promise(r=>setTimeout(r,20));releaseSensor({ok:false,status:500});await missingLoad;openDetailAux();ok(sensorCalls===sensorCallsBefore+1&&fixture.querySelector('.step-time-overview-svg')&&fixture.querySelector('.cylinder-overview-svg'),'missing selected TCN scores preserve both auxiliary plots');delete DWAFERS[0]._selectionMissing;
 DWAFERS[0]._selection={steps:[3],sensors:['S']};window.fetch=async function(url,opts){if(url.endsWith('/score-components'))return {ok:true,json:async()=>detailComponents};if(url.includes('/sensors-app-score'))return {ok:true,json:async()=>({available:true,sensors:[],applied_selection:{steps:[4],sensors:['S']}})};return detailFetch(url,opts);};await loadDetail('detail');openDetailAux();ok(fixture.querySelector('#dSensors').textContent.includes('선택 조건')&&fixture.querySelector('.cylinder-overview-svg'),'TCN selection mismatch only affects TCN display');delete DWAFERS[0]._selection;
 ['step_time','cylinder'].forEach(k=>{detailComponents[k].available=false;detailComponents[k].scaling_applied=false;detailComponents[k].normalization_reason='정규화 계약 없음';});await loadDetail('detail');openDetailAux();
 ok(fixture.querySelector('.step-time-overview-svg')&&fixture.querySelector('.cylinder-overview-svg'),'saved measurements remain drawable when model or scaling is currently unavailable');
 ok(fixture.querySelector('.detail-auxiliary-status').textContent.includes('저장된 상세 자료 기준'),'historical detail basis and unavailable normalization are labelled');
 detailComponents={step_time:{available:false,reason:'StepTime 모델 없음'},cylinder:{available:false,reason:'실린더 모델 없음'}};await loadDetail('detail');ok(fixture.querySelectorAll('.detail-auxiliary-model').length===2&&fixture.querySelector('#dAuxModels').textContent.includes('StepTime 모델 없음')&&fixture.querySelector('#dAuxModels').textContent.includes('실린더 모델 없음'),'missing auxiliary models show explicit reasons instead of disappearing');
 window.fetch=async function(url,opts){if(url.endsWith('/score-components'))return {ok:false,status:503};if(url.includes('/sensors-app-score'))return {ok:true,json:async()=>({available:false,sensors:[]})};return detailFetch(url,opts);};await loadDetail('detail');ok(fixture.querySelector('#dAuxModels').textContent.includes('HTTP 503'),'auxiliary endpoint failures are visible to the user');
 // The inverse case matters too: delayed auxiliary status must not block valid TCN sensors.
 var releaseComponents;window.fetch=async function(url,opts){if(url.endsWith('/score-components'))return new Promise(r=>releaseComponents=r);if(url.includes('/sensors-app-score'))return {ok:true,json:async()=>({available:true,sensors:[{index:0,sensor:'saved sensor',score:1.2,ratio:1.2}],process_steps:[1]})};return detailFetch(url,opts);};
 var pendingComponents=loadDetail('detail');for(var i=0;i<100&&!fixture.querySelector('#dSensors button');i++)await new Promise(r=>setTimeout(r,10));
 ok(!!fixture.querySelector('#dSensors button'),'TCN sensors render before delayed auxiliary lookup completes');
 releaseComponents({ok:true,json:async()=>components});await pendingComponents;
 var releaseOldSensor;DWAFERS=[{wafer_id:'old-sensor',date:'2026-11-09',ratio:1},{wafer_id:'new-sensor',date:'2026-11-09',ratio:1}];
 window.fetch=async function(url,opts){if(url.endsWith('/score-components'))return {ok:true,json:async()=>components};if(url.includes('/sensors-app-score')){if(url.includes('/old-sensor/'))return new Promise(r=>releaseOldSensor=r);return {ok:true,json:async()=>({available:true,sensors:[{index:0,sensor:'current sensor',score:.5,ratio:.5}],process_steps:[1]})};}return detailFetch(url,opts);};
 var staleSensorLoad=loadDetail('old-sensor');await loadDetail('new-sensor');releaseOldSensor({ok:true,json:async()=>({available:true,sensors:[{index:0,sensor:'stale sensor',score:9}],process_steps:[1]})});await staleSensorLoad;
 ok(fixture.querySelector('#dSensors').textContent.includes('current sensor')&&!fixture.querySelector('#dSensors').textContent.includes('stale sensor'),'late sensor result cannot overwrite the newly selected wafer');
 // A late response for a previously selected wafer must never overwrite the current wafer.
 var releaseOld;detailComponents=JSON.parse(JSON.stringify(components));DWAFERS=[{wafer_id:'old',date:'2026-11-09',ratio:1},{wafer_id:'new',date:'2026-11-09',ratio:1}];
 window.fetch=async function(url,opts){if(url.endsWith('/score-components')){if(url.includes('/old/'))return new Promise(r=>releaseOld=r);return {ok:true,json:async()=>detailComponents};}if(url.includes('/sensors-app-score'))return {ok:true,json:async()=>({available:false,sensors:[]})};return detailFetch(url,opts);};
 var oldLoad=loadDetail('old');await loadDetail('new');openDetailAux();var late=JSON.parse(JSON.stringify(components));late.step_time.step_details[0].actual=200;releaseOld({ok:true,json:async()=>late});await oldLoad;
 ok(fixture.querySelector('#dTitle').textContent==='new'&&!fixture.querySelector('.step-time-point title').textContent.includes('실제 200초'),'late auxiliary response cannot overwrite a new wafer selection');window.fetch=detailFetch;fixture.remove();
 await fetch('/result',{method:'POST',body:JSON.stringify({ok:true,checks:checks})});
})().catch(e=>fetch('/result',{method:'POST',body:JSON.stringify({error:e.message,stack:e.stack})}));
'''
html='<!doctype html><meta charset="utf-8"><style>'+re.search(r'<style>([\s\S]*?)</style>',s).group(1)+'</style><div id="drillTrendChart"></div><script>'+js+setup+'</script>'
result={}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):
  self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(html.encode())
 def do_POST(self):
  result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))));self.send_response(200);self.end_headers()
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='trend-browser-') as profile:
 with open(Path(profile)/'browser.log','w') as log:
  proc=subprocess.Popen([args.firefox,'--headless','--no-remote','--profile',profile,'http://127.0.0.1:'+str(server.server_port)],stdout=log,stderr=log)
  try:
   for i in range(120):
    if result:break
    time.sleep(.25)
  finally:proc.terminate();proc.wait(timeout=10)
print(json.dumps(result,ensure_ascii=False));server.shutdown()
if not result.get('ok'):raise SystemExit(1)
