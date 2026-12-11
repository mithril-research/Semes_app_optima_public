(function(){
'use strict';
var host=document.getElementById('view-equipment-dashboard');if(!host)return;
var data={slots:Array(9).fill(null),default_equipment:'',equipment_choices:[]},current='',sequence=0,refreshSequence=0,loading=null;
var statuses=new Map(),errors=new Map(),saving=false,initialized=false,opened=false,preferredChamber='',snapshotController=null;
function cancelRestore(){if(snapshotController)snapshotController.abort();snapshotController=null;}
function el(tag,cls,text){var n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function button(text,fn,cls){var b=el('button','btn '+(cls||'soft'),text);b.type='button';b.onclick=fn;return b;}
async function request(url,options){var r=await fetch(url,Object.assign({cache:'no-store'},options)),body=await r.json();if(!r.ok){var detail=body.detail,error=Error(typeof detail==='string'?detail:detail&&detail.message||'요청을 처리하지 못했습니다.');error.status=r.status;if(detail&&typeof detail==='object'){error.code=detail.code;error.registry=detail.registry;error.setup=detail.setup;}throw error;}return body;}
function put(url,body){return request(url,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
function active(){return host.classList.contains('active');}
function entry(id){return data.slots.find(function(e){return e&&e.id===id;});}
function renderFavorites(){
  var list=document.getElementById('equipmentFavorites');if(!list)return;
  var favorites=data.slots.filter(function(e){return e&&e.favorite;});
  var shown=document.getElementById('view-overview').classList.contains('active'),signature=JSON.stringify([favorites.map(function(e){return [e.id,e.name];}),shown?current:'']);
  if(list._favoriteSignature===signature)return;list._favoriteSignature=signature;list.textContent='';
  if(!favorites.length)list.appendChild(el('span','ed-favorites-empty','등록된 즐겨찾기 없음'));
  favorites.forEach(function(e){
    var link=button('',function(){openEquipment(e.id);},'ed-favorite-link');link.dataset.equipment=e.id;
    var icon=el('span','opt-nav-icon','★');icon.setAttribute('aria-hidden','true');link.appendChild(icon);
    var label=el('span','ed-favorite-name',e.id);label.appendChild(el('small','',e.name));link.appendChild(label);
    var selected=current===e.id&&document.getElementById('view-overview').classList.contains('active');link.classList.toggle('active',selected);if(selected)link.setAttribute('aria-current','page');
    link.title=e.id+' · '+e.name;list.appendChild(link);
  });
}
function heading(){var n=document.getElementById('overviewEquipmentHeading');if(!n)return;var e=entry(current);n.hidden=!e;n.textContent=e?e.id+(e.name?' · '+e.name:'')+' Overview':'';}
var settingsCurrent='',folderDrafts=new Map(),folderSaving=new Set();
function syncSettingsEquipment(){
  var registered=data.slots.filter(Boolean),ids=new Set(registered.map(function(e){return e.id;})),select=document.getElementById('settingsEquipment');
  if(typeof pruneOverviewEquipmentViews==='function')pruneOverviewEquipmentViews(ids);
  if(!ids.has(settingsCurrent))settingsCurrent=ids.has(data.default_equipment)?data.default_equipment:registered.length?registered[0].id:'';
  [folderDrafts,modelDrafts,auxiliaryDrafts].forEach(function(drafts){drafts.forEach(function(value,id){if(!ids.has(id))drafts.delete(id);});});
  if(!select)return;
  var signature=JSON.stringify([settingsCurrent,registered.map(function(e){return [e.id,e.name];})]);
  if(select._equipmentSignature===signature)return;select._equipmentSignature=signature;
  select.textContent='';select.disabled=!registered.length;
  if(!registered.length){var empty=el('option','','등록된 설비 없음');empty.value='';select.appendChild(empty);}
  registered.forEach(function(e){var option=el('option','',e.id+' · '+e.name);option.value=e.id;select.appendChild(option);});select.value=settingsCurrent;
}
function selectSettingsEquipment(id){
  if(!entry(id))return;settingsCurrent=id;var autoMessage=document.getElementById('apTglMsg');if(autoMessage)autoMessage.textContent='';syncSettingsEquipment();renderFolderSettings();renderModelSettings();renderAuxiliarySettings();
  if(typeof checkModel==='function')checkModel();
  if(typeof refreshSettings==='function')refreshSettings();
}
var dashboardSignature='',linkedSignature='';
function settingsActive(){var panel=document.getElementById('view-settings');return !!(panel&&panel.classList.contains('active'));}
function updateText(node,value){if(node&&node.textContent!==String(value))node.textContent=value;}
function paintChamberUnits(units,e){
  var d=statuses.get(e.id),chs=d&&d.hour_chambers;
  if(!chs||(snapshotController&&current===e.id)){
    units.style.display='block';
    var text=errors.has(e.id)?'상태 조회 실패':'챔버별 상태 조회 중…';
    if(units.textContent!==text||!units.querySelector('.ed-chamber-status')){
      units.textContent='';var message=el('span','muted ed-chamber-status',text);
      message.style.cssText='display:block;white-space:nowrap;font-size:12px';units.appendChild(message);
    }
    return;
  }
  units.style.display='';
  var old=new Map(Array.from(units.querySelectorAll('.ed-chamber')).map(function(node){return [node.dataset.chamber,node];})),keep=new Set();
  chs.forEach(function(c,index){
    var u=old.get(c.chamber);if(!u){u=button(String(c.chamber||'').toUpperCase(),function(){openEquipment(e.id,c.chamber);},'ed-chamber');u.dataset.chamber=c.chamber;u.appendChild(el('small'));}
    keep.add(u);var level=c.total?c.level:'none';if(u.dataset.level!==String(level))u.dataset.level=level;
    updateText(u.querySelector('small'),c.total?(c.ng||0)+' / '+c.total:'—');
    var title=c.total?'불량 '+(c.ng||0)+' / 처리 '+c.total+'매':'최근 1시간 처리한 웨이퍼 없음';if(u.title!==title)u.title=title;
    if(units.children[index]!==u)units.insertBefore(u,units.children[index]||null);
  });
  Array.from(units.children).forEach(function(node){if(!keep.has(node))node.remove();});
}
function updateDashboardStatuses(){
  var registered=data.slots.filter(Boolean),chambers=0,total=0,bad=0;
  registered.forEach(function(e){var d=statuses.get(e.id);if(d){chambers+=(d.hour_chambers||[]).length;total+=(d.hour||{}).total||0;bad+=(d.hour||{}).bad||0;}var card=host.querySelector('.ed-card[data-equipment="'+e.id+'"]');if(card){paintChamberUnits(card.querySelector('.ed-chambers'),e);updateText(card.querySelector('.ed-card-footer>.muted'),errors.get(e.id)||(d?'최근 1시간 · '+((d.hour||{}).total||0)+'매 처리':'등록 완료'));}});
  var values=[String(registered.length),chambers+'개',total+'매',bad+'매'];host.querySelectorAll('.ed-stat strong').forEach(function(node,i){updateText(node,values[i]);});
}
function render(){
  renderFavorites();
  syncSettingsEquipment();
  var linked=JSON.stringify([data.default_equipment,data.slots.map(function(e){return e&&[e.id,e.name];})]);
  if(initialized&&linked!==linkedSignature){linkedSignature=linked;if(typeof mtSetEquipments==='function')mtSetEquipments(data);if(typeof calSetEquipments==='function')calSetEquipments(data);}
  var signature=JSON.stringify([data.slots,data.default_equipment,data.chamber_path_exists,saving,initialized]);
  if(dashboardSignature===signature&&host.querySelector('.ed-grid')){updateDashboardStatuses();heading();if(settingsActive()){renderFolderSettings();renderModelSettings();renderAuxiliarySettings();}return;}
  dashboardSignature=signature;
  host.textContent='';var top=el('div','ed-heading');var title=el('div');title.appendChild(el('h1','','통합 대시보드 · 전체 설비'));title.appendChild(el('p','muted','설비를 등록하고 Overview에서 확인하세요.'));top.appendChild(title);top.appendChild(button('새로고침',refresh));host.appendChild(top);
  var registered=data.slots.filter(Boolean),stats=el('div','ed-stats');
  var chamberCount=0,total=0,bad=0;registered.forEach(function(e){var d=statuses.get(e.id);if(d){chamberCount+=(d.hour_chambers||[]).length;total+=(d.hour||{}).total||0;bad+=(d.hour||{}).bad||0;}});
  [['등록 설비',String(registered.length)],['챔버',chamberCount+'개'],['최근 1시간 처리',total+'매'],['최근 1시간 불량',bad+'매']].forEach(function(pair){var s=el('div','ed-stat');s.appendChild(el('span','muted',pair[0]));s.appendChild(el('strong','',pair[1]));stats.appendChild(s);});host.appendChild(stats);
  var strip=el('div','ed-strip');strip.appendChild(el('b','','설비 목록'));strip.appendChild(el('span','muted','체크한 설비를 기본 Overview로 표시합니다.'));host.appendChild(strip);
  var grid=el('div','ed-grid');host.appendChild(grid);
  data.slots.forEach(function(e,index){
    var card=el('section','ed-card'+(!e?' ed-empty':''));card.dataset.slot=index;grid.appendChild(card);
    if(!e){var add=button('',function(){register(index);},'ed-add');add.disabled=!initialized||saving;add.setAttribute('aria-label',(index+1)+'번 슬롯 설비 등록');card.appendChild(el('small','ed-slot','SLOT '+String(index+1).padStart(2,'0')));card.appendChild(add);card.appendChild(el('b','',initialized?'설비 등록':'등록 목록 확인 중…'));return;}
    card.dataset.equipment=e.id;var header=el('div','ed-card-heading'),identity=el('div','ed-card-identity'),open=button(e.id,function(){openEquipment(e.id);},'ed-open');open.appendChild(el('small','',e.name));identity.appendChild(open);header.appendChild(identity);
    var controls=el('div','ed-card-controls'),favorite=button(e.favorite?'★':'☆',function(){setFavorite(e.id,!e.favorite);},'ed-favorite');favorite.disabled=saving;favorite.setAttribute('aria-pressed',String(!!e.favorite));favorite.setAttribute('aria-label',e.id+' 즐겨찾기 '+(e.favorite?'해제':'추가'));favorite.title=e.favorite?'즐겨찾기 해제':'즐겨찾기 추가';identity.appendChild(favorite);
    var label=el('label','ed-default'),check=el('input');check.type='checkbox';check.checked=data.default_equipment===e.id;check.disabled=saving;check.setAttribute('aria-label',e.id+' 기본 Overview');check.onchange=function(){setDefault(e.id);};label.appendChild(check);label.appendChild(el('span','','기본 Overview'));controls.appendChild(label);header.appendChild(controls);card.appendChild(header);
    var d=statuses.get(e.id),units=el('div','ed-chambers');paintChamberUnits(units,e);card.appendChild(units);
    var paths=equipmentPaths(e),count=Object.keys(paths).filter(function(ch){return paths[ch];}).length;
    var folder=el('div','ed-data-path','챔버 데이터 폴더: '+count+' / 6 지정');folder.title=Object.keys(paths).map(function(ch){return ch.toUpperCase()+': '+(paths[ch]||'미지정');}).join('\n');card.appendChild(folder);
    var footer=el('div','ed-card-footer');footer.appendChild(el('span','muted',errors.get(e.id)||(d?'최근 1시간 · '+((d.hour||{}).total||0)+'매 처리':'등록 완료')));var actions=el('div','ed-card-actions'),edit=button('등록 정보 수정',function(){register(index);},'ed-edit'),remove=button('설비 삭제',function(){removeEquipment(index);},'danger ed-delete');edit.disabled=saving;remove.disabled=saving;remove.setAttribute('aria-label',e.id+' 설비 삭제');actions.appendChild(edit);actions.appendChild(remove);footer.appendChild(actions);card.appendChild(footer);
  });
  var note=el('p','muted ed-note','챔버 상태는 Overview의 챔버 실시간 상태와 같은 종합 점수 기준입니다.');host.appendChild(note);host.appendChild(el('p','ed-error',''));heading();if(settingsActive()){renderFolderSettings();renderModelSettings();renderAuxiliarySettings();}
}
function message(text){var n=host.querySelector('.ed-error');if(n)n.textContent=text;}
function equipmentPaths(e){
  var paths={};for(var i=1;i<=6;i++){var ch='dsv'+i;paths[ch]=e&&e.chamber_paths?e.chamber_paths[ch]||'':e&&e.data_path?e.data_path.replace(/[\\/]$/,'')+'/DSV'+i:'';}return paths;
}
function folderFields(container,e,pick){
  var inputs={},paths=equipmentPaths(e);
  for(var i=1;i<=6;i++)(function(ch){
    var row=el('div','ed-chamber-folder'),label=el('label','',ch.toUpperCase()),input=el('input');input.name=ch;input.value=paths[ch];input.placeholder=ch.toUpperCase()+' 데이터 폴더 경로';input.setAttribute('aria-label',ch.toUpperCase()+' 데이터 폴더');label.appendChild(input);row.appendChild(label);
    row.appendChild(button('폴더 찾기',function(){return pick(input);},'soft ed-folder-browse'));
    var exists=data.chamber_path_exists&&e&&data.chamber_path_exists[e.id];row.appendChild(el('span','ed-chamber-folder-status',!paths[ch]?'미지정':exists&&exists[ch]===false?'폴더 연결 확인 필요':''));
    container.appendChild(row);inputs[ch]=input;
  })('dsv'+i);
  return {values:function(){var result={};Object.keys(inputs).forEach(function(ch){result[ch]=inputs[ch].value;});return result;},restore:function(values){Object.keys(inputs).forEach(function(ch){inputs[ch].value=values[ch]||'';});}};
}
function renderFolderSettings(){
  var panel=document.getElementById('equipmentDataFolders');if(!panel)return;panel.textContent='';
  if(!data.slots.some(Boolean)){panel.appendChild(el('p','muted','통합 대시보드에서 설비를 먼저 등록하세요.'));return;}
  data.slots.forEach(function(e,index){if(!e||e.id!==settingsCurrent)return;
    var group=el('section','ed-equipment-folders');group.dataset.equipment=e.id;group.appendChild(el('h3','',e.id+' · '+e.name));panel.appendChild(group);
    var fields=folderFields(group,e,async function(input){var selected=await pickFolder(input.value);if(selected){input.value=selected;folderDrafts.set(e.id,fields.values());}});
    if(folderDrafts.has(e.id))fields.restore(folderDrafts.get(e.id));
    group.addEventListener('input',function(){folderDrafts.set(e.id,fields.values());});
    var status=el('span','ed-folder-save-status'),save=button('저장',async function(){
      if(saving)return;var draft=fields.values();folderDrafts.set(e.id,draft);folderSaving.add(e.id);saving=true;group.querySelectorAll('input,button').forEach(function(n){n.disabled=true;});save.disabled=true;status.textContent='저장 중…';refreshSequence++;
      try{var result=await put('/api/equipment-dashboard/slots/'+index,{id:e.id,name:e.name,chamber_paths:draft});data=Object.assign({},data,result);folderDrafts.delete(e.id);if(loading)await loading;await refresh();}
      catch(error){fields.restore(draft);status.textContent=error.message;}
      finally{saving=false;folderSaving.delete(e.id);save.disabled=false;panel.querySelectorAll('input,button').forEach(function(b){b.disabled=false;});host.querySelectorAll('.ed-edit,.ed-delete,.ed-default input,.ed-favorite').forEach(function(b){b.disabled=false;});}
    },'primary');save.disabled=saving;group.appendChild(save);group.appendChild(status);if(folderSaving.has(e.id))group.querySelectorAll('input,button').forEach(function(n){n.disabled=true;});
  });
}
function modelPicker(container,models,initial,pick,changed,label){
  var box=el('div','ed-model-picker'),select=el('select'),input=el('input'),list=[],labelNode=el('label','ed-model-label',label||'검사 모델');
  select.setAttribute('aria-label',label||'검사 모델');input.setAttribute('aria-label',(label||'검사 모델')+' 경로');input.placeholder='모델 폴더 경로';input.value=initial||'';
  function normalize(path){return String(path||'').trim().replace(/[\\/]+$/,'');}
  function update(models){
    var seen=new Set();list=(models||[]).filter(function(m){var key=m.key||normalize(m.dir);if(!m.dir||seen.has(key))return false;seen.add(key);return true;});
    sync();
  }
  function sync(){
    select.textContent='';var common=el('option','','공통 모델 사용');common.value='';select.appendChild(common);
    var values=list.slice(),path=normalize(input.value);
    if(path&&!values.some(function(m){return normalize(m.dir)===path;}))values.push({name:path.split(/[\\/]/).pop(),dir:input.value});
    var counts=new Map(),indexes=new Map();values.forEach(function(m){counts.set(m.name,(counts.get(m.name)||0)+1);});
    values.forEach(function(m){var index=(indexes.get(m.name)||0)+1;indexes.set(m.name,index);var option=el('option','',String(m.name||'모델')+(counts.get(m.name)>1?' · '+index:''));option.value=m.dir;select.appendChild(option);if(normalize(m.dir)===path)select.value=m.dir;});
    if(!path)select.value='';
  }
  function notify(){if(changed)changed(input.value);}
  select.onchange=function(){input.value=select.value;notify();};input.oninput=function(){sync();notify();};
  labelNode.appendChild(select);box.appendChild(labelNode);
  var row=el('div','ed-model-row');row.appendChild(input);row.appendChild(button('폴더 선택',async function(){try{var selected=await pick(input.value);if(selected){input.value=selected;sync();notify();}}catch(error){feedback.textContent=error.message;}}));
  var feedback=el('span','ed-error');row.appendChild(button('목록 새로고침',async function(){try{feedback.textContent='';var result=await request('/api/equipment-models');update(result.models);}catch(error){feedback.textContent=error.message;}}));
  box.appendChild(row);box.appendChild(feedback);container.appendChild(box);update(models);
  return {value:function(){return input.value.trim();},set:function(path){input.value=path||'';sync();},update:update};
}
var modelDrafts=new Map(),modelSaving=new Set(),modelGeneration=0;
async function renderModelSettings(){
  var panel=document.getElementById('equipmentModels');if(!panel)return;
  var generation=++modelGeneration,selected=settingsCurrent;
  panel.textContent=selected?'모델 목록 조회 중…':'설비를 먼저 등록하세요.';
  if(!selected)return;
  try{
    var result=await request('/api/equipment-models');if(generation!==modelGeneration||selected!==settingsCurrent)return;
    panel.textContent='';
    if(!result.equipments.length){panel.appendChild(el('p','muted','설비를 먼저 등록하세요.'));return;}
    result.equipments.filter(function(e){return e.equipment===selected;}).forEach(function(e){
      var group=el('section','ed-equipment-folders');group.dataset.equipment=e.equipment;
      group.appendChild(el('h3','',e.equipment+' · '+e.name));
      var picker=modelPicker(group,result.models,modelDrafts.has(e.equipment)?modelDrafts.get(e.equipment):e.path,pickFolder,function(path){modelDrafts.set(e.equipment,path);},e.equipment+' 모델 선택');
      var row=el('div','ed-model-row');
      var status=el('p','muted',e.uses_common?'공통 모델 사용'+(e.ready?' · 적용됨':' · 미적용'):e.ready?'설비별 모델 적용됨':'등록된 모델 · 적용 필요');
      async function change(clear){
        if(modelSaving.has(e.equipment))return;modelSaving.add(e.equipment);status.textContent='모델 적용 중…';group.querySelectorAll('button,input,select').forEach(function(n){n.disabled=true;});
        try{
          if(clear||!picker.value())await request('/api/equipment-models/'+encodeURIComponent(e.equipment),{method:'DELETE'});
          else await put('/api/equipment-models/'+encodeURIComponent(e.equipment),{path:picker.value()});
          modelDrafts.delete(e.equipment);
          if(window.FullAnalysis)FullAnalysis.invalidateModel();
          if(typeof forgetOverviewEquipment==='function')forgetOverviewEquipment(e.equipment);
          if(e.equipment===current)invalidateOverviewQuery(true);if(typeof checkModel==='function')checkModel();
          modelSaving.delete(e.equipment);await renderModelSettings();
        }catch(error){status.textContent=error.message;}
        finally{modelSaving.delete(e.equipment);group.querySelectorAll('button,input,select').forEach(function(n){n.disabled=false;});}
      }
      row.appendChild(button('등록·적용',function(){change(false);},'primary'));
      var clear=button('공통 모델 사용',function(){change(true);});clear.disabled=e.uses_common;row.appendChild(clear);
      group.appendChild(row);group.appendChild(status);panel.appendChild(group);
      if(modelSaving.has(e.equipment))group.querySelectorAll('button,input,select').forEach(function(n){n.disabled=true;});
    });
  }catch(error){if(generation===modelGeneration)panel.textContent='모델 목록 조회 실패: '+error.message;}
}
var auxiliaryDrafts=new Map(),auxiliarySaving=new Set(),auxiliaryGeneration=0;
async function renderAuxiliarySettings(){
  var panel=document.getElementById('equipmentAuxiliaryModels');if(!panel)return;
  var generation=++auxiliaryGeneration,selected=settingsCurrent;
  panel.textContent=selected?'보조모델 경로 조회 중…':'설비를 먼저 등록하세요.';
  if(!selected)return;
  panel.textContent='보조모델 경로 조회 중…';
  try{
    var result=await request('/api/equipment-auxiliary-models/'+encodeURIComponent(selected));
    if(generation!==auxiliaryGeneration||selected!==settingsCurrent)return;
    var group=el('section','ed-equipment-folders');group.dataset.equipment=selected;
    var equipment=entry(selected);group.appendChild(el('h3','',selected+' · '+(equipment?equipment.name:'')));
    var initial=auxiliaryDrafts.get(selected)||result.paths||{},inputs={},status=el('p','muted');
    function values(){return {step_time:inputs.step_time.value.trim(),cylinder:inputs.cylinder.value.trim()};}
    [['step_time','스텝 소요시간'],['cylinder','실린더']].forEach(function(item){
      var row=el('div','ed-model-row'),label=el('label','',item[1]),input=el('input');inputs[item[0]]=input;
      input.name=item[0];input.value=initial[item[0]]||'';input.placeholder='공통: '+((result.defaults||{})[item[0]]||'기본 경로');input.setAttribute('aria-label',selected+' '+item[1]+' 보조모델 경로');
      label.style.cssText='display:flex;align-items:center;gap:10px;flex:1;min-width:0';input.style.cssText='flex:1;min-width:0';label.appendChild(input);row.appendChild(label);
      input.oninput=function(){auxiliaryDrafts.set(selected,values());};
      row.appendChild(button('폴더 선택',async function(){try{var path=await pickFolder(input.value);if(path){input.value=path;auxiliaryDrafts.set(selected,values());}}catch(error){status.textContent=error.message;}}));group.appendChild(row);
    });
    var save=button('저장',async function(){
      if(auxiliarySaving.has(selected))return;var draft=values();auxiliaryDrafts.set(selected,draft);auxiliarySaving.add(selected);
      group.querySelectorAll('input,button').forEach(function(node){node.disabled=true;});status.textContent='보조모델 경로 저장 중…';
      try{
        await put('/api/equipment-auxiliary-models/'+encodeURIComponent(selected),draft);auxiliaryDrafts.delete(selected);
        if(typeof forgetOverviewEquipment==='function')forgetOverviewEquipment(selected);
        if(selected===current&&typeof invalidateOverviewQuery==='function')invalidateOverviewQuery(true);
        if(window.FullAnalysis)FullAnalysis.invalidateModel();
        status.textContent='저장 완료 · 다음 검사부터 선택한 설비에 적용됩니다.';
      }catch(error){status.textContent=error.message;}
      finally{auxiliarySaving.delete(selected);group.querySelectorAll('input,button').forEach(function(node){node.disabled=false;});if(selected===settingsCurrent&&!group.isConnected)renderAuxiliarySettings();}
    },'primary');group.appendChild(save);group.appendChild(status);
    if(auxiliarySaving.has(selected))group.querySelectorAll('input,button').forEach(function(node){node.disabled=true;});
    panel.replaceChildren(group);
  }catch(error){if(generation===auxiliaryGeneration&&selected===settingsCurrent)panel.textContent='보조모델 경로 조회 실패: '+error.message;}
}

async function refresh(options){
  if(loading){if(initialized&&settingsActive()){renderFolderSettings();renderModelSettings();renderAuxiliarySettings();}return loading;}
  var token=++refreshSequence;loading=(async function(){
    try{
      var result=await request('/api/equipment-dashboard');if(token!==refreshSequence)return;
      data=result;initialized=true;if(!entry(current))current=data.default_equipment;render();message('');
      var statusWork=Promise.all(data.slots.filter(Boolean).map(async function(e){
        try{var result=await request('/api/overview?range=1h&scale=day&score_model=integrated&equipment='+encodeURIComponent(e.id));if(token!==refreshSequence)return;statuses.set(e.id,result);errors.delete(e.id);updateDashboardStatuses();}
        catch(error){if(token!==refreshSequence)return;statuses.delete(e.id);errors.set(e.id,error.message);updateDashboardStatuses();}
      }));
      // Prepare history, displayed scores and chamber status before Overview opens.
      await statusWork;
    }catch(error){if(token===refreshSequence)message('설비 목록 조회 실패: '+error.message);}
    finally{loading=null;}
  })();return loading;
}
async function setDefault(id){
  if(saving)return;saving=true;render();var failure='';
  try{var result=await put('/api/equipment-dashboard/default',{equipment:id});data=Object.assign({},data,result);}
  catch(error){failure=error.message;}
  finally{saving=false;render();if(failure)message(failure);}
}
async function setFavorite(id,value){
  if(saving)return;saving=true;refreshSequence++;render();
  var failure='';
  try{var result=await put('/api/equipment-dashboard/favorites/'+encodeURIComponent(id),{favorite:value});data=Object.assign({},data,result);}
  catch(error){failure=error.message;}
  finally{saving=false;render();if(failure)message(failure);}
}
async function removeEquipment(index){
  var old=data.slots[index];if(saving||!old)return;
  var failure='';saving=true;refreshSequence++;render();
  try{
    var result=await request('/api/equipment-dashboard/slots/'+index+'?equipment='+encodeURIComponent(old.id),{method:'DELETE'});
    data=Object.assign({},data,result);statuses.delete(old.id);errors.delete(old.id);
    if(typeof forgetOverviewEquipment==='function')forgetOverviewEquipment(old.id);
    if(current===old.id){sequence++;current='';invalidateOverviewQuery(true);SC_SENSOR_VIEW_STATE=null;CHK_CH={};CHK_RC={};_checksSig='';curRecipe='all';}
    render();if(loading)await loading;await refresh();
  }catch(error){failure=error.message;}
  finally{saving=false;render();if(failure)message(failure);}
}
function register(index){
  if(saving||!initialized)return;
  var picking=false;var old=data.slots[index],dialog=el('dialog','ed-dialog'),form=el('form');form.method='dialog';dialog.setAttribute('aria-label','설비 등록');
  form.appendChild(el('h2','',old?'설비 등록 정보 수정':'설비 등록 · SLOT '+String(index+1).padStart(2,'0')));
  var idLabel=el('label','','설비 ID'),id=el('input');id.name='equipment';id.required=true;id.maxLength=64;id.pattern='[A-Za-z0-9][A-Za-z0-9_.-]{0,63}';id.placeholder='예: WUK370A';id.value=old?old.id:'';id.autocomplete='off';idLabel.appendChild(id);form.appendChild(idLabel);
  form.appendChild(el('p','muted','검사 로그의 설비 ID와 동일하게 입력하세요.'));
  var nameLabel=el('label','','설비명 (선택)'),name=el('input');name.name='name';name.required=false;name.maxLength=80;name.placeholder='예: 세정 설비 1';name.value=old?old.name:'';nameLabel.appendChild(name);form.appendChild(nameLabel);
  form.appendChild(el('p','muted','DSV1~DSV6 데이터 폴더를 각각 지정하세요. 미지정 챔버는 검사하지 않습니다.'));
  async function browse(initial){
    picking=true;
    await new Promise(function(resolve){dialog.addEventListener('close',resolve,{once:true});dialog.close();});
    try{return await pickFolder(initial);}
    finally{picking=false;dialog.showModal();}
  }
  var fields=folderFields(form,old,async function(input){var selected=await browse(input.value);if(selected)input.value=selected;input.focus();});
  var modelHost=el('section','ed-registration-model');modelHost.appendChild(el('h3','','검사 모델'));form.appendChild(modelHost);
  var modelStatus=el('p','muted','모델 목록 조회 중…');modelHost.appendChild(modelStatus);
  var picker=null,assigned=null,modelLoaded=false,registered=false,auxiliaryLoaded=!old,auxiliaryOriginal={step_time:'',cylinder:''},auxiliaryInputs={};
  var auxiliaryHost=el('section','ed-registration-auxiliary');auxiliaryHost.appendChild(el('h3','','보조모델'));form.appendChild(auxiliaryHost);
  auxiliaryHost.appendChild(el('p','muted','스텝 소요시간·실린더 모델 폴더를 각각 지정하세요. DSV별 모델은 DSV1~DSV6 상위 폴더를 선택합니다. 비우면 공통 보조모델을 사용합니다.'));
  var auxiliaryStatus=el('p','muted',old?'보조모델 경로 조회 중…':'');auxiliaryHost.appendChild(auxiliaryStatus);
  [['step_time','스텝 소요시간'],['cylinder','실린더']].forEach(function(item){
    var row=el('div','ed-model-row'),label=el('label','',item[1]),input=el('input');input.name='aux_'+item[0];input.placeholder='공통 보조모델 사용';input.setAttribute('aria-label','설비 등록 '+item[1]+' 보조모델 경로');input.disabled=!!old;label.appendChild(input);row.appendChild(label);auxiliaryInputs[item[0]]=input;
    row.appendChild(button('폴더 선택',async function(){try{var selected=await browse(input.value);if(selected)input.value=selected;}catch(e){auxiliaryStatus.textContent=e.message;}}));auxiliaryHost.appendChild(row);
  });
  function auxiliaryValues(){return {step_time:auxiliaryInputs.step_time.value.trim(),cylinder:auxiliaryInputs.cylinder.value.trim()};}
  function readyToSave(){save.disabled=!(modelLoaded&&auxiliaryLoaded&&setupLoaded)||saving;}
  async function loadRegistrationAuxiliary(){
    if(!old){auxiliaryLoaded=true;readyToSave();return;}
    auxiliaryLoaded=false;readyToSave();auxiliaryRetry.hidden=true;auxiliaryRetry.disabled=true;
    auxiliaryHost.querySelectorAll('input,button').forEach(function(n){n.disabled=true;});
    try{
      var result=await request('/api/equipment-auxiliary-models/'+encodeURIComponent(old.id));auxiliaryOriginal=result.paths||{step_time:'',cylinder:''};
      Object.keys(auxiliaryInputs).forEach(function(kind){auxiliaryInputs[kind].value=auxiliaryOriginal[kind]||'';});auxiliaryLoaded=true;auxiliaryStatus.textContent='';
    }catch(e){auxiliaryStatus.textContent='보조모델 경로 조회 실패: '+e.message;auxiliaryRetry.hidden=false;}
    finally{auxiliaryHost.querySelectorAll('input,button').forEach(function(n){n.disabled=false;});readyToSave();}
  }
  var auxiliaryRetry=button('보조모델 경로 다시 불러오기',loadRegistrationAuxiliary);auxiliaryRetry.hidden=true;auxiliaryHost.appendChild(auxiliaryRetry);
  var setupLoaded=false,setupSupported=false,setupState=null;
  var progress=el('p','ed-setup-progress');progress.setAttribute('role','status');progress.setAttribute('aria-live','polite');form.appendChild(progress);
  function showSetup(state){setupState=state;if(!state)return;var labels={registration:'설비 정보',model:'검사 모델',auxiliary:'보조모델',finalize:'화면 반영'};progress.textContent=Object.keys(labels).map(function(key){return labels[key]+': '+(state.completed.includes(key)?'완료':state.step===key?'확인 필요':'대기');}).join(' · ');if(state.status!=='complete'){save.textContent='이어서 저장';error.textContent=state.error||'미완료 설정이 있습니다. 입력값을 확인하고 이어서 저장하세요.';}if(state.completed.includes('registration'))id.readOnly=true;}
  var error=el('p','ed-error');error.setAttribute('role','alert');form.appendChild(error);var actions=el('div','ed-actions');actions.appendChild(button('취소',function(){dialog.close();}));var save=button('설비 등록',null,'primary');save.type='submit';actions.appendChild(save);form.appendChild(actions);
  async function loadRegistrationModels(){
    modelLoaded=false;save.disabled=true;retry.disabled=true;retry.hidden=true;modelStatus.textContent='모델 목록 조회 중…';
    try{
      var result=await request('/api/equipment-models');
      assigned=(result.equipments||[]).find(function(e){return old&&e.equipment===old.id;})||null;
      if(picker)picker.update(result.models);
      else picker=modelPicker(modelHost,result.models,assigned&&assigned.path||'',browse,null,'설비 등록 모델 선택');
      modelLoaded=true;modelStatus.textContent=assigned&&!assigned.uses_common?(assigned.ready?'설비별 모델 적용됨':'등록된 모델 · 저장 시 적용'):'자동으로 찾은 모델을 선택하세요. 선택하지 않으면 공통 모델을 사용합니다.';
      readyToSave();
    }catch(e){modelStatus.textContent='모델 목록 조회 실패: '+e.message;retry.hidden=false;}
    finally{retry.disabled=false;}
  }
  var retry=button('모델 목록 다시 불러오기',loadRegistrationModels);retry.hidden=true;modelHost.appendChild(retry);
  form.onsubmit=async function(event){
    event.preventDefault();if(!modelLoaded||!auxiliaryLoaded||saving)return;
    saving=true;refreshSequence++;save.disabled=true;error.textContent='';
    form.querySelectorAll('input,button,select').forEach(function(n){n.disabled=true;});
    try{
      if(setupSupported){
        var desired=Object.assign({id:id.value,name:name.value,chamber_paths:fields.values(),model_path:picker.value()},auxiliaryValues());
        progress.textContent='설비 정보 · 검사 모델 · 보조모델 저장 중…';
        var completed=await put('/api/equipment-setup/'+index,desired);
        data=Object.assign({},data,completed);registered=true;showSetup(completed.setup);
        if(window.FullAnalysis)FullAnalysis.invalidateModel();
        if(old&&typeof forgetOverviewEquipment==='function')forgetOverviewEquipment(old.id);
        if(old&&current===old.id){current='';invalidateOverviewQuery(true);}
        dialog.close();render();if(loading)await loading;await refresh();return;
      }
      var result=await put('/api/equipment-dashboard/slots/'+index,{id:id.value,name:name.value,chamber_paths:fields.values()});
      data=Object.assign({},data,result);registered=true;id.readOnly=true;render();var identifier=data.slots[index].id,path=picker.value();
      modelStatus.textContent='설비 저장 완료 · 모델 적용 중…';
      if(path){
        if(!assigned||assigned.equipment!==identifier||assigned.path!==path||!assigned.ready)await put('/api/equipment-models/'+encodeURIComponent(identifier),{path:path});
      }else if(!assigned||assigned.equipment!==identifier||!assigned.uses_common)await request('/api/equipment-models/'+encodeURIComponent(identifier),{method:'DELETE'});
      assigned={equipment:identifier,path:path,ready:!!path,uses_common:!path};
      var auxiliary=auxiliaryValues();
      if((old&&old.id!==identifier)||auxiliary.step_time!==(auxiliaryOriginal.step_time||'')||auxiliary.cylinder!==(auxiliaryOriginal.cylinder||'')){
        modelStatus.textContent='설비 저장 완료 · 보조모델 경로 저장 중…';
        var auxiliaryResult=await put('/api/equipment-auxiliary-models/'+encodeURIComponent(identifier),auxiliary);auxiliaryOriginal=auxiliaryResult.paths||auxiliary;
      }
      if(window.FullAnalysis)FullAnalysis.invalidateModel();
      if(old&&typeof forgetOverviewEquipment==='function')forgetOverviewEquipment(old.id);
      if(old&&current===old.id){current='';invalidateOverviewQuery(true);}
      dialog.close();render();if(loading)await loading;await refresh();
    }catch(e){if(setupSupported){
      if(e.registry){data=Object.assign({},data,e.registry);render();}
      if(e.setup){showSetup(e.setup);error.textContent+=' · '+e.message;}
      else{error.textContent='저장 상태를 확인하는 중…';try{var saved=await request('/api/equipment-setup/'+index);if(saved.registry){data=Object.assign({},data,saved.registry);render();}if(saved.setup)showSetup(saved.setup);else error.textContent='응답을 받지 못했습니다. 같은 입력값으로 다시 저장하면 완료된 설정은 확인 후 재사용합니다.';}catch(ignore){error.textContent='서버 연결이 끊겼습니다. 입력값은 유지됩니다. 연결 후 다시 저장하세요.';}}
    }else if(e.code==='equipment_exists'&&e.registry){data=Object.assign({},data,e.registry);initialized=true;render();error.textContent=e.message;modelStatus.textContent='취소로 닫은 뒤 표시된 기존 설비의 등록 정보 수정 또는 설비 삭제를 사용하세요.';}else{error.textContent=(registered?'설비 정보는 저장되었습니다. 검사 모델·보조모델 설정을 완료하지 못했습니다: ':'')+e.message;modelStatus.textContent='검사 모델과 보조모델 경로를 확인하고 설비 등록을 다시 누르세요.';}}
    finally{saving=false;form.querySelectorAll('input,button,select').forEach(function(n){n.disabled=false;});readyToSave();render();}
  };
  dialog.appendChild(form);document.body.appendChild(dialog);dialog.addEventListener('close',function(){if(!picking)dialog.remove();});dialog.showModal();id.focus();
  var recovered=null;
  function restoreSetup(){
    if(setupSupported&&recovered){var draft=recovered.desired;id.value=draft.id;name.value=draft.name;fields.restore(draft.chamber_paths||{});if(picker)picker.set(draft.model_path||'');Object.keys(auxiliaryInputs).forEach(function(kind){auxiliaryInputs[kind].value=draft[kind]||'';});showSetup(recovered);}
    readyToSave();
  }
  async function readSetup(){
    setupLoaded=false;readyToSave();setupRetry.hidden=true;
    try{var result=await request('/api/equipment-setup/'+index);setupSupported=result.supported===true;recovered=result.setup||null;setupLoaded=true;}
    catch(e){if(e.status===404){setupSupported=false;setupLoaded=true;}else{error.textContent='저장 상태를 확인하지 못했습니다. 다시 확인 후 저장하세요.';setupRetry.hidden=false;}}
  }
  var setupRetry=button('저장 상태 다시 확인',async function(){await readSetup();restoreSetup();});setupRetry.hidden=true;actions.prepend(setupRetry);
  Promise.all([loadRegistrationModels(),loadRegistrationAuxiliary(),readSetup()]).then(restoreSetup);
}
async function openEquipment(id,chamber){
  await ready;if(id&&!entry(id))return;
  if(current===id&&opened&&!chamber){if(snapshotController)return;heading();switchView('overview');if(typeof refreshOverviewAuto==='function')refreshOverviewAuto();if(window.OverviewPersistence)OverviewPersistence.markActive(id);renderFavorites();return;}
  if(id&&!statuses.has(id)){switchView('equipment-dashboard');message(errors.get(id)||'챔버별 상태 조회 중…');return;}
  var token=++sequence;cancelRestore();
  var changed=current!==id,restored=null,loadStored=changed||!opened;
  if(changed&&current&&typeof stashOverviewEquipment==='function')stashOverviewEquipment(current);
  current=id;opened=!!id;heading();
  if(typeof pfxRenderAll==='function')pfxRenderAll(true);
  if(typeof refreshOverviewAuto==='function')refreshOverviewAuto();
  if(chamber)preferredChamber=String(chamber).toLowerCase();else if(changed)preferredChamber='';
  if(typeof syncManualInspectButton==='function')syncManualInspectButton();
  if(typeof pollProgress==='function')pollProgress();
  if(changed){invalidateOverviewQuery(true);if(typeof resetOverviewOptions==='function')resetOverviewOptions();SC_SENSOR_VIEW_STATE=null;CHK_CH={};CHK_RC={};_checksSig='';curRecipe='all';}
  // Show Overview only after the full data preparation and saved view are ready.
  if(loadStored&&overviewIsActive())switchView('equipment-dashboard');
  var waitingView=document.querySelector('.view.active');
  var restoreGeneration=OVERVIEW_GENERATION,restoreOptions=OVERVIEW_OPTIONS_SEQ,restorePeriod=overviewPeriodKey();
  var storedController=new AbortController();if(loadStored){snapshotController=storedController;updateDashboardStatuses();}
  function acceptStored(){return !storedController.signal.aborted&&token===sequence&&current===id&&restoreGeneration===OVERVIEW_GENERATION&&restoreOptions===OVERVIEW_OPTIONS_SEQ&&restorePeriod===overviewPeriodKey();}
  if(loadStored&&window.OverviewPersistence)await OverviewPersistence.load(id,acceptStored,storedController.signal);
  if(snapshotController===storedController)snapshotController=null;updateDashboardStatuses();
  if(!acceptStored())return;
  if(document.querySelector('.view.active')!==waitingView){opened=false;return;}
  if(loadStored&&typeof restoreOverviewEquipment==='function')restored=restoreOverviewEquipment(id);
  if(changed&&!restored&&typeof TAB_VIEW_POSITIONS!=='undefined')delete TAB_VIEW_POSITIONS['view-overview'];
  switchView('overview');
  if(restored){
    var restoredPeriod=overviewPeriodKey(),restoredGeneration=OVERVIEW_GENERATION,restoredOptions=OVERVIEW_OPTIONS_SEQ;
    await restored();
    if(token!==sequence||current!==id||restoredPeriod!==overviewPeriodKey()||restoredGeneration!==OVERVIEW_GENERATION||restoredOptions!==OVERVIEW_OPTIONS_SEQ){
      if(window.OverviewPersistence&&OverviewPersistence.releaseMemory)OverviewPersistence.releaseMemory(id);return;
    }
    if(window.OverviewPersistence)await OverviewPersistence.hydrate(id);if(token!==sequence||current!==id)return;
  }
  // Old Overview snapshots can contain shared filter dates. Equipment-owned
  // options take precedence after the snapshot has finished restoring.
  if(typeof pfxRenderAll==='function')pfxRenderAll();
  if(window.OverviewPersistence)OverviewPersistence.markActive(id);
  if(!id)return;
  if(chamber&&typeof OVERVIEW_OPTIONS_READY!=='undefined'&&OVERVIEW_OPTIONS_READY){Object.keys(CHK_CH).forEach(function(c){CHK_CH[c]=c===String(chamber).toLowerCase();});renderChecks();onCheckChange();}
  renderFavorites();
}
async function openCurrent(){
  await ready;if(snapshotController)return;
  // Menu navigation resumes the existing Overview, rather than opening the
  // default equipment again and clearing its filters, plots and selections.
  var hasSession=opened||(typeof OV!=='undefined'&&OV)||(typeof OVERVIEW_OPTIONS_READY!=='undefined'&&OVERVIEW_OPTIONS_READY)||(typeof OVERVIEW_QUERY_READY!=='undefined'&&OVERVIEW_QUERY_READY)||(typeof OVERVIEW_OPTIONS_PENDING!=='undefined'&&OVERVIEW_OPTIONS_PENDING);
  if(entry(current)&&hasSession){opened=true;heading();switchView('overview');if(typeof refreshOverviewAuto==='function')refreshOverviewAuto();renderFavorites();return;}
  return openEquipment(entry(current)?current:data.default_equipment);
}
render();
var startupMeta=window.OverviewPersistence?OverviewPersistence.startup():Promise.resolve('');
var ready=refresh({startup:startupMeta});
var startupReady=ready.then(async function(){
  if(!window.OverviewPersistence)return;var token=sequence;
  var previous=await startupMeta;
  // Remember the last equipment without navigating when status preparation finishes.
  // Its saved Overview is restored only after an explicit menu/card click.
  if(previous&&token===sequence&&!opened&&entry(previous)){current=previous;renderFavorites();}
});
window.EquipmentDashboard={cancelRestore:cancelRestore,settingsEquipment:function(){return settingsCurrent;},selectSettingsEquipment:selectSettingsEquipment,equipment:function(){return current;},takePreferredChamber:function(){var chamber=preferredChamber;preferredChamber='';return chamber;},refresh:refresh,open:openEquipment,openCurrent:openCurrent,syncFavorites:renderFavorites,openDefault:async function(){await ready;return openEquipment(data.default_equipment);},ready:startupReady};
setInterval(function(){if(active())refresh();},60000);
})();
