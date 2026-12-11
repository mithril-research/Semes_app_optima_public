from pathlib import Path
from playwright.sync_api import sync_playwright
s=(Path(__file__).resolve().parents[1]/'src/app/static/index.html').read_text()
def fn(name):
 start=s.index('function '+name+'(');end=s.find('\nfunction ',start+1);return s[start:end]
with sync_playwright() as p:
 b=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
 page=b.new_page();page.set_content('<div id="host"></div>')
 page.add_script_tag(content='function esc(s){return String(s);} function flr2(n){return Number(n).toFixed(2);}'+ '\n'+fn('sensorBarDisplay')+ '\n'+fn('renderSensorBars')+ '\n'+fn('renderTcnContributions'))
 result=page.evaluate('''()=>{var h=document.getElementById('host');renderTcnContributions(h,'', {inspection_ratio:1.5,inspection_score:12,inspection_threshold:8,total_ratio:1.5,contribution_available:true,sigma:2.25,diagnostic_sensors:[{index:0,sensor:'A',score:.99999,ratio:.99999},{index:1,sensor:'B',score:1.00001,ratio:1.00001},{index:2,sensor:'C',score:null,ratio:null}],sensors:[{sensor:'wrong',score:9}]},{});var bs=[...h.querySelectorAll('button')];return {text:h.textContent,colors:bs.map(b=>b.lastElementChild.style.color),titles:bs.map(b=>b.title),widths:bs.map(b=>b.children[1].firstElementChild.style.width)};}''')
 assert '2.25' in result['text'] and '자료 없음' in result['text'] and 'wrong' not in result['text'],result
 assert result['colors']==['rgb(224, 138, 47)','rgb(225, 20, 20)','rgb(148, 163, 184)'],result
 assert result['widths']==['50%','50%','0%'],result
 print(result);b.close()
