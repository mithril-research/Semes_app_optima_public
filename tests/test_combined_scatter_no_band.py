"""Dense combined scatters must not look like filled bands, especially in dark mode."""
from pathlib import Path
import re
from tests.test_all_sensor_disk_cache import page


def test_dense_combined_scatter_has_no_band_in_either_theme_and_focus_reveals_one_stem(page):
    root=Path(__file__).resolve().parents[1]
    head=(root/'src/app/static/index.html').read_text().split('</head>',1)[0]
    page.add_style_tag(content='\n'.join(re.findall(r'<style[^>]*>([\s\S]*?)</style>',head)))
    page.evaluate('''async()=>{
      var seed=waferHistory[0],sample=rows[seed.wafer_id];waferHistory=[];
      for(var i=0;i<4000;i++){var p=Object.assign({},seed,{chamber:'dsv4',wafer_id:'green-'+i});waferHistory.push(p);rows[p.wafer_id]=Object.assign({},sample,{wid:p.wafer_id});}
      var s=FullAnalysis.state;s.model='fixture';s.sensors=['T_950'];s.sensorInitialized=true;s.stat='combined';
      window.requestIdleCallback=fn=>setTimeout(fn,60000);
      FullAnalysis.setSelection({analysis:{points:waferHistory}},'fixture');await FullAnalysis.init();FullAnalysis.utils.cancelBackgroundQuery();
    }''')
    page.wait_for_selector('.fa-range-mean')
    first=page.locator('.fa-range-wafer').first
    for theme in ['light','dark']:
        page.evaluate('(theme)=>document.documentElement.dataset.theme=theme',theme)
        assert page.evaluate('''()=>{
          var groups=Array.from(document.querySelectorAll('.fa-range-wafer'));
          return groups.length===1280&&groups.every(g=>getComputedStyle(g.querySelector('.fa-range-stem')).strokeOpacity==='0'&&g.querySelectorAll('[data-stat]').length===3);
        }''')
        assert page.evaluate('''()=>Array.from(document.querySelectorAll('.fa-plot-bounds,.fa-selection-region')).every(r=>getComputedStyle(r).fill==='none'&&getComputedStyle(r).stroke==='none')''')
        assert page.evaluate('''()=>Array.from(document.querySelectorAll('.fa-row,.fa-chart-scroll')).every(e=>{var s=getComputedStyle(e);return s.backgroundColor==='rgba(0, 0, 0, 0)'&&s.borderTopWidth==='0px'&&s.borderRadius==='0px'&&s.boxShadow==='none';})''')
        first.focus()
        assert first.locator('.fa-range-stem').evaluate('(e)=>Number(getComputedStyle(e).strokeOpacity)') > .8
        assert page.evaluate("Array.from(document.querySelectorAll('.fa-range-stem')).filter(e=>Number(getComputedStyle(e).strokeOpacity)>0).length") == 1
        first.evaluate('(e)=>e.blur()')
    assert not page.evaluate('diskErrors')
