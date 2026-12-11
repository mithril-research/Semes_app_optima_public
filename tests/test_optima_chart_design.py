"""The OPTIMA waveform language preserves values, gaps and readable theme states."""
import re
from pathlib import Path
from tests.test_all_sensor_disk_cache import page


def mount_wave(page, bands=True):
    source=Path('src/app/static/index.html').read_text()
    page.add_style_tag(content=re.search(r'<style>([\s\S]*?)</style>',source).group(1))
    helpers=re.search(r'^const esc = .+;$',source,re.M).group(0)+'\n'+source[source.index('function stepGuides('):source.index('// 센서 그래프 뷰',source.index('function stepGuides('))]
    helpers+=source[source.index('function excludedStepShade('):source.index('// ★ 문제 스텝 요약',source.index('function drawSensorChart('))]
    page.add_script_tag(content=helpers)
    page.evaluate('''bands=>{
      const host=document.createElement('div');host.id='quality-wave';host.style.width='720px';document.body.append(host);
      window.waveData={name:'Example temperature',actual:[1,2,3,4,5,6,null,7,6,5,4,3],expected:[1,1,2,3,4,5,5,6,5,4,3,2],t:Array.from({length:12},(_,i)=>i),cum:Array.from({length:12},(_,i)=>i*.1),steps:[{i:0,step:1},{i:6,step:2}],_score:1.4};
      if(bands){waveData.band_lo=waveData.expected.map(v=>v-.3);waveData.band_hi=waveData.expected.map(v=>v+.3);waveData.band_lo[6]=null;}
      window.beforeWave=JSON.stringify(waveData);drawSensorChart(host,waveData);
    }''',bands)


def test_wave_keeps_gaps_and_uses_only_supplied_normal_band(page):
    mount_wave(page)
    assert page.locator('#quality-wave .optima-normal-band').count()==2
    assert page.evaluate("document.querySelector('#quality-wave .optima-signal').getAttribute('d').match(/M/g).length")==2
    assert page.evaluate('JSON.stringify(waveData)===beforeWave')
    assert 'NaN' not in page.locator('#quality-wave svg').inner_html()
    assert page.locator('#quality-wave .optima-wave-key').inner_text().split()==['실제','기대','모델','정상범위']
    for theme in ['light','dark']:
        page.evaluate('theme=>document.documentElement.dataset.theme=theme',theme)
        assert page.locator('#quality-wave .optima-signal').evaluate("e=>getComputedStyle(e).stroke") != page.locator('#quality-wave .optima-reference').evaluate("e=>getComputedStyle(e).stroke")
        assert '6' in page.locator('#quality-wave .optima-reference').evaluate("e=>getComputedStyle(e).strokeDasharray")
    assert page.evaluate('JSON.stringify(waveData)===beforeWave')


def test_wave_tooltip_layout_and_missing_actual_are_truthful(page):
    mount_wave(page)
    svg=page.locator('#quality-wave svg');rect=svg.bounding_box()
    # Index 6 has no actual value. The expected marker remains distinguishable.
    svg.hover(position={'x':rect['width']*(50+(1100-50-16)*6/11)/1100,'y':rect['height']*.5})
    tip=page.locator('#quality-wave .optima-wave-tooltip')
    assert tip.evaluate('e=>e.style.opacity')=='1'
    assert tip.locator('.optima-tip-values>div').first.inner_text().split()==['실제','자료','없음']
    assert tip.locator('.reference strong').inner_text()=='5.000'
    assert page.evaluate('JSON.stringify(waveData)===beforeWave')
    assert tip.evaluate('e=>{const a=e.getBoundingClientRect(),b=e.parentNode.getBoundingClientRect();return a.left>=b.left&&a.right<=b.right+1&&a.top>=b.top&&a.bottom<=b.bottom+1;}')


def test_no_normal_range_is_fabricated_when_bounds_are_missing(page):
    mount_wave(page,False)
    assert page.locator('#quality-wave .optima-normal-band').count()==0
    assert '정상범위' not in page.locator('#quality-wave .optima-wave-key').inner_text()


def test_motion_runs_once_and_respects_reduced_motion(page):
    mount_wave(page)
    assert page.locator('#quality-wave svg').evaluate("e=>e.classList.contains('optima-animate')")
    before=page.locator('#quality-wave .optima-signal').get_attribute('d')
    page.evaluate("drawSensorChart(document.getElementById('quality-wave'),waveData)")
    assert not page.locator('#quality-wave svg').evaluate("e=>e.classList.contains('optima-animate')")
    assert page.locator('#quality-wave .optima-signal').get_attribute('d')==before
    assert page.evaluate("document.getElementById('quality-wave')._optimaMotionSeen instanceof WeakSet")
    page.emulate_media(reduced_motion='reduce')
    page.evaluate("drawSensorChart(document.getElementById('quality-wave'),Object.assign({},waveData))")
    assert not page.locator('#quality-wave svg').evaluate("e=>e.classList.contains('optima-animate')")
    assert page.locator('#quality-wave .optima-signal').evaluate("e=>getComputedStyle(e).animationName")=='none'
    assert page.evaluate('JSON.stringify(waveData)===beforeWave')


def test_anomaly_emphasis_blinks_three_times_then_returns_to_static_shading(page):
    mount_wave(page)
    target=page.locator('#quality-wave .optima-anomaly-emphasis').first
    assert target.count()==1
    assert target.locator('path').get_attribute('fill')=='#dc2626'
    assert target.evaluate("e=>getComputedStyle(e).animationName")=='optima-anomaly-blink'
    assert target.evaluate("e=>getComputedStyle(e).animationIterationCount")=='3'
    opacity=target.evaluate('''e=>{
      const a=e.getAnimations()[0];a.pause();a.currentTime=0;
      const start=Number(getComputedStyle(e).opacity);a.currentTime=500;
      const dim=Number(getComputedStyle(e).opacity);a.currentTime=3000;
      return [start,dim,Number(getComputedStyle(e).opacity)];
    }''')
    assert opacity[0]==opacity[2]==1 and opacity[1]<.2
    assert page.evaluate('JSON.stringify(waveData)===beforeWave')
    page.evaluate("drawSensorChart(document.getElementById('quality-wave'),waveData)")
    assert target.evaluate("e=>getComputedStyle(e).animationName")=='none'
    page.emulate_media(reduced_motion='reduce')
    page.evaluate("drawSensorChart(document.getElementById('quality-wave'),Object.assign({},waveData))")
    assert target.evaluate("e=>getComputedStyle(e).animationName")=='none'
