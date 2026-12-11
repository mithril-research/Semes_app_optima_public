import json
import re
from pathlib import Path
from playwright.sync_api import sync_playwright


def test_raw_boundary_scatter_detail_bars_and_offline_cards(tmp_path):
    source=Path('src/app/static/index.html').read_text()
    scripts=re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',source)
    # Parse every shipped script, then run the actual presentation functions.
    helpers=source[source.index("var INTEGRATED_SCORE_MODE="):source.index("var SC_SENSOR_VIEW_STATE=")]
    def fn(name):
        start=source.index('function '+name+'(');end=source.find('\nfunction ',start+1)
        return source[start:end]
    js="function esc(s){return String(s);} function stepTimeDetails(c){return c.stage_details||c.step_details||[];}"
    js+='\n'+helpers+'\n'+fn('scatterModelPoint')+'\n'+fn('flr2')
    js+='\n'+fn('sensorBarDisplay')+'\n'+fn('renderSensorBars')+'\n'+fn('renderCylinderChannels')
    js+='\n'+fn('auxiliarySensorItems')+'\n'+fn('renderDetailAuxiliary')
    js+="\nfunction renderAuxiliaryDetail(host,item){renderCylinderChannels(host,(item._children||[]).map(row=>row._aux),item._aux);}"
    from src.app.export_html import build_export_html
    from test_overview_score_models import row
    with sync_playwright() as p:
        b=p.firefox.launch(executable_path='/tmp/semes-optima-browsers/firefox-1555/firefox/firefox',headless=True)
        page=b.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content('<div id="host"></div>')
        page.evaluate('(s)=>{new Function(s);}', '\n'.join(scripts))
        page.add_script_tag(content=js)
        result=page.evaluate('''()=>{
          let results=[];
          function c(raw){return {available:true,ratio:raw,raw_ratio:raw,normalized_ratio:raw,scaling_applied:true,feature_names:['C1'],step_sensor_details:[{sensor:'C1',step:1,ratio:raw,raw:[1,2],golden:[1,1]}],channel_contributions:[{sensor:'C1',step:1,component:'shape',raw_ratio:raw,normalized_ratio:raw}]};}
          for(let mode of ['val-search','normal-calibration'])for(let raw of [.9996,1,1.0004]){
            let cy=c(raw),components={cylinder:cy,tcn:{available:true,ratio:.4,scaling_applied:true,normalized_ratio:.4},step_time:{available:true,ratio:.5,scaling_applied:true,normalized_ratio:.5}};
            cy.calibration_mode=mode;let point={score_components:components},single=scatterModelPoint(point,'cylinder'),combined=integratedPoint(point,false),host=document.getElementById('host');
            renderDetailAuxiliary(host,components,'');let cylinder=host.querySelector('[data-model=cylinder]'),bar=cylinder.querySelector('button');
            results.push({mode,raw,verdict:single.verdict,band:single.band,integrated:combined.verdict,score:combined.ratio,bar:bar.lastElementChild.style.color,detail:cylinder.querySelector('.detail-auxiliary-status').textContent,formatted:bar.lastElementChild.textContent});
            components.tcn.normalized_ratio=1;
            if(integratedPoint({score_components:components},false).verdict!=='NG')throw Error('TCN exact one must remain NG');
            components.tcn.normalized_ratio=.4;components.step_time.normalized_ratio=1;
            if(integratedPoint({score_components:components},false).verdict!=='NG')throw Error('StepTime exact one must remain NG');
          }
          for(let [raw,normalized,expected] of [[1,2,'OK'],[1.0004,.9,'NG']]){let cy=c(raw);cy.normalized_ratio=normalized;let point=scatterModelPoint({score_components:{cylinder:cy}},'cylinder');if(point.verdict!==expected||point.ratio!==normalized)throw Error('raw/normalized separation');}
          let cy=c(1);cy.raw_ratio_infinite=true;cy.ratio_infinite=true;cy.normalized_ratio_infinite=true;
          if(integratedPoint({score_components:{cylinder:cy}},false).verdict!=='NG')throw Error('infinite remains NG');
          return results;
        }''')
        for r in result:
            expected='NG' if r['raw']>1 else 'OK'
            assert r['verdict']==r['integrated']==expected,r
            assert r['score']==r['raw'] and r['formatted']=='1.00',r
            assert r['bar']==('rgb(225, 20, 20)' if expected=='NG' else 'rgb(46, 158, 115)'),r
            assert ('판정: 불량' if expected=='NG' else '판정: 정상') in r['detail'],r
            assert r['band']==('caution' if expected=='NG' else 'ok'),r
        # The real standalone HTML fetch adapter must preserve the new verdicts too.
        records=[row(str(i),cylinder=dict(available=True,ratio=v,raw_ratio=v,scaling_applied=True,normalized_ratio=v)) for i,v in enumerate([.9996,1.,1.0004])]
        html=build_export_html('<script>'+helpers+'\n'+fn('scatterModelPoint')+'\nfunction flr2(v){return String(v);}</script>',records,{},dict(now=records[0]['ts'],recipes=['A']))
        path=tmp_path/'boundary.html';path.write_text(html,encoding='utf-8')
        page.goto(path.as_uri())
        data=page.evaluate("async()=>{let all=[];for(let mode of ['cylinder','integrated'])all.push(await (await fetch('/api/overview?range=all&scale=day&score_model='+mode)).json());return all;}")
        for response in data:assert response['summary']['bad']==1 and response['summary']['total']==3,response
        assert not errors,errors
        b.close()
