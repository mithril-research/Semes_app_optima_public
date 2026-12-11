"""RCA has no execution or configuration entry in any wafer detail/settings UI."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
import tempfile
from src.app.export_html import build_export_html


class RemovedRcaUiTests(unittest.TestCase):
    def test_live_and_exported_ui_have_no_rca_entry_or_request(self):
        source=Path('src/app/static/index.html').read_text()
        exported=build_export_html(source,[],{},dict(export_manual_query=True))
        for html in [source,exported]:
            for text in ['id="dRca"','archRca','runRca','rcaToggle','/api/rca','hModelPath','hModelSaveBtn','browseHModel','loadHModel','saveHModel','RCA 결과','RCA용 H','근본원인분석','_focusStep']:
                self.assertNotIn(text,html)
            for keep in ['id="dSensors"','id="cpuUse"','id="modelSelect"','id="pathInput"','function renderDetailAuxiliary','function drawSensorChart']:
                self.assertIn(keep,html)

    @unittest.skipUnless(shutil.which('gjs'),'requires gjs')
    def test_settings_still_initialize_without_h_model_lookup(self):
        source=Path('src/app/static/index.html').read_text()
        fn=source[source.index('function initSettings(){'):source.index('async function checkModel(){')]
        script='var SETTINGS_WIRED=false,calls=[];\n'+fn+'''
var names=['loadModels','loadRetention','loadChamberPaths','refreshSettings','checkModel','cpuLoad','wireSettings'];
names.forEach(name=>{globalThis[name]=function(){calls.push(name);};});
function loadHModel(){throw Error('removed H model requested');}
initSettings();initSettings();
names.forEach(name=>{if(calls.filter(x=>x===name).length!==(name==='wireSettings'?1:2))throw Error('settings initialization changed '+name);});
'''
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'settings.js';path.write_text(script)
            result=subprocess.run(['gjs',str(path)],capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_shared_phase_archive_fields_are_preserved(self):
        source=Path('src/app/server.py').read_text()
        self.assertIn('arrays["rca_io"] = rca_io',source)
        self.assertIn('arrays["rca_insen"] = rca_insen',source)
        self.assertNotIn('_add("rca_h_artifacts"',source)
