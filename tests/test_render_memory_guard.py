"""OOM prevention must not block rendering or clear views in app/exported HTML."""
from pathlib import Path
from src.app.export_html import build_export_html


def test_app_has_no_oom_guard_or_pressure_cleanup():
    root=Path('src/app/static')
    source=(root/'index.html').read_text()
    phase=(root/'full_analysis.js').read_text()
    for code in (source,phase):
        assert 'SemesRenderGuard' not in code
        assert 'semes-memory-pressure' not in code
        assert 'render-memory-warning' not in code
    assert 'render_guard.js' not in source
    assert not (root/'render_guard.js').exists()
    assert 'memoryPaused' not in phase
    assert '선택한 조회 데이터가 표시량 제한을 초과했습니다.' not in phase


def test_export_has_no_oom_guard_but_still_embeds_phase_analysis():
    source=Path('src/app/static/index.html').read_text()
    result=build_export_html(source,[],{},{})
    assert 'SemesRenderGuard' not in result
    assert 'semes-memory-pressure' not in result
    assert 'render_guard.js' not in result
    assert 'function drawRow(row)' in result
    assert 'function drawScatterPlot(' in result
