"""Deliver the analysis module with the UI, even when external scripts are blocked."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def app_document(static_dir):
    root = Path(static_dir)
    html = (root / 'index.html').read_text(encoding='utf-8')
    # Version mutable dashboard assets so an older cached stylesheet cannot win.
    for name in ('equipment_dashboard.css', 'equipment_dashboard.js', 'overview_persistence.js'):
        try:
            revision = hashlib.sha256((root / name).read_bytes()).hexdigest()[:16]
        except OSError:
            continue
        html = html.replace('/static/' + name + '"', '/static/' + name + '?v=' + revision + '"')
    try:
        source = (root / 'full_analysis.js').read_text(encoding='utf-8')
    except OSError:
        # Keep the other app views available; the retry endpoint reports missing assets.
        return html
    source = re.sub(r'</script', lambda _: r'<\/script', source, flags=re.I)
    return html.replace('<script src="/static/full_analysis.js"></script>',
                        '<script id="full-analysis-bundle">\n' + source + '\n</script>')
