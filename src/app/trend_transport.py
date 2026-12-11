"""Compress selected large analysis JSON responses; preserve other API behavior."""
from starlette.middleware.gzip import GZipMiddleware


class TrendResponseCompression:
    paths = frozenset(('/api/scatter/differences', '/api/scatter/step-times', '/api/scatter', '/api/overview', '/api/dispersion',
                       '/api/history/range', '/api/scatter/sensors', '/api/scatter/sensors-max',
                       '/api/scatter/steps', '/api/full-analysis/revision', '/api/sensors', '/api/overview/options'))

    def __init__(self, app):
        self.app = app
        # Level 1 favors first-query CPU latency over maximum compression.
        self.compressed = GZipMiddleware(app, minimum_size=2048, compresslevel=1)

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        selected = path in self.paths or path.startswith(('/api/calendar/day/', '/api/overview/sessions/'))
        app = self.compressed if scope['type'] == 'http' and selected else self.app
        await app(scope, receive, send)
