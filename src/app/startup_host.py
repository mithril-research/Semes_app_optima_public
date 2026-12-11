"""Serve a small startup screen before importing the inspection backend."""
from __future__ import annotations

import asyncio
import json
import os
import time
import traceback

from src.app.ui_runtime import IDENTITY


LOADING_HTML = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OPTIMA 앱 준비</title>
<style>body{margin:0;background:#f3f6fa;color:#24364b;font:16px sans-serif;display:grid;place-items:center;min-height:100vh}.card{background:white;padding:36px;border-radius:16px;max-width:620px;margin:20px;box-shadow:0 8px 30px #25364b12}h1{font-size:24px}progress{width:100%;height:10px}p{line-height:1.7}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}</style>
<div class="card"><h1>OPTIMA 앱을 준비하고 있습니다</h1><progress></progress>
<p id="status">검사 화면을 불러오는 중입니다.</p><pre id="error" hidden></pre></div>
<script>
async function check(){try{var r=await fetch('/api/startup',{cache:'no-store'});var d=await r.json();
if(d.ready){location.replace(location.href);return;}
if(d.error){document.querySelector('progress').hidden=true;document.getElementById('status').textContent='앱을 준비하지 못했습니다. 아래 내용을 확인해 주세요.';var e=document.getElementById('error');e.hidden=false;e.textContent=d.error;return;}
document.getElementById('status').textContent=(d.phase==='initializing'?'검사 서비스를 준비하는 중입니다.':'검사 화면을 불러오는 중입니다.')+' ('+Math.floor(d.elapsed_s)+'초)';
}catch(e){document.getElementById('status').textContent='서버 연결을 확인하는 중입니다.';}
setTimeout(check,400);}check();
</script></html>'''


def load_backend():
    # This runs outside the HTTP event loop. Keep the early import path lightweight.
    from src.app import server
    return server


class StartupHost:
    def __init__(self, loader=load_backend, watch_exit=False):
        self.loader = loader
        self.watch_exit = watch_exit
        self.backend = None
        self.context = None
        self.task = None
        self.error = None
        self.phase = 'importing'
        self.started = time.monotonic()

    def start(self):
        if self.task is None:
            self.task = asyncio.create_task(self.prepare())

    async def prepare(self):
        try:
            module = await asyncio.get_running_loop().run_in_executor(None, self.loader)
            self.phase = 'initializing'
            context = module.app.router.lifespan_context(module.app)
            await context.__aenter__()
            self.context = context
            if self.watch_exit:
                module.start_exit_watch()
            self.backend = module.app
            self.phase = 'ready'
        except Exception as error:
            self.error = type(error).__name__ + ': ' + str(error)
            self.phase = 'error'
            traceback.print_exc()

    async def respond(self, send, status, body, content_type):
        await send({'type':'http.response.start', 'status':status, 'headers':[
            (b'content-type', content_type.encode()), (b'cache-control', b'no-store')]})
        await send({'type':'http.response.body', 'body':body})

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            while True:
                message = await receive()
                if message['type'] == 'lifespan.startup':
                    self.start()
                    await send({'type':'lifespan.startup.complete'})
                elif message['type'] == 'lifespan.shutdown':
                    if self.task and not self.task.done():
                        self.task.cancel()
                        try:
                            await self.task
                        except asyncio.CancelledError:
                            pass
                    if self.context:
                        await self.context.__aexit__(None, None, None)
                    await send({'type':'lifespan.shutdown.complete'})
                    return
        elif scope['type'] == 'http':
            self.start()
            path = scope.get('path', '/')
            if path == '/api/startup':
                body = json.dumps({'ready':self.backend is not None, 'phase':self.phase,
                                   'error':self.error, 'elapsed_s':round(time.monotonic()-self.started, 1)}).encode()
                await self.respond(send, 200, body, 'application/json')
            elif self.backend is not None:
                await self.backend(scope, receive, send)
            elif path == '/api/ping-app':
                body = json.dumps({'app':'chamber-inspect', 'pid':os.getpid(), **IDENTITY}).encode()
                await self.respond(send, 200, body, 'application/json')
            elif path in ('/', '/static/index.html'):
                await self.respond(send, 200, LOADING_HTML.encode(), 'text/html; charset=utf-8')
            else:
                await self.respond(send, 503, b'{"detail":"App is starting"}', 'application/json')
        elif scope['type'] == 'websocket':
            if self.backend is not None:
                await self.backend(scope, receive, send)
            else:
                await send({'type':'websocket.close', 'code':1013})
