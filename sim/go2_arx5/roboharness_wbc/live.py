"""Small read-only live viewer for the Go2 simulation."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Go2+ARX5 LIVE</title>
<style>
body{background:#0b1020;color:#e8eefc;font-family:system-ui,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;padding:18px}
h1{font-size:22px;margin:0 0 4px}.muted{color:#93a4c8;font-size:13px}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:14px;margin-top:12px}@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:#131a2e;border:1px solid #243052;border-radius:12px;padding:12px}
img{width:100%;border-radius:8px;background:#000;display:block}
.small img{max-height:260px;object-fit:contain}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:4px 5px;border-bottom:1px solid #243052;text-align:left;vertical-align:top}
th{color:#9fb1d8}.ok{color:#7ee2a8}.bad{color:#ffaaa4}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}
.pass{background:#123d2a;color:#7ee2a8;border:1px solid #1f6b48}.fail{background:#43201f;color:#ffaaa4;border:1px solid #7a302d}
pre{white-space:pre-wrap;word-break:break-word;font-size:12px;color:#cfe0ff}
</style></head><body>
<h1>Go2 + ARX5 · LIVE</h1>
<div class="muted">模拟器实时视图（第三人称）；右侧为头部/腕部最近一帧。页面每 250 ms 刷新。</div>
<div class="grid">
  <div class="card"><img id="scene" src="/scene.jpg" alt="scene">
    <div class="muted" id="phase" style="margin-top:8px">waiting…</div></div>
  <div class="card small">
    <div><b>head</b><img id="head" src="/head.jpg" alt="head"></div>
    <div style="margin-top:10px"><b>wrist</b><img id="wrist" src="/wrist.jpg" alt="wrist"></div>
    <div id="status" class="muted" style="margin-top:10px"></div>
  </div>
</div>
<div class="card" style="margin-top:14px">
  <div><b>tools</b> <span id="picked" class="badge fail">not picked</span></div>
  <table><thead><tr><th>step</th><th>tool</th><th>ok</th><th>result</th></tr></thead><tbody id="tools"></tbody></table>
</div>
<script>
function text(id,v){document.getElementById(id).textContent=v;}
function tick(){
  const t=Date.now();
  for(const [id,path] of [['scene','/scene.jpg'],['head','/head.jpg'],['wrist','/wrist.jpg']]){
    document.getElementById(id).src=path+'?t='+t;
  }
  fetch('/state.json',{cache:'no-store'}).then(r=>r.json()).then(s=>{
    text('phase', 'phase='+s.phase+'  step='+s.step+'  sim='+(s.sim_time_s||0).toFixed(2)+'s  feet='+s.loaded_feet+'  jaw='+(s.jaw_width_m||0).toFixed(3)+'m  clearance='+(s.clearance_m==null?'-':s.clearance_m.toFixed(3))+'m');
    const p=document.getElementById('picked');
    p.textContent=s.transport?(s.task_success?'PLACED IN TRAY':s.picked?'PICKED · TRANSPORT IN PROGRESS':'LOOKING FOR OBJECT'):(s.picked?'PICKED':'not picked');
    p.className='badge '+(s.task_success?'pass':'fail');
    const rows=(s.tools||[]).slice().reverse().map(x=>{
      const ok=x.ok?'ok':'bad';
      return '<tr><td>'+x.step+'</td><td>'+x.tool+'</td><td class="'+ok+'">'+x.ok+'</td><td>'+x.detail+'</td></tr>';
    }).join('');
    document.getElementById('tools').innerHTML=rows;
  }).catch(()=>{});
}
setInterval(tick,250); tick();
</script></body></html>"""


def _tool_summary(row):
    result = row.get('result') or {}
    detail = []
    if result.get('error'):
        detail.append(str(result['error'])[:120])
    for key in ('actual_displacement_m', 'actual_spin_deg', 'range_before_m', 'range_after_m',
                'jaw_opening_m', 'bilateral_contact', 'object_bottom_clearance_m',
                'min_hold_clearance_m', 'bilateral_hold_s', 'retracted_for_travel', 'minimum_payload_clearance_m',
                'placed_in_tray', 'plan_id'):
        if key in result:
            detail.append(f'{key}={result[key]}')
    return {'step': row.get('step'), 'tool': row.get('tool'), 'ok': bool(result.get('ok')),
            'detail': ', '.join(detail)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        try:
            if path == '/':
                self._send(200, PAGE.encode('utf-8'), 'text/html; charset=utf-8')
            elif path in ('/scene.jpg', '/head.jpg', '/wrist.jpg'):
                name = path[1:-4]
                body = self.server.scene.live_frames.get(name) or b''
                if body:
                    self._send(200, body, 'image/jpeg')
                else:
                    self._send(404, b'no frame yet', 'text/plain')
            elif path == '/state.json':
                scene = self.server.scene
                tools = self.server.interface.tools
                state = {
                    'step': scene.step,
                    'phase': scene.phase,
                    'sim_time_s': scene.step * scene.dt,
                    'jaw_width_m': scene.width,
                    'bilateral': scene.bilateral,
                    'clearance_m': scene.clearance,
                    'loaded_feet': scene.loaded_feet,
                    'picked': bool(tools.picked),
                    'task_success': tools.success,
                    'transport': tools.transport,
                    'tools': [_tool_summary(row) for row in list(tools.result_log)[-10:]],
                }
                self._send(200, json.dumps(state).encode('utf-8'), 'application/json')
            else:
                self._send(404, b'not found', 'text/plain')
        except Exception as exc:
            self._send(500, str(exc).encode('utf-8'), 'text/plain')


class LiveServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port, scene, interface):
        self.scene = scene
        self.interface = interface
        self.thread = None
        super().__init__(('127.0.0.1', port), Handler)

    def start(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()
        if self.thread is not None:
            self.thread.join(timeout=2)
