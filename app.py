"""Bind the public port first; prepare and run Gradio in a worker process."""
import http.client
import os
import runpy
import signal
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('GPT_SOVITS_DATA_DIR', str(ROOT))
os.environ.setdefault('version', 'v2')
os.environ.setdefault('language', '中文')
os.environ.setdefault('is_half', 'False')
os.environ.setdefault('is_share', 'False')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

HOP_HEADERS = {'connection', 'keep-alive', 'proxy-authenticate',
               'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade'}
LOADING = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="5"><title>语音服务正在准备</title>
<body style="font:18px sans-serif;max-width:680px;margin:12vh auto;padding:24px">
<h2>语音服务正在准备</h2><p>首次启动需要下载模型并初始化，可能需要几分钟。</p>
<p>本页每 5 秒自动刷新，准备好后自动显示合成界面。请勿反复重新部署。</p>
<p>下载和初始化进度请看创空间运行日志。</p></body></html>'''.encode()
FAILED = '''<!doctype html><meta charset="utf-8"><h2>语音服务启动失败</h2>
<p>请查看创空间运行日志中的错误详情。</p>'''.encode()


def make_handler(backend_port, worker):
    class Proxy(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def reply(self, status, body):
            self.send_response(status)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            if self.command != 'HEAD':
                self.wfile.write(body)

        def proxy(self):
            connection = http.client.HTTPConnection('127.0.0.1', backend_port, timeout=600)
            response_started = False
            try:
                # Gradio's upload and queue requests use Content-Length; reject
                # unsupported request framing instead of forwarding a corrupt body.
                if self.headers.get('Transfer-Encoding'):
                    self.reply(411, b'Content-Length required')
                    return
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length) if length else None
                connection_tokens = {s.strip().lower() for s in self.headers.get('Connection', '').split(',')}
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in HOP_HEADERS | connection_tokens}
                connection.request(self.command, self.path, body=body, headers=headers)
                upstream = connection.getresponse()
                self.send_response(upstream.status)
                response_started = True
                upstream_tokens = {s.strip().lower() for s in (upstream.getheader('Connection') or '').split(',')}
                for name, value in upstream.getheaders():
                    if name.lower() not in HOP_HEADERS | upstream_tokens:
                        self.send_header(name, value)
                # Strip upstream chunk framing and use EOF framing. read1()
                # flushes SSE events immediately instead of buffering a full chunk.
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                if self.command != 'HEAD':
                    while True:
                        chunk = upstream.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (ConnectionError, OSError, http.client.HTTPException):
                if not response_started:
                    failed = worker.poll() is not None
                    if failed:
                        self.reply(503, FAILED)
                    elif self.path.split('?', 1)[0] == '/' and self.command in ('GET', 'HEAD'):
                        self.reply(200, LOADING)
                    else:
                        self.reply(503, b'Service initializing; retry shortly.')
            finally:
                connection.close()

        do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = proxy

    return Proxy


def serve():
    port = int(os.environ.get('PORT', '7860'))
    backend_port = int(os.environ.get('GPT_SOVITS_BACKEND_PORT', '7861'))
    if port == backend_port:
        raise ValueError('Public and backend ports must differ')
    # Bind before the child can start importing or downloading large models.
    server = ThreadingHTTPServer(('0.0.0.0', port), BaseHTTPRequestHandler)
    env = os.environ.copy()
    env['infer_ttswebui'] = str(backend_port)
    # Hosted launch wrappers may read PORT or GRADIO_SERVER_PORT instead of
    # infer_ttswebui. The child must never inherit the proxy's public port.
    env['PORT'] = str(backend_port)
    env['GRADIO_SERVER_PORT'] = str(backend_port)
    worker = None
    try:
        worker = subprocess.Popen([sys.executable, '-u', str(ROOT / 'app.py'), '--worker'],
                                  cwd=str(ROOT), env=env)
        server.RequestHandlerClass = make_handler(backend_port, worker)
        print(f'[startup] Loading page on 0.0.0.0:{port}; Gradio worker on {backend_port}', flush=True)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        server.serve_forever()
    finally:
        server.server_close()
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == '__main__':
    if '--worker' in sys.argv:
        sys.argv.remove('--worker')
        from modelscope_prepare import prepare
        prepare()
        runpy.run_path(str(ROOT / 'GPT_SoVITS/inference_webui_fast.py'), run_name='__main__')
    else:
        serve()
