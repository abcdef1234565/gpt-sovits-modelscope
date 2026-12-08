"""Serve a loading page, then hand the public port to Gradio."""
import os
import runpy
import threading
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

LOADING = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="5"><title>语音服务正在准备</title>
<body style="font:18px sans-serif;max-width:680px;margin:12vh auto;padding:24px">
<h2>语音服务正在准备</h2><p>首次启动需要下载模型并初始化，可能需要几分钟。</p>
<p>本页每 5 秒自动刷新，准备好后显示合成界面。</p>
<p>下载和初始化进度请看创空间运行日志。</p></body></html>'''.encode()


class LoadingHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        is_page = self.path.split('?', 1)[0] == '/'
        body = LOADING if is_page else b'Service initializing; retry shortly.'
        self.send_response(200 if is_page else 503)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Retry-After', '5')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    do_HEAD = do_POST = do_GET


class LoadingServer(ThreadingHTTPServer):
    daemon_threads = True


def serve():
    port = int(os.environ.get('PORT', '7860'))
    for key in ('PORT', 'GRADIO_SERVER_PORT', 'infer_ttswebui'):
        os.environ[key] = str(port)
    server = LoadingServer(('0.0.0.0', port), LoadingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    released = False

    def release_port():
        nonlocal released
        if not released:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
            released = True
            print(f'[startup] Loading server stopped; Gradio taking over port {port}', flush=True)

    print(f'[startup] Loading page on 0.0.0.0:{port}; preparing models', flush=True)
    try:
        from modelscope_prepare import prepare
        prepare()
        # Keep health/loading responses available throughout model initialization.
        # The inference entry calls this hook immediately before Gradio launch.
        runpy.run_path(str(ROOT / 'GPT_SoVITS/inference_webui_fast.py'),
                       init_globals={'_before_gradio_launch': release_port},
                       run_name='__main__')
    finally:
        release_port()


if __name__ == '__main__':
    serve()
