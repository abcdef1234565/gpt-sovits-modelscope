"""ModelScope Gradio entry: download v2 inference assets, then launch upstream UI."""
import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('GPT_SOVITS_DATA_DIR', str(ROOT))
os.environ.setdefault('version', 'v2')
os.environ.setdefault('language', '中文')
os.environ.setdefault('is_half', 'False')
os.environ.setdefault('is_share', 'False')
os.environ['infer_ttswebui'] = os.environ.get('PORT', '7860')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

if __name__ == '__main__':
    from modelscope_prepare import prepare
    prepare()
    runpy.run_path(str(ROOT / 'GPT_SoVITS/inference_webui_fast.py'), run_name='__main__')
