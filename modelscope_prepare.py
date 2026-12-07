"""Download only upstream v2 inference assets from public ModelScope repositories."""
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE = 'https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/'
FILES = [
 'pretrained_models/chinese-hubert-base/config.json',
 'pretrained_models/chinese-hubert-base/preprocessor_config.json',
 'pretrained_models/chinese-hubert-base/pytorch_model.bin',
 'pretrained_models/chinese-roberta-wwm-ext-large/config.json',
 'pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin',
 'pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json',
 'pretrained_models/fast_langdetect/lid.176.bin',
 'pretrained_models/fast_langdetect/lid.176.ftz',
 'pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt',
 'pretrained_models/gsv-v2final-pretrained/s2G2333k.pth',
]
G2PW = ['MONOPHONIC_CHARS.txt', 'POLYPHONIC_CHARS.txt', 'config.py', 'g2pw.pth', 'record.log']


def download(url, destination):
    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print('[download]', destination.name, flush=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            temporary = Path(out.name)
            with urllib.request.urlopen(url, timeout=180) as response:
                if 'text/html' in response.headers.get('Content-Type', ''):
                    raise RuntimeError('Expected model file, received HTML: ' + url)
                shutil.copyfileobj(response, out)
        if temporary.stat().st_size == 0:
            raise RuntimeError('Empty model download: ' + url)
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def prepare():
    root = Path(__file__).resolve().parent
    data = Path(os.environ.get('GPT_SOVITS_DATA_DIR', root)).resolve()
    for relative in FILES:
        download(BASE + relative, data / 'GPT_SoVITS' / relative)
    for name in G2PW:
        download('https://www.modelscope.cn/models/baicai1145/g2pw/resolve/master/' + name,
                 data / 'GPT_SoVITS/text/G2PWModel' / name)
    pretrained = data / 'GPT_SoVITS/pretrained_models'
    os.environ['gpt_path'] = str(pretrained / 'gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt')
    os.environ['sovits_path'] = str(pretrained / 'gsv-v2final-pretrained/s2G2333k.pth')
    os.environ['bert_path'] = str(pretrained / 'chinese-roberta-wwm-ext-large')
    os.environ['cnhubert_base_path'] = str(pretrained / 'chinese-hubert-base')
    import nltk
    for package in ('averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'cmudict'):
        if not nltk.download(package, quiet=True):
            print('[warning] NLTK resource not downloaded:', package, flush=True)
    print('[prepare] v2 inference assets ready', flush=True)
