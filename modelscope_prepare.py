"""Download only upstream v2 inference assets from public ModelScope repositories."""
import os
import shutil
import tempfile
import urllib.request
import zipfile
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


NLTK_PACKAGES = (
    ('averaged_perceptron_tagger', 'taggers'),
    ('averaged_perceptron_tagger_eng', 'taggers'),
    ('cmudict', 'corpora'),
)
NLTK_SOURCES = (
    'https://gh-proxy.com/https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/',
    'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/',
)


def prepare_nltk(data):
    import nltk
    target = Path(data) / 'nltk_data'
    target.mkdir(parents=True, exist_ok=True)
    if str(target) not in nltk.data.path:
        nltk.data.path.insert(0, str(target))
    os.environ['NLTK_DATA'] = os.pathsep.join(nltk.data.path)
    missing = []
    for package, category in NLTK_PACKAGES:
        resource = category + '/' + package
        try:
            nltk.data.find(resource + '/')
            print('[nltk] cached:', package, flush=True)
            continue
        except LookupError:
            pass
        ready = False
        bundled = Path(__file__).resolve().parent / 'assets/nltk_data' / (package + '.zip')
        sources = ([bundled.as_uri()] if bundled.is_file() else [])
        sources += [base + resource + '.zip' for base in NLTK_SOURCES]
        for source in sources:
            for attempt in range(1, 3):
                print(f'[nltk] downloading {package}, source={source}, attempt={attempt}/2', flush=True)
                try:
                    # No NLTK index request: download the known resource directly.
                    # A temporary directory ensures failed downloads are never cached.
                    with tempfile.TemporaryDirectory(dir=target) as staging:
                        archive = Path(staging) / 'resource.zip'
                        with urllib.request.urlopen(source, timeout=20) as response:
                            with archive.open('wb') as output:
                                shutil.copyfileobj(response, output)
                        with zipfile.ZipFile(archive) as bundle:
                            for member in bundle.infolist():
                                name = Path(member.filename)
                                if name.is_absolute() or '..' in name.parts:
                                    raise ValueError('Invalid resource archive path')
                            bundle.extractall(Path(staging) / 'unpacked')
                        extracted = Path(staging) / 'unpacked' / package
                        if not extracted.is_dir() or not any(extracted.iterdir()):
                            raise ValueError('Resource archive has no package directory')
                        destination = target / category / package
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if destination.exists():
                            raise ValueError('Incomplete cached resource: ' + package)
                        extracted.replace(destination)
                    nltk.data.find(resource + '/')
                    print('[nltk] ready:', package, flush=True)
                    ready = True
                    break
                except Exception as error:
                    print(f'[nltk] retry: {package}: {type(error).__name__}: {error}', flush=True)
            if ready:
                break
        if not ready:
            missing.append(package)
    if missing:
        raise RuntimeError('NLTK resources missing after retries: ' + ', '.join(missing))
    print('[nltk] all resources ready', flush=True)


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
    prepare_nltk(data)
    print('[prepare] v2 inference assets ready', flush=True)
