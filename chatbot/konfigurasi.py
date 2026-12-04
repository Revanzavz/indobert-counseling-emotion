import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'src')


def _muat_env(path):
    if not os.path.exists(path):
        return
    for baris in open(path, encoding='utf-8'):
        baris = baris.strip()
        if not baris or baris.startswith('#') or '=' not in baris:
            continue
        k, v = baris.split('=', 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_muat_env(os.path.join(HERE, '.env'))

MODEL_EMOSI = os.environ.get('MODEL_EMOSI', os.path.join(ROOT, 'models', 'emosi'))
MODEL_KRISIS = os.environ.get('MODEL_KRISIS', os.path.join(ROOT, 'models', 'krisis'))

GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')

# di bawah ambang ini emosi dianggap belum pasti
AMBANG_YAKIN = float(os.environ.get('AMBANG_YAKIN', '0.60'))
