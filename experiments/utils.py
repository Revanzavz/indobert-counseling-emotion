import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
DATA = os.path.join(ROOT, 'data')
RUNS = os.path.join(ROOT, 'runs')
RESULTS = os.path.join(ROOT, 'results')
MODELS = os.path.join(ROOT, 'models')
LEXICON = os.path.join(SRC, 'colloquial-indonesian-lexicon.csv')
PY = os.environ.get('TA_PYTHON', sys.executable)

EMO5 = ['anger', 'fear', 'happy', 'sadness', 'neutral']
K5 = {l: i for i, l in enumerate(EMO5)}
SEEDS = [42, 43, 44]

# berkas data relatif terhadap folder data/
TWEET_TRAIN, TWEET_VAL, TWEET_TEST = 'tweet/tahap1_train.csv', 'tweet/tahap1_val.csv', 'tweet/tahap1_test.csv'
REHEARSAL = 'tweet/rehearsal_tahap1.csv'
UJI = 'konseling/uji.csv'
UJI_BERSIH = 'konseling/uji_label_bersih.csv'

UMUM = dict(batch_size=8, grad_accum=2, batch_efektif=16, max_epochs=5, patience=2, warmup_ratio=0.1,
            weight_decay=0.01, max_len=128, normalisasi=False, fp16=True, dropout=0.3,
            data_dir=DATA, lexicon=LEXICON)


def head_lr_mult(head):
    return 20.0 if head.startswith('bilstm') else 1.0


def selesai(out_dir):
    return os.path.exists(os.path.join(out_dir, 'metrics.json'))


def jalankan(cfg, label='', coba_maks=3):
    """Jalankan src/train.py untuk satu konfigurasi. Run yang sudah selesai dilewati."""
    out = cfg['out_dir']
    if selesai(out):
        return True
    if cfg.get('init_from') and not os.path.exists(os.path.join(cfg['init_from'], 'model.pt')):
        print(f'{label} checkpoint tahap 1 belum ada: {cfg["init_from"]}')
        return False
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'config.json')
    json.dump(cfg, open(path, 'w'), indent=1)
    for coba in range(1, coba_maks + 1):
        print(f'{label} {os.path.relpath(out, RUNS)}' + (f' (ulang {coba})' if coba > 1 else ''), flush=True)
        t = time.time()
        with open(os.path.join(out, 'log.txt'), 'w', encoding='utf8') as log:
            p = subprocess.Popen([PY, os.path.join(SRC, 'train.py'), '--config', path], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, cwd=SRC, text=True, encoding='utf8', errors='replace')
            for line in p.stdout:
                log.write(line)
                if line.startswith('{') or line.startswith('SELESAI') or 'Error' in line:
                    print('   ', line.rstrip()[:160], flush=True)
            p.wait()
        print(f"    {'ok' if p.returncode == 0 else 'gagal'}, {(time.time() - t) / 60:.1f} menit", flush=True)
        if p.returncode == 0:
            return True
        log_txt = open(os.path.join(out, 'log.txt'), encoding='utf8', errors='replace').read()
        if 'out of memory' not in log_txt:
            return False
        time.sleep(60)
    return False


def tahap1_cfg(backbone, head, strategy, lr, seed, normalisasi=False):
    """Konfigurasi tahap 1 (data tweet) yang checkpoint-nya dipakai skenario dua tahap."""
    nama = f'{backbone}_{head}_{strategy}_lr{lr:.0e}' + ('_norm' if normalisasi else '')
    c = dict(UMUM, backbone=backbone, head=head, strategy=strategy, lr=lr, seed=seed, loss='weighted_ce',
             head_lr_mult=head_lr_mult(head), normalisasi=normalisasi, save_model=True, varian='tahap1_saja',
             train_files=[TWEET_TRAIN], val_files=[TWEET_VAL],
             test_sets={'tahap1_test': [TWEET_TEST], 'tahap2_test': [UJI]},
             out_dir=os.path.join(RUNS, 'tahap1', f'{nama}_s{seed}'))
    if backbone.startswith('indobert-large'):
        c.update(batch_size=4, grad_accum=4, grad_ckpt=True)
    return c


def baca_metrics(out_dir):
    return json.load(open(os.path.join(out_dir, 'metrics.json')))


class UjiBersih:
    """Data uji konseling berlabel bersih beserta subset yang dipakai di analisis."""

    def __init__(self):
        uji = pd.read_csv(os.path.join(DATA, UJI_BERSIH))
        self.semua = uji
        self.df = uji[uji.label_bersih != 'ambigu'].reset_index(drop=True)
        b = self.df
        self.y = b.label_bersih.to_numpy(dtype=object)
        self.tersurat = b.isyarat.isin(['tersurat', 'tidak ada']).to_numpy(dtype=bool)
        self.tersirat = (b.isyarat == 'tersirat').to_numpy(dtype=bool)
        self.neutral_ed = ((b.label_bersih == 'neutral') & ~b.id.str.startswith('dd_')).to_numpy(dtype=bool)
        self.neutral_dd = ((b.label_bersih == 'neutral') & b.id.str.startswith('dd_')).to_numpy(dtype=bool)

    def prediksi(self, run_dir, kolom='pred'):
        p = pd.read_csv(os.path.join(run_dir, 'prediksi', 'tahap2_test.csv'))
        return self.df[['id']].merge(p, on='id')[kolom].to_numpy(dtype=object)

    def ringkas(self, pr):
        y = self.y
        return {'uji_bersih': mf1(y, pr), 'uji_tersurat': mf1(y[self.tersurat], pr[self.tersurat]),
                'tersirat': (pr[self.tersirat] == y[self.tersirat]).mean(),
                'neutral_ED': (pr[self.neutral_ed] == 'neutral').mean()}


def mf1(y, p):
    return f1_score(y, p, labels=sorted(set(y)), average='macro', zero_division=0)


def _mf1_idx(yi, pi):
    cm = np.bincount(yi * 5 + pi, minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    fn, fp = cm.sum(1) - tp, cm.sum(0) - tp
    ada = cm.sum(1) > 0
    return (2 * tp[ada] / (2 * tp[ada] + fp[ada] + fn[ada])).mean()


def uji_selisih(y, pred_a, pred_b, mask=None, n=5000, rng_seed=0):
    """Selisih macro F1 (B - A) dengan bootstrap per kalimat yang menjaga ketiga seed tetap bersama,
    ditambah sign test pada rata-rata ketepatan setiap kalimat.
    pred_a, pred_b: daftar array prediksi, satu per seed."""
    m = np.ones(len(y), bool) if mask is None else mask
    yy = np.array([K5[l] for l in y[m]])
    PA = np.array([[K5[l] for l in p[m]] for p in pred_a])
    PB = np.array([[K5[l] for l in p[m]] for p in pred_b])
    k = range(len(PA))
    d0 = np.mean([_mf1_idx(yy, PB[i]) - _mf1_idx(yy, PA[i]) for i in k])
    rng = np.random.default_rng(rng_seed)
    ds = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(yy), len(yy))
        ds[b] = np.mean([_mf1_idx(yy[i], PB[j][i]) - _mf1_idx(yy[i], PA[j][i]) for j in k])
    ca, cb = (PA == yy).mean(0), (PB == yy).mean(0)
    lb, la = int((cb > ca).sum()), int((ca > cb).sum())
    return {'seed': len(PA), 'selisih': d0, 'ci_bawah': np.percentile(ds, 2.5), 'ci_atas': np.percentile(ds, 97.5),
            'p_bootstrap': min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())),
            'B_lebih_sering_benar': lb, 'A_lebih_sering_benar': la,
            'p_sign': binomtest(lb, lb + la).pvalue if la + lb else 1.0}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out, prev = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - k) * p[i]))
        out[i] = prev
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece(probs, y_idx, bins=15):
    conf = probs.max(1)
    acc = probs.argmax(1) == y_idx
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def simpan(df, nama, index=False):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, nama)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index)
    return path


def paket_model(run_dir, tujuan, **info):
    """Salin bobot dan tokenizer sebuah run menjadi paket model yang dipakai src/prediksi.py dan chatbot."""
    import shutil
    M = baca_metrics(run_dir)
    c = M['config']
    os.makedirs(tujuan, exist_ok=True)
    shutil.copy2(os.path.join(run_dir, 'model.pt'), os.path.join(tujuan, 'model.pt'))
    if os.path.exists(os.path.join(tujuan, 'tokenizer')):
        shutil.rmtree(os.path.join(tujuan, 'tokenizer'))
    shutil.copytree(os.path.join(run_dir, 'tokenizer'), os.path.join(tujuan, 'tokenizer'))
    json.dump(c, open(os.path.join(tujuan, 'config.json'), 'w'), indent=1)
    json.dump({'run': os.path.relpath(run_dir, ROOT), 'labels': EMO5, 'temperature': M['temperature'],
               'backbone': c['backbone'], 'head': c['head'], 'max_len': c['max_len'], 'dropout': c['dropout'],
               'val_f1_macro': M['val']['f1_macro'], **info}, open(os.path.join(tujuan, 'info.json'), 'w'), indent=1)
    return tujuan
