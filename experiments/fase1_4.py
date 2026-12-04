"""Pencarian konfigurasi tahap 1 pada data tweet (Fase 1 sampai 4).

    python fase1_4.py                # semua fase berurutan
    python fase1_4.py --fase 1 2     # fase tertentu
    python fase1_4.py --rencana      # tampilkan daftar run tanpa melatih
    python fase1_4.py --rekap        # tulis tabel ringkasan ke results/fase1_4/

Fase 1: 10 model dasar x 3 learning rate, lapisan cls, full fine-tuning
Fase 2: 3 model dasar terbaik x 5 lapisan klasifikasi x 4 strategi
Fase 3: 3 konfigurasi terbaik x 4 fungsi loss
Fase 4: konfigurasi terbaik x learning rate x batch size x dropout
Pemilihan memakai weighted F1 validasi tweet.
"""
import argparse
import itertools
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA, LEXICON, RESULTS, RUNS, SRC, TWEET_TEST, TWEET_TRAIN, TWEET_VAL, UJI, jalankan, selesai  # noqa: E402

sys.path.insert(0, SRC)
from modeling import BACKBONES  # noqa: E402

RUN_DIR = os.path.join(RUNS, 'fase1_4')
LARGE = {'indobert-large-p1', 'indobert-large-p2'}
BASE = dict(head='cls', strategy='full', loss='weighted_ce', lr=2e-5, head_lr_mult=1.0, batch_size=16,
            grad_accum=1, dropout=0.1, max_epochs=5, patience=2, warmup_ratio=0.1, weight_decay=0.01,
            max_len=128, seed=42, normalisasi=False, fp16=True, lexicon=LEXICON, data_dir=DATA,
            train_files=[TWEET_TRAIN], val_files=[TWEET_VAL],
            test_sets={'tahap1_test': [TWEET_TEST], 'tahap2_test': [UJI]})


def vram_gb():
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    except Exception:
        return 0


def sesuaikan_gpu(cfg):
    """Batch mikro dan akumulasi gradien disesuaikan dengan VRAM; batch efektif tetap."""
    eff = cfg['batch_size'] * cfg['grad_accum']
    v = vram_gb()
    if cfg['backbone'] in LARGE:
        micro = 4 if v < 12 else 8
        cfg.update(batch_size=micro, grad_accum=max(1, eff // micro), grad_ckpt=True, optim_8bit=0 < v < 10)
    elif v and v < 5 and eff > 8:
        cfg.update(batch_size=8, grad_accum=eff // 8)
    cfg['batch_efektif'] = eff
    return cfg


def buat(fase, backbone, **kw):
    c = dict(BASE)
    c.update(kw)
    c['fase'], c['backbone'] = fase, backbone
    c['head_lr_mult'] = kw.get('head_lr_mult', 20.0 if c['head'].startswith('bilstm') else 1.0)
    c = sesuaikan_gpu(c)
    c['run_id'] = '_'.join(str(p) for p in [fase, backbone, c['head'], c['strategy'], c['loss'], f"lr{c['lr']:.0e}",
                                            f"bs{c['batch_efektif']}", f"do{c['dropout']}", f"s{c['seed']}"]).replace('-0', '-')
    c['out_dir'] = os.path.join(RUN_DIR, c['run_id'])
    return c


def skor(c, metric='f1_weighted'):
    p = os.path.join(c['out_dir'], 'metrics.json')
    return json.load(open(p))['val'][metric] if os.path.exists(p) else -1


def teratas(cfgs, n):
    return [c for s, c in sorted(((skor(c), c) for c in cfgs), key=lambda x: -x[0]) if s >= 0][:n]


def fase1():
    return [buat('F1', b, lr=lr) for b in BACKBONES for lr in [2e-5, 3e-5, 5e-5]]


def lr_terbaik():
    best = {}
    for c in fase1():
        s = skor(c)
        if s > best.get(c['backbone'], (None, -1))[1]:
            best[c['backbone']] = (c['lr'], s)
    return best


def fase2(k=3):
    best = {b: v for b, v in lr_terbaik().items() if v[1] >= 0}
    pilih = sorted(best, key=lambda b: -best[b][1])[:k]
    heads = ['cls', 'mean', 'cls_mean', 'bilstm', 'bilstm_attn']
    strategi = ['full', 'llrd', 'gradual_unfreeze', 'freeze_half']
    return [buat('F2', b, lr=best[b][0], head=h, strategy=s) for b in pilih for h in heads for s in strategi]


def fase3():
    return [buat('F3', c['backbone'], loss=l, **{k: c[k] for k in ['head', 'strategy', 'lr', 'head_lr_mult']})
            for c in teratas(fase2(), 3) for l in ['ce', 'weighted_ce', 'focal', 'label_smoothing']]


def fase4():
    b = teratas(fase3(), 1)
    if not b:
        return []
    b = b[0]
    tetap = {k: b[k] for k in ['head', 'strategy', 'loss', 'head_lr_mult']}
    return [buat('F4', b['backbone'], lr=lr, batch_size=bs, dropout=do, **tetap)
            for lr, bs, do in itertools.product([1e-5, 2e-5, 3e-5, 5e-5], [16, 32], [0.1, 0.2, 0.3])]


def kumpulkan():
    rows = []
    for d in sorted(os.listdir(RUN_DIR)) if os.path.exists(RUN_DIR) else []:
        p = os.path.join(RUN_DIR, d, 'metrics.json')
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        c = m['config']
        r = {k: c.get(k) for k in ['run_id', 'fase', 'backbone', 'head', 'strategy', 'loss', 'lr', 'batch_efektif', 'dropout', 'seed']}
        r.update(best_epoch=m['best_epoch'], durasi_menit=round(m['durasi_detik'] / 60, 1), vram_gb=m.get('vram_puncak_gb'),
                 val_f1_weighted=m['val']['f1_weighted'], val_f1_macro=m['val']['f1_macro'])
        for tn, tm in m['test'].items():
            for k in ['accuracy', 'f1_weighted', 'f1_macro']:
                r[f'{tn}_{k}'] = tm[k]
        rows.append(r)
    return pd.DataFrame(rows)


def rekap():
    df = kumpulkan()
    out = os.path.join(RESULTS, 'fase1_4')
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'semua_run.csv'), index=False)
    kol = ['val_f1_weighted', 'tahap1_test_f1_weighted', 'tahap1_test_f1_macro', 'tahap2_test_f1_macro']
    f1 = df[df.fase == 'F1'].sort_values('val_f1_weighted', ascending=False).groupby('backbone').head(1)
    f1[['backbone', 'lr'] + kol + ['durasi_menit', 'vram_gb']].to_csv(os.path.join(out, 'fase1_model_dasar.csv'), index=False)
    for f, nama, k in [('F2', 'fase2_lapisan_strategi', ['backbone', 'head', 'strategy', 'lr']),
                       ('F3', 'fase3_loss', ['backbone', 'head', 'strategy', 'loss']),
                       ('F4', 'fase4_hyperparameter', ['lr', 'batch_efektif', 'dropout'])]:
        d = df[df.fase == f].sort_values('val_f1_weighted', ascending=False)
        d[k + kol + ['best_epoch']].to_csv(os.path.join(out, f'{nama}.csv'), index=False)
    print('Tersimpan di', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fase', type=int, nargs='*', default=[1, 2, 3, 4])
    ap.add_argument('--rencana', action='store_true')
    ap.add_argument('--rekap', action='store_true')
    a = ap.parse_args()
    if a.rekap:
        return rekap()
    fns = {1: fase1, 2: fase2, 3: fase3, 4: fase4}
    for f in a.fase:
        cfgs = fns[f]()
        todo = [c for c in cfgs if not selesai(c['out_dir'])]
        print(f'Fase {f}: {len(cfgs)} run, {len(todo)} belum selesai')
        for i, c in enumerate(todo, 1):
            if a.rencana:
                print('  ', c['run_id'])
            else:
                jalankan(c, f'[F{f} {i}/{len(todo)}]')
    if not a.rencana:
        rekap()


if __name__ == '__main__':
    main()
