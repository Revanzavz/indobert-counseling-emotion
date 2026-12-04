"""Pelatihan model deteksi krisis biner (krisis / bukan). Pemakaian: python latih_krisis.py <config.json>"""
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from modeling import BACKBONES, EmotionClassifier, load_tokenizer  # noqa: E402

BACKBONE, HEAD, LR, BS, EPOCH, MAXLEN, DROPOUT = 'indobertweet-base', 'cls', 2e-5, 16, 4, 128, 0.1
LAB = ['bukan', 'krisis']


def main():
    c = json.load(open(sys.argv[1]))
    out, seed = c['out_dir'], c['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.type == 'cuda'
    tok = load_tokenizer(BACKBONES[BACKBONE])

    def baca(p):
        return pd.read_csv(p).dropna(subset=['text']).reset_index(drop=True)

    tr, va = baca(c['train']), baca(c['val'])

    def batches(df, shuffle):
        idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
        for k in range(0, len(idx), BS):
            b = df.iloc[idx[k:k + BS]]
            enc = tok(b.text.astype(str).tolist(), truncation=True, max_length=MAXLEN, padding=True, return_tensors='pt')
            enc = {x: v.to(dev) for x, v in enc.items() if x in ('input_ids', 'attention_mask', 'token_type_ids')}
            yield enc, torch.tensor([LAB.index(l) for l in b.label])

    @torch.no_grad()
    def logits_of(model, df):
        model.eval()
        res = []
        for enc, _ in batches(df, False):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                res.append(model(**enc).float().cpu())
        return torch.cat(res)

    model = EmotionClassifier(BACKBONES[BACKBONE], HEAD, DROPOUT, n_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    langkah = EPOCH * ((len(tr) + BS - 1) // BS)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    ce = nn.CrossEntropyLoss()
    y_va = torch.tensor([LAB.index(l) for l in va.label])
    terbaik, sabar, t0, hist, ep_terbaik = 1e9, 0, time.time(), [], 1
    for ep in range(1, EPOCH + 1):
        model.train()
        for enc, y in batches(tr, True):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                loss = ce(model(**enc).float(), y.to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        vl = ce(logits_of(model, va), y_va).item()
        hist.append({'epoch': ep, 'val_loss': vl})
        print(json.dumps(hist[-1]), flush=True)
        if vl < terbaik:
            terbaik, sabar, ep_terbaik = vl, 0, ep
            torch.save(model.state_dict(), os.path.join(out, 'model.pt'))
        else:
            sabar += 1
            if sabar >= 1:
                break
    model.load_state_dict(torch.load(os.path.join(out, 'model.pt'), map_location=dev, weights_only=True))

    lv = logits_of(model, va)
    T = nn.Parameter(torch.ones(1))
    o = torch.optim.LBFGS([T], lr=0.05, max_iter=200)

    def closure():
        o.zero_grad()
        l = ce(lv / T.clamp(min=0.05), y_va)
        l.backward()
        return l

    o.step(closure)
    T = float(T.clamp(min=0.05).item())
    pv = torch.softmax(lv / T, -1)[:, 1].numpy()
    yv = y_va.numpy()

    def pada(p, y, t):
        P, R, F, _ = precision_recall_fscore_support(y, (p >= t).astype(int), labels=[1], zero_division=0)
        return P[0], R[0], F[0]

    # ambang rujuk: F1 tertinggi dengan recall >= 0,90; ambang hati-hati: ambang tertinggi dengan recall >= 0,97
    kand = np.round(np.arange(0.05, 0.96, 0.01), 2)
    ok = [(pada(pv, yv, t)[2], t) for t in kand if pada(pv, yv, t)[1] >= 0.90]
    ak = float(max(ok)[1] if ok else max(kand, key=lambda t: pada(pv, yv, t)[1]))
    hati = [t for t in kand if t <= ak and pada(pv, yv, t)[1] >= 0.97]
    ah = float(max(hati) if hati else min(kand))

    for nama, p in c['prediksi'].items():
        df = baca(p)
        pk = pv if nama == 'val_gabungan' else torch.softmax(logits_of(model, df) / T, -1)[:, 1].numpy()
        df.assign(p_krisis=pk.round(5)).to_csv(os.path.join(out, f'pred_{nama}.csv'), index=False)
    json.dump({'backbone': BACKBONE, 'head': HEAD, 'max_len': MAXLEN, 'dropout': DROPOUT, 'labels': LAB,
               'temperature': T, 'ambang_krisis': ak, 'ambang_hati': ah, 'epoch_terbaik': ep_terbaik, 'lr': LR,
               'batch': BS, 'seed': seed, 'data_latih': os.path.basename(c['train']),
               'data_val': os.path.basename(c['val']), 'history': hist,
               'durasi_menit': round((time.time() - t0) / 60, 1)}, open(os.path.join(out, 'info.json'), 'w'), indent=1)
    print('SELESAI', out, flush=True)


if __name__ == '__main__':
    main()
