"""EmoT (Saputri dkk., 2018) sebagai data uji tambahan berbahasa Indonesia asli.

Hanya train dan valid yang dipakai karena label test resmi tidak dibuka. love digabung ke happy, duplikat dan
teks berlabel ganda dibuang, begitu pula tweet yang juga ada di data Riccosan.
"""
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'emot')
TWEET = os.path.join(ROOT, 'data', 'tweet')
OUT = os.path.join(ROOT, 'data', 'emot')
os.makedirs(OUT, exist_ok=True)


def norm(s):
    return re.sub(r'\[username\]|\[url\]|[^a-z0-9]', '', str(s).lower())


e = pd.concat([pd.read_csv(os.path.join(RAW, f)) for f in ['train_preprocess.csv', 'valid_preprocess.csv']])
e['label'] = e.label.str.strip().str.lower().replace({'love': 'happy', 'sad': 'sadness'})
e = e.rename(columns={'tweet': 'text'})
e['n'] = e.text.map(norm)
awal = len(e)
e = e[~e.n.duplicated(keep=False) | ~e.duplicated(['n', 'label'])]
konflik = e.groupby('n').label.nunique()
e = e[~e.n.isin(konflik[konflik > 1].index)].drop_duplicates('n')
ric = pd.concat([pd.read_csv(os.path.join(TWEET, f'tahap1_{s}.csv')) for s in ['train', 'val', 'test']])
overlap = e.n.isin(set(ric.text.map(norm)))
e2 = e[~overlap & (e.n.str.len() > 0)].reset_index(drop=True)
e2.insert(0, 'id', [f'emot_{i:04d}' for i in range(len(e2))])
e2[['id', 'label', 'text']].to_csv(os.path.join(OUT, 'emot_uji.csv'), index=False, encoding='utf-8')
st = {'baris_awal': awal, 'setelah_dedup': len(e), 'tumpang_tindih_riccosan': int(overlap.sum()),
      'final': len(e2), 'per_kelas': e2.label.value_counts().to_dict()}
json.dump(st, open(os.path.join(OUT, 'statistik.json'), 'w'), indent=1)
print(json.dumps(st, indent=1))
