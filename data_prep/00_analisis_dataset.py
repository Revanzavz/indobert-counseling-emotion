"""Analisis awal data mentah Riccosan dan EmpatheticDialogues: distribusi label, duplikat, konflik label, panjang teks."""
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'results', 'analisis_dataset')
os.makedirs(OUT, exist_ok=True)
R = {}

rdir = os.path.join(RAW, 'riccosan')
frames = []
for f in sorted(glob.glob(rdir + '/*.csv')):
    d = pd.read_csv(f, sep='\t', dtype=str, keep_default_na=False, quoting=3)
    d['file'] = os.path.basename(f)
    frames.append(d)
ric = pd.concat(frames, ignore_index=True)
ric.columns = [c.strip() for c in ric.columns]
ric['Tweet'] = ric['Tweet'].str.strip()
ric['Label'] = ric['Label'].str.strip()
R['ric_total'] = len(ric)
R['ric_label_counts6'] = ric['Label'].value_counts().to_dict()
R['ric_file_label_mismatch'] = int((ric['file'].str.replace('Data.csv', '') != ric['Label']).sum())
map5 = {'Anger': 'anger', 'Fear': 'fear', 'Joy': 'happy', 'Love': 'happy', 'Sad': 'sadness', 'Neutral': 'neutral'}
ric['label5'] = ric['Label'].map(map5)
c5 = ric['label5'].value_counts()
R['ric_label_counts5'] = c5.to_dict()
R['ric_pct5'] = (c5 / c5.sum() * 100).round(2).to_dict()
R['ric_imbalance_ratio5'] = round(c5.max() / c5.min(), 2)
c6 = ric['Label'].value_counts()
R['ric_imbalance_ratio6'] = round(c6.max() / c6.min(), 2)

def norm_entropy(c):
    p = c / c.sum()
    return round(float(-(p * np.log(p)).sum() / np.log(len(c))), 4)
R['ric_balance_entropy5'] = norm_entropy(c5)
R['ric_balance_entropy6'] = norm_entropy(c6)


def normtxt(s):
    s = re.sub(r'\s+', ' ', s.lower())
    return re.sub(r'[^\w\s]', '', s).strip()
ric['norm'] = ric['Tweet'].map(normtxt)
R['ric_empty'] = int((ric['norm'] == '').sum())
R['ric_exact_dup_rows'] = int(ric.duplicated(['Tweet']).sum())
R['ric_norm_dup_rows'] = int(ric.duplicated(['norm']).sum())
g = ric.groupby('norm')['Label'].nunique()
conflict = g[g > 1].index
R['ric_conflicting_label_texts'] = int(len(conflict))
R['ric_conflict_examples'] = ric[ric['norm'].isin(conflict)].sort_values('norm')[['Tweet', 'Label']].head(12).values.tolist()
g5 = ric.groupby('norm')['label5'].nunique()
R['ric_conflicting_after_merge'] = int((g5 > 1).sum())
dups_within = ric[ric.duplicated('norm', keep=False)]
R['ric_dup_by_label'] = dups_within.groupby('Label').size().to_dict()

ric['nwords'] = ric['Tweet'].str.split().str.len()
R['ric_len_words'] = ric['nwords'].describe(percentiles=[.5, .9, .95, .99]).round(1).to_dict()
R['ric_len_by_label'] = ric.groupby('label5')['nwords'].median().to_dict()
R['ric_short_le2'] = int((ric['nwords'] <= 2).sum())
R['ric_short_examples'] = ric[ric['nwords'] <= 2][['Tweet', 'Label']].sample(12, random_state=1).values.tolist()
R['ric_url'] = int(ric['Tweet'].str.contains(r'http|www\.', regex=True).sum())
R['ric_mention'] = int(ric['Tweet'].str.contains(r'@\w', regex=True).sum())
R['ric_hashtag'] = int(ric['Tweet'].str.contains(r'#\w', regex=True).sum())
R['ric_nonascii'] = int(ric['Tweet'].str.contains(r'[^\x00-\x7F]', regex=True).sum())
R['ric_uppercase'] = int(ric['Tweet'].str.contains(r'[A-Z]', regex=True).sum())

# persentase teks yang memuat kata pemicu kelasnya
trig = {'anger': r'\b(marah|kesel|kesal|emosi|benci|anjir|anjing|bangsat|goblok|bodoh)\b',
        'fear': r'\b(takut|cemas|khawatir|was-was|ngeri|panik|gelisah)\b',
        'happy': r'\b(senang|seneng|bahagia|suka|sayang|cinta|gembira|syukur|bangga)\b',
        'sadness': r'\b(sedih|kecewa|nangis|galau|hancur|sakit hati|kangen|rindu)\b',
        'neutral': r'$^'}
kw = {}
for lab, pat in trig.items():
    if lab == 'neutral':
        continue
    m = ric['Tweet'].str.lower().str.contains(pat, regex=True)
    kw[lab] = {'in_class_pct': round(100 * m[ric['label5'] == lab].mean(), 1),
               'in_other_pct': round(100 * m[ric['label5'] != lab].mean(), 1)}
R['ric_keyword_shortcut'] = kw

tr, tmp = train_test_split(ric, test_size=0.2, stratify=ric['label5'], random_state=42)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp['label5'], random_state=42)
R['ric_split_sizes'] = [len(tr), len(va), len(te)]
R['ric_test_support'] = te['label5'].value_counts().to_dict()
R['ric_train_test_overlap'] = int(te['norm'].isin(set(tr['norm'])).sum())


def load_ed(path):
    rows = []
    with open(path, encoding='utf-8') as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip('\n').split(',')
            if len(p) < 6:
                continue
            rows.append(dict(conv_id=p[0], utt_idx=int(p[1]), context=p[2], prompt=p[3].replace('_comma_', ','),
                             speaker=p[4], utterance=p[5].replace('_comma_', ','), nfields=len(p)))
    return pd.DataFrame(rows)
eds = {s: load_ed(os.path.join(RAW, 'empatheticdialogues', f'{s}.csv')) for s in ['train', 'valid', 'test']}
ed = pd.concat([d.assign(split=s) for s, d in eds.items()], ignore_index=True)
R['ed_rows'] = {s: len(d) for s, d in eds.items()}
R['ed_convs'] = {s: d['conv_id'].nunique() for s, d in eds.items()}
R['ed_bad_field_rows'] = int((ed['nfields'] != 8).sum())
conv = ed.groupby(['split', 'conv_id']).first().reset_index()
R['ed_n_emotions'] = conv['context'].nunique()
R['ed_conv_per_emotion'] = conv['context'].value_counts().to_dict()
R['ed_utts_per_conv'] = ed.groupby('conv_id').size().describe().round(2).to_dict()

emap = {'anger': ['angry', 'furious', 'jealous', 'annoyed'],
        'fear': ['afraid', 'anxious', 'terrified', 'apprehensive'],
        'happy': ['joyful', 'excited', 'proud', 'grateful', 'content', 'hopeful', 'confident', 'caring'],
        'sadness': ['sad', 'devastated', 'lonely', 'disappointed', 'ashamed', 'guilty', 'nostalgic', 'sentimental']}
inv = {e: k for k, v in emap.items() for e in v}
conv['target'] = conv['context'].map(inv)
ed['target'] = ed['context'].map(inv)
used = set(inv)
R['ed_unmapped_labels'] = sorted(set(conv['context']) - used)
R['ed_unmapped_conv_count'] = int(conv['target'].isna().sum())
R['ed_conv_per_target'] = conv['target'].value_counts().to_dict()
R['ed_conv_per_target_by_source'] = {k: {e: int((conv['context'] == e).sum()) for e in v} for k, v in emap.items()}
R['ed_utt_per_target'] = ed['target'].value_counts().to_dict()
first = ed[ed['utt_idx'] == 1]
R['ed_first_utt_per_target'] = first['target'].value_counts().to_dict()
R['ed_listener_share_pct'] = round(100 * (ed['utt_idx'] % 2 == 0).mean(), 1)
ed['nwords'] = ed['utterance'].str.split().str.len()
conv['pwords'] = conv['prompt'].str.split().str.len()
R['ed_utt_len_words'] = ed['nwords'].describe(percentiles=[.5, .9, .95]).round(1).to_dict()
R['ed_first_len_words'] = ed[ed['utt_idx'] == 1]['nwords'].describe(percentiles=[.5, .9, .95]).round(1).to_dict()
R['ed_prompt_len_words'] = conv['pwords'].describe(percentiles=[.5, .9, .95]).round(1).to_dict()
R['ed_dup_first_utt'] = int(first.duplicated('utterance').sum())
lis = ed[(ed['utt_idx'] == 2) & ed['target'].notna()].sample(6, random_state=3)
R['ed_listener_examples'] = lis[['context', 'utterance']].values.tolist()
spk = ed[(ed['utt_idx'] == 1) & ed['target'].notna()].sample(6, random_state=3)
R['ed_speaker_examples'] = spk[['context', 'utterance']].values.tolist()

R['neutral_train_available'] = int((tr['label5'] == 'neutral').sum())

json.dump(R, open(os.path.join(OUT, 'statistik.json'), 'w'), indent=1, ensure_ascii=False, default=str)

S = R
BLUE, TXT, SEC = '#2a78d6', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def bars(ax, d, title):
    b = ax.bar(list(d), list(d.values()), color=BLUE, width=0.6)
    for r, x in zip(b, d.values()):
        ax.text(r.get_x() + r.get_width() / 2, x, f'{x:,}'.replace(',', '.'), ha='center', va='bottom', fontsize=9)
    ax.set_title(title, loc='left', fontsize=11)
    ax.grid(axis='y', color='#ecebe6')
    ax.set_axisbelow(True)


fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bars(ax[0], S['ric_label_counts6'], 'Riccosan: 6 label asli')
bars(ax[1], {k: S['ric_label_counts5'][k] for k in ['happy', 'neutral', 'anger', 'sadness', 'fear']}, 'Riccosan: 5 kelas')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'distribusi_riccosan.png'), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bars(ax[0], {k: S['ed_conv_per_target'][k] for k in ['happy', 'sadness', 'anger', 'fear']}, 'EmpatheticDialogues: percakapan per kelas')
bars(ax[1], {'dipakai (4 kelas)': sum(S['ed_conv_per_target'].values()), 'dibuang (8 label)': S['ed_unmapped_conv_count']}, 'EmpatheticDialogues: cakupan pemetaan')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'distribusi_ed.png'), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
f = ed[ed.utt_idx == 1]
for a, x, judul in [(ax[0], ric['nwords'], 'Riccosan: panjang tweet (kata)'),
                    (ax[1], f['nwords'].clip(upper=80), 'ED: panjang ujaran pertama pembicara (kata)')]:
    a.hist(x, bins=35, color=BLUE)
    a.axvline(x.quantile(.95), color=SEC, ls='--', lw=1)
    a.set_title(judul, loc='left')
    a.grid(axis='y', color='#ecebe6')
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'panjang_teks.png'), dpi=150)
plt.close(fig)
