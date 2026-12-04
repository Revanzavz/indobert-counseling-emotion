"""Kandidat kelas neutral dari DailyDialog (label "no emotion").

5 sampai 45 kata, tanpa tanda seru dan kata emosi, satu ujaran per dialog, pertanyaan paling banyak 30%,
distribusi panjang disamakan dengan EmpatheticDialogues. Keluaran: data/interim/neutral_kandidat_en.csv
"""
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
INTERIM = os.path.join(ROOT, 'data', 'interim')
os.makedirs(INTERIM, exist_ok=True)
SEED = 42
N_TARGET = 1000
DD_JSON = os.path.join(RAW, 'dailydialog', 'dialogues.json')
ED_DIR = os.path.join(RAW, 'empatheticdialogues')

EMO_WORDS = r"""\b(happy|happily|happiness|glad|joy|joyful|excited|exciting|thrilled|delighted|love|loved|lovely|
adore|proud|grateful|thankful|hope|hopeful|wonderful|great|awesome|amazing|fantastic|terrific|fun|
sad|sadly|sadness|unhappy|upset|depressed|lonely|miss|missed|cry|cried|crying|tears|sorry|regret|
disappointed|disappointing|heartbroken|devastated|ashamed|guilty|embarrassed|
angry|anger|mad|furious|annoyed|annoying|irritated|hate|hated|jealous|frustrated|frustrating|
afraid|scared|scary|fear|feared|terrified|terrible|horrible|awful|worried|worry|worrying|anxious|
nervous|panic|stress|stressed|stressful|shocked|surprised|surprise|disgusted|disgusting|
feel|feeling|felt|emotional|nice|beautiful|pleased|enjoy|enjoyed|poor|unfortunately|fortunately|
congratulations|wow|oh|ah|hmm|haha|oops|damn|god|gosh)\b"""
EMO_RE = re.compile(EMO_WORDS.replace('\n', ''), re.I)

def nwords(s):
    return len(s.split())

dd = json.load(open(DD_JSON))
rows = []
for dlg in dd:
    for t in dlg['turns']:
        rows.append(dict(dialogue_id=dlg['dialogue_id'], data_split=dlg['data_split'],
                         topic='|'.join(dlg.get('domains', [])), utt_idx=t['utt_idx'],
                         text_en=' '.join(t['utterance'].split()), emotion=t['emotion']))
df = pd.DataFrame(rows)
stat = {'dd_dialog': len(dd), 'dd_utt': len(df),
        'dd_no_emotion': int((df.emotion == 'no emotion').sum())}
ne = df[df.emotion == 'no emotion'].copy()
ne['nw'] = ne.text_en.map(nwords)
ne = ne[(ne.nw >= 5) & (ne.nw <= 45)]
stat['after_len'] = len(ne)
ne = ne[~ne.text_en.str.contains('!', regex=False)]
stat['after_exclaim'] = len(ne)
ne = ne[~ne.text_en.str.contains(EMO_RE)]
stat['after_emoword'] = len(ne)
ne['norm'] = ne.text_en.str.lower().str.replace(r'[^a-z0-9 ]', '', regex=True).str.strip()
ne = ne.drop_duplicates('norm')
stat['after_dedup'] = len(ne)
ne['is_q'] = ne.text_en.str.strip().str.endswith('?')
ne = ne.sample(frac=1, random_state=SEED).drop_duplicates('dialogue_id')
stat['after_one_per_dialog'] = len(ne)

# distribusi panjang disamakan dengan ujaran pertama pembicara EmpatheticDialogues
emap = {'anger': ['angry', 'furious', 'jealous', 'annoyed'],
        'fear': ['afraid', 'anxious', 'terrified', 'apprehensive'],
        'happy': ['joyful', 'excited', 'proud', 'grateful', 'content', 'hopeful', 'confident', 'caring'],
        'sadness': ['sad', 'devastated', 'lonely', 'disappointed', 'ashamed', 'guilty', 'nostalgic', 'sentimental']}
keep = {e for v in emap.values() for e in v}
edw = []
for sp in ['train', 'valid', 'test']:
    with open(f'{ED_DIR}/{sp}.csv', encoding='utf-8') as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip('\n').split(',')
            if len(p) >= 6 and p[1] == '1' and p[2] in keep:
                edw.append(nwords(p[5].replace('_comma_', ',')))
edw = np.array(edw)
bins = [5, 8, 11, 14, 17, 20, 25, 30, 46]
ed_hist = np.histogram(np.clip(edw, 5, 45), bins=bins)[0]
ed_prop = ed_hist / ed_hist.sum()
ne['bin'] = pd.cut(ne.nw, bins=bins, right=False, labels=False)

picked = []
for b, p in enumerate(ed_prop):
    k = int(round(p * N_TARGET))
    pool = ne[ne.bin == b]
    q = pool[pool.is_q]; s = pool[~pool.is_q]
    kq = min(len(q), int(k * 0.30)); ks = min(len(s), k - kq)
    if ks < k - kq:
        kq = min(len(q), k - ks)
    picked.append(s.sample(ks, random_state=SEED)); picked.append(q.sample(kq, random_state=SEED))
out = pd.concat(picked).sample(frac=1, random_state=SEED).reset_index(drop=True)
out.insert(0, 'id', [f'dd_neu_{i:04d}' for i in range(len(out))])
out['label'] = 'neutral'
out = out[['id', 'label', 'text_en', 'nw', 'is_q', 'dialogue_id', 'data_split', 'topic', 'utt_idx']]
out.to_csv(os.path.join(INTERIM, 'neutral_kandidat_en.csv'), index=False)

stat['final'] = len(out)
stat['final_question_pct'] = round(100 * out.is_q.mean(), 1)
stat['len_median_final'] = float(out.nw.median()); stat['len_median_ed'] = float(np.median(edw))
stat['len_p90_final'] = float(out.nw.quantile(.9)); stat['len_p90_ed'] = float(np.quantile(edw, .9))
stat['topics'] = out.topic.value_counts().to_dict()
json.dump(stat, open(os.path.join(INTERIM, 'neutral_seleksi_stats.json'), 'w'), indent=1)
print(json.dumps(stat, indent=1))
