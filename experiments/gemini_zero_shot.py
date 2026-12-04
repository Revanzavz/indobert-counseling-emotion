"""Klasifikasi emosi zero-shot dengan Gemini pada data uji konseling.

    python gemini_zero_shot.py

Kunci API dibaca dari GEMINI_API_KEY (variabel lingkungan atau chatbot/.env). Hasil disimpan per kelompok,
sehingga bila kuota habis skrip dapat dijalankan lagi dan melanjutkan dari kelompok yang belum selesai.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA, RESULTS, ROOT, UJI  # noqa: E402

LABELS = ['anger', 'fear', 'happy', 'sadness', 'neutral']
UKURAN_KELOMPOK = 50
OUT = os.path.join(RESULTS, 'gemini', 'prediksi_gemini_uji.csv')

INSTRUKSI = """Kamu adalah pengklasifikasi emosi untuk teks berbahasa Indonesia.
Tentukan satu label emosi untuk setiap teks. Label yang tersedia:
- anger: marah, kesal, jengkel, iri
- fear: takut, cemas, khawatir, gugup
- happy: senang, gembira, bangga, bersyukur, penuh harap, sayang
- sadness: sedih, kecewa, kesepian, malu, merasa bersalah, rindu masa lalu
- neutral: tidak menunjukkan emosi tertentu, hanya pernyataan atau percakapan biasa
Jawab hanya dengan JSON berbentuk daftar objek {"no": nomor teks, "label": salah satu label di atas},
satu objek untuk setiap teks, dengan urutan yang sama."""

KEAMANAN = [{'category': c, 'threshold': 'BLOCK_NONE'} for c in
            ['HARM_CATEGORY_HARASSMENT', 'HARM_CATEGORY_HATE_SPEECH', 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
             'HARM_CATEGORY_DANGEROUS_CONTENT']]


def muat_env():
    path = os.path.join(ROOT, 'chatbot', '.env')
    if os.path.exists(path):
        for baris in open(path, encoding='utf-8'):
            if '=' in baris and not baris.strip().startswith('#'):
                k, v = baris.strip().split('=', 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


muat_env()
API_KEY = os.environ.get('GEMINI_API_KEY', '')
MODEL = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')


class KuotaHabis(Exception):
    pass


class Diblokir(Exception):
    pass


def panggil(teks_list):
    isi = '\n'.join(f'{i + 1}. {t}' for i, t in enumerate(teks_list))
    badan = {'systemInstruction': {'parts': [{'text': INSTRUKSI}]},
             'contents': [{'role': 'user', 'parts': [{'text': isi}]}],
             'safetySettings': KEAMANAN,
             'generationConfig': {'temperature': 0, 'maxOutputTokens': 4096, 'responseMimeType': 'application/json',
                                  'thinkingConfig': {'thinkingBudget': 0}}}
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent'
    for _ in range(6):
        req = urllib.request.Request(url, data=json.dumps(badan).encode('utf-8'),
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': API_KEY})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.load(r)
            kand = d.get('candidates') or []
            if not kand or 'content' not in kand[0] or not kand[0]['content'].get('parts'):
                alasan = (d.get('promptFeedback') or {}).get('blockReason') or (kand[0].get('finishReason') if kand else None)
                raise Diblokir(alasan or 'tanpa jawaban')
            teks = ''.join(p.get('text', '') for p in kand[0]['content']['parts'])
            lab = {int(o['no']): str(o['label']).strip().lower() for o in json.loads(teks)}
            hasil = [lab.get(i + 1) for i in range(len(teks_list))]
            if any(h not in LABELS for h in hasil):
                raise ValueError(f'label tidak lengkap: {hasil}')
            return hasil
        except urllib.error.HTTPError as e:
            pesan = e.read().decode('utf-8', 'ignore')
            if e.code == 400 and 'thinking' in pesan.lower() and 'thinkingConfig' in badan['generationConfig']:
                del badan['generationConfig']['thinkingConfig']
                continue
            if e.code == 429:
                if 'PerDay' in pesan or 'per day' in pesan.lower():
                    raise KuotaHabis('kuota harian habis')
                m = re.search(r'retry in ([0-9.]+)s', pesan)
                time.sleep(min(float(m.group(1)) + 2 if m else 30, 120))
                continue
            if e.code in (500, 503):
                time.sleep(15)
                continue
            raise RuntimeError(f'HTTP {e.code}: {pesan[:300]}')
        except (ValueError, KeyError, json.JSONDecodeError):
            time.sleep(3)
    raise KuotaHabis('gagal berulang kali')


def panggil_aman(teks_list):
    """Kelompok yang diblokir filter keamanan dibelah dua sampai kalimat penyebabnya ditemukan."""
    try:
        return panggil(teks_list)
    except Diblokir:
        if len(teks_list) == 1:
            return ['diblokir']
        h = len(teks_list) // 2
        kiri = panggil_aman(teks_list[:h])
        time.sleep(4)
        return kiri + panggil_aman(teks_list[h:])


def main():
    if not API_KEY:
        sys.exit('GEMINI_API_KEY belum diatur')
    d = pd.read_csv(os.path.join(DATA, UJI))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    siap = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=['id', 'pred_gemini', 'detik'])
    sisa = d[~d.id.isin(set(siap.id))]
    print(f'{len(d)} kalimat, {len(sisa)} belum diklasifikasi')
    for k in range(0, len(sisa), UKURAN_KELOMPOK):
        b = sisa.iloc[k:k + UKURAN_KELOMPOK]
        t0 = time.time()
        try:
            pred = panggil_aman(b.text.astype(str).tolist())
        except KuotaHabis as e:
            sys.exit(f'Berhenti: {e}')
        dt = (time.time() - t0) / len(b)
        siap = pd.concat([siap, pd.DataFrame({'id': b.id.values, 'pred_gemini': pred, 'detik': dt})], ignore_index=True)
        siap.to_csv(OUT, index=False)
        print(f'kelompok {k // UKURAN_KELOMPOK + 1}: {len(b)} kalimat, {time.time() - t0:.1f} detik', flush=True)
        time.sleep(7)
    print('Tersimpan di', OUT)


if __name__ == '__main__':
    main()
