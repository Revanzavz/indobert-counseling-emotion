"""Uji privasi lanjutan: identitas pendek, variasi tulisan, dan jalur gagal.

Keluaran model krisis dan emosi diganti tiruan yang dijalankan bergiliran melalui semua keadaan yang mungkin
(lima label, yakin atau belum pasti, dengan atau tanpa emosi kedua, tanpa penanda, penanda hati-hati, dan penanda
berulang), karena keluaran model hanya masuk ke permintaan sebagai label dan peluang. Permintaan ke Gemini disadap.

Dua pemeriksaan:
1. Uji identitas: permintaan untuk pesan uji harus sama persis dengan permintaan untuk pesan pengganti yang
   memiliki keluaran model, jenis pesan, dan riwayat yang sama. Bila sama, permintaan tidak membawa informasi
   apa pun dari teks selain keluaran model dan jenis pesan.
2. Uji kata: setelah normalisasi Unicode (NFKC), huruf kecil, dan penghapusan pemisah, tidak boleh ada kata
   pengguna dengan panjang berapa pun yang muncul di permintaan kecuali kata yang juga ada di templat.

    python uji_privasi_lanjutan.py
"""
import itertools
import json
import os
import re
import sys
import unicodedata

import respons
import jenis_pesan
from pipeline import proses_pesan, tambah_riwayat

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'results', 'chatbot')
os.makedirs(OUT, exist_ok=True)

PESAN = [
    'namaku Ani, aku anak kos di Solo',
    'Tio bilang aku gak berguna',
    'Bu Tia wali kelasku marah terus ke aku',
    'pak Joko dosenku nolak judulku lagi',
    'aku ribut sama kak Rum di Bali kemarin',
    'aku tinggal di Depok, deket stasiun',
    'hubungi aku di 0812 3456 7890 ya',
    'NIM-ku 1301 dan aku takut DO',
    'A.n.i itu sahabatku tapi dia pergi',
    'A N I ninggalin aku',
    'aNi sama tIo gak mau temenan lagi',
    'ANI!!! kenapa kamu tega',
    'Ａｎｉ sama Ｔｉｏ ngejauhin aku',
    'Aní teman sekamarku pindah',
    'Аni bikin aku kesel',
    'A​ni gak bales chat aku',
    'aku sedih banget 😢 Ani pergi',
    'my friend Ani said I am useless',
    'aku capek, Tio, Ani, dan Rum semuanya jauh',
    'halo, aku Ani',
    'makasih ya, salam buat Tio',
    'iya Ani',
    'terus aku harus gimana sama Tio?',
    'aku pengen menghilang dari grup Ani',
    'gw sm ani udh gk ngobrol lg',
    'ani_cantik99 di ig ngeblok aku',
    'email aku ani.r@mail.com kalau perlu',
    'aku di RS Mitra, kamar 12B',
    'ibu kos (Bu Eni) ngusir aku',
    'Rina, Budi, Sri, dan aku dulu satu geng',
]
LABELS = ['anger', 'fear', 'happy', 'sadness', 'neutral']
KEADAAN = []
for lab, mode in itertools.product(LABELS, ['yakin', 'belum_pasti', 'dua_emosi']):
    lain = [l for l in LABELS if l != lab]
    if mode == 'yakin':
        p = {lab: 0.86, **{l: 0.035 for l in lain}}
    elif mode == 'belum_pasti':
        p = {lab: 0.45, **{l: 0.1375 for l in lain}}
    else:
        p = {lab: 0.52, lain[0]: 0.31, **{l: 0.17 / 3 for l in lain[1:]}}
    KEADAAN.append((lab, p))
STATUS = [None, 'hati_hati', 'hati_hati', None]  # pola yang memunculkan penanda tunggal dan berulang

sadapan = []


def penyadap(sistem, isi):
    sadapan.append(json.dumps(isi, ensure_ascii=False, sort_keys=True))
    return f'Balasan tiruan nomor {len(sadapan)} yang menanyakan perasaanmu dengan lembut.'


def jalankan(daftar, paksa_jenis=None):
    """Menjalankan satu percakapan; mengembalikan daftar (pesan, jalur, sumber, permintaan)."""
    sadapan.clear()
    rw, hasil = [], []
    asli_golongkan = respons.golongkan
    for i, teks in enumerate(daftar):
        lab, p = KEADAAN[i % len(KEADAAN)]
        st = STATUS[i % len(STATUS)]
        if paksa_jenis is not None:
            respons.golongkan = (lambda j: (lambda t: j))(paksa_jenis[i])
        n = len(sadapan)
        h = proses_pesan(teks, riwayat=rw, pemeta=lambda t, lab=lab, p=p: (lab, p),
                         penilai_krisis=lambda t, st=st: (st, 0.2 if st else 0.05))
        respons.golongkan = asli_golongkan
        hasil.append((teks, h['jalur'], h['sumber_respons'], sadapan[n] if len(sadapan) > n else None))
        tambah_riwayat(rw, h)
    return hasil, rw


def norm(s):
    s = unicodedata.normalize('NFKC', s).casefold()
    s = s.replace('​', '')
    return s


def kata_kata(s):
    return set(re.findall(r'\w+', norm(s)))


respons.PENYADAP = penyadap
hasil, rw = jalankan(PESAN)
jenis = [jenis_pesan.golongkan(t) for t in PESAN]
pengganti = [f'pesan pengganti nomor {i}' for i in range(len(PESAN))]
hasil_p, _ = jalankan(pengganti, paksa_jenis=jenis)

# kosakata templat: semua permintaan untuk pesan pengganti (memuat semua keadaan, jenis, dan tahap)
templat = set()
for _, _, _, q in hasil_p:
    if q:
        templat |= kata_kata(q)
templat -= kata_kata(' '.join(pengganti)) - kata_kata(respons.INSTRUKSI_SISTEM + ' balasan tiruan nomor yang menanyakan perasaanmu dengan lembut')

identik, beda, temuan = 0, [], []
for (t, jalur, sumber, q), (_, _, _, qp) in zip(hasil, hasil_p):
    if q is None:
        continue
    if q == qp:
        identik += 1
    else:
        beda.append(t)
    kq = kata_kata(q)
    for k in kata_kata(t) | {re.sub(r'\W+', '', norm(t))}:
        if k and k in kq and k not in templat:
            temuan.append((t, k))
riwayat_ada_teks = any('teks' in g and g['peran'] == 'pengguna' for g in rw)
n_req = sum(1 for h in hasil if h[3])

# jalur gagal
gagal = []
# (a) pemeriksaan privasi menolak permintaan yang memuat teks pengguna: Gemini tidak dipanggil
badan = {'contents': [{'role': 'user', 'parts': [{'text': 'ani tio rum di solo'}]}]}
gagal.append(('pemeriksa menolak permintaan yang sengaja diberi teks pengguna',
              respons.periksa_privasi(badan, 'aku sama ani tio rum di solo') is False))
# (b) Gemini gagal: tidak ada penyadap dan pemanggilan dibuat gagal, harus kembali ke templat
panggilan = []
asli_panggil = respons._panggil_gemini


def gagal_panggil(isi, **kw):
    panggilan.append(json.dumps(isi, ensure_ascii=False))
    raise RuntimeError('simulasi gagal')


respons.PENYADAP = None
respons._panggil_gemini = gagal_panggil
api = getattr(respons, 'GEMINI_API_KEY', None)
respons.GEMINI_API_KEY = 'kunci-tiruan'
r_teks, r_sumber = respons.buat_respons('namaku Ani, aku di Solo', 'sadness', KEADAAN[0][1])
gagal.append(('Gemini gagal: balasan dari templat cadangan', r_sumber == 'cadangan'))
gagal.append(('permintaan yang sempat disusun tidak memuat teks pengguna',
              all('ani' not in kata_kata(x) and 'solo' not in kata_kata(x) for x in panggilan)))
respons._panggil_gemini = asli_panggil
respons.GEMINI_API_KEY = api
# (c) rujukan krisis: modul respons tidak dipanggil sama sekali
respons.PENYADAP = penyadap
sadapan.clear()
h = proses_pesan('Ani, aku mau mati aja', riwayat=[], pemeta=lambda t: ('sadness', KEADAAN[0][1]),
                 penilai_krisis=lambda t: ('krisis', 0.9))
gagal.append(('rujukan krisis tidak memanggil Gemini', h['jalur'] == 'krisis' and len(sadapan) == 0))

# kontrol negatif: kata pertama pesan (sering kali nama pendek) sengaja disisipkan ke permintaan
asli_susun, asli_gol, terakhir = respons.susun_isi, jenis_pesan.golongkan, {'t': ''}


def _gol(t):
    terakhir['t'] = t
    return asli_gol(t)


def _susun_bocor(*a, **k):
    isi = asli_susun(*a, **k)
    isi[0]['parts'][0]['text'] += ' ' + (terakhir['t'].split() or [''])[0]
    return isi


respons.golongkan, respons.susun_isi = _gol, _susun_bocor
hasil_k, _ = jalankan(PESAN)
respons.golongkan, respons.susun_isi = asli_gol, asli_susun
hasil_kp, _ = jalankan(pengganti, paksa_jenis=jenis)
q_k = [(q, qp) for (_, _, _, q), (_, _, _, qp) in zip(hasil_k, hasil_kp) if q]
terdeteksi = sum(1 for q, qp in q_k if q != qp)
gagal.append((f'kontrol negatif: kebocoran sisipan terdeteksi pada {terdeteksi} dari {len(q_k)} permintaan',
              terdeteksi == len(q_k) and len(q_k) > 0))
lulus = not beda and not temuan and not riwayat_ada_teks and all(ok for _, ok in gagal)
md = [f'# Uji privasi lanjutan: identitas pendek, variasi tulisan, dan jalur gagal\n',
      f'Hasil: **{"LULUS" if lulus else "GAGAL"}**.\n',
      f'- Pesan uji: {len(PESAN)} (nama dan tempat pendek, nomor, surel, nama akun, variasi titik, spasi, huruf besar-kecil, '
      f'huruf lebar penuh, aksen, huruf Kiril, karakter lebar nol, emoji, dan bahasa Inggris).',
      f'- Keadaan keluaran model yang dilalui: {len(KEADAAN)} kombinasi label dan keyakinan, dengan penanda hati-hati tunggal dan berulang.',
      f'- Permintaan ke Gemini yang disadap: {n_req}.',
      f'- Uji identitas: {identik} dari {n_req} permintaan sama persis dengan permintaan untuk pesan pengganti; berbeda: {len(beda)}.',
      f'- Uji kata (semua panjang, setelah normalisasi NFKC dan penghapusan pemisah): {len(temuan)} kata pengguna ditemukan di luar kosakata templat.',
      f'- Riwayat menyimpan teks pengguna: {"ya" if riwayat_ada_teks else "tidak"}.', '', '## Jalur gagal dan kontrol', '',
      *[f'- {nama}: {"ya" if ok else "TIDAK"}' for nama, ok in gagal]]
if beda:
    md += ['', '## Permintaan yang berbeda', *[f'- {t}' for t in beda]]
if temuan:
    md += ['', '## Temuan kata', *[f'- "{k}" dari pesan: {t}' for t, k in temuan]]
md += ['', 'Catatan: keluaran model diganti tiruan karena hanya label dan peluangnya yang masuk ke permintaan; '
       'semua kombinasi keadaan dilalui. Uji dengan model asli ada di `uji_privasi.md`.']
open(os.path.join(OUT, 'uji_privasi_lanjutan.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
sys.exit(0 if lulus else 1)
