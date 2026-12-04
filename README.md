# Pemetaan Emosi Pengguna Berbasis Teks Menggunakan IndoBERT untuk Chatbot Konseling Virtual

Kode, data, dan hasil Tugas Akhir S1 Informatika, Fakultas Informatika, Telkom University.

Pesan pengguna dipetakan ke lima kelas emosi (anger, fear, happy, sadness, neutral) dengan model IndoBERT. Peta emosi itu menjadi satu-satunya informasi yang dikirim ke Gemini untuk menyusun balasan, sehingga teks pengguna tidak pernah keluar dari komputer lokal. Pesan yang mengarah ke ide bunuh diri atau menyakiti diri dialihkan oleh model deteksi krisis terpisah ke pesan rujukan.

## Hasil utama

Data uji: 366 kalimat konseling berlabel bersih (400 kalimat uji dikurangi 34 kalimat ambigu).

| Model | Macro F1 | Weighted F1 |
|---|---|---|
| Model acuan (IndoBERTweet dua tahap, data latih label asli) | 0,761 | 0,761 |
| Model final (IndoBERT-large-p1, tahap kedua saja, data latih label ulang) | **0,833** | **0,837** |
| Gemini 2.5 Flash zero-shot (pembanding) | 0,885 | 0,886 |

| Temuan | Angka | Notebook |
|---|---|---|
| Pelabelan ulang data latih menaikkan macro F1 rata-rata tiga seed | 0,724 menjadi 0,774 (selisih +0,049; CI 95% +0,011 sampai +0,088) | E1 |
| Dua tahap dibanding satu tahap dan tahap kedua saja | tidak berbeda nyata pada data konseling setelah koreksi Holm | E2 sampai E4 |
| Gemini dibanding model final | +0,052 (CI 95% +0,008 sampai +0,097); setara pada kalimat tersurat dan neutral (p 0,88) | 06 |
| Tweet EmoT, empat kelas | model final 0,636, model acuan 0,680 | 07 |
| Deteksi krisis pada 50 pesan uji | 20 dari 30 pesan krisis dirujuk, 6 diberi penanda hati-hati, 2 dari 20 pesan biasa salah rujuk | 08 |

Rincian setiap tabel ada di folder `results/`.

## Struktur

```
src/            model, pelatihan satu run, normalisasi teks, prediksi
experiments/    Fase 1 sampai 4 (fase1_4.py) dan notebook E1 sampai E4, model final, pembanding, EmoT, model krisis
data_prep/      penyusunan data dari dataset mentah
data/           data konseling, label ulang, 50 pesan uji chatbot, pedoman pelabelan
chatbot/        alur chatbot: deteksi krisis, pemetaan emosi, modul respons, bot Telegram, pengujian
results/        hasil yang dilaporkan di buku TA
```

Bobot model (`models/`) dan folder run (`runs/`) tidak disertakan karena ukurannya besar.

## Lingkungan

Python 3.12. Pelatihan dijalankan pada RTX 3050 Laptop 4 GB; IndoBERT-large memakai batch 4 dengan akumulasi gradien 4 dan gradient checkpointing.

```
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Alur

1. **Data.** `data/konseling/` sudah berisi data konseling yang dipakai. Data tweet, data krisis, dan EmoT dibangun ulang dari sumber aslinya dengan skrip di `data_prep/` (lihat `data/README.md`).
2. **Fase 1 sampai 4** (data tweet): `python experiments/fase1_4.py`, lalu `python experiments/fase1_4.py --rekap`.
3. **Notebook** di `experiments/`, dijalankan berurutan dari folder `experiments/`:

| Notebook | Isi |
|---|---|
| `01_e1_pelabelan_ulang` | pengaruh pelabelan ulang (label asli, label ulang, label ulang dengan weighted CE) |
| `02_e2_skenario` | dua tahap, tahap kedua saja, satu tahap, lapisan cls, normalisasi, IndoBERT-base-p1 |
| `03_e3_model_dasar` | empat model dasar lain pada skenario dua tahap dan tahap kedua saja |
| `04_e4_satu_tahap_ce` | satu tahap dengan cross-entropy biasa |
| `05_model_final` | pelatihan ulang model final, evaluasi, paket model, kecepatan CPU |
| `06_banding_gemini` | perbandingan dengan Gemini 2.5 Flash zero-shot |
| `07_evaluasi_emot` | pengujian pada tweet EmoT |
| `08_model_krisis` | enam varian model deteksi krisis dan evaluasi 50 pesan uji |

Setiap run yang sudah selesai dilewati, sehingga notebook aman dijalankan ulang. Semua run memakai seed 42, 43, dan 44. Uji selisih antarkonfigurasi memakai bootstrap 5.000 kali dengan blok seed, sign test, dan koreksi Holm. Prediksi Gemini untuk notebook 06 dibuat dengan `experiments/gemini_zero_shot.py`.

4. **Chatbot.** Salin `chatbot/.env.example` menjadi `chatbot/.env`, isi kuncinya, lalu:

```
cd chatbot
python coba_chatbot.py        # di terminal
python server_telegram.py     # bot Telegram
python uji_fungsional.py      # 30 pesan uji
python uji_krisis.py          # 50 pesan uji krisis
python uji_privasi.py         # memeriksa isi permintaan ke Gemini
```

Model emosi dibaca dari `models/emosi` dan model krisis dari `models/krisis` (dibuat oleh notebook 05 dan 08). Tanpa `GEMINI_API_KEY`, chatbot memakai respons cadangan berbasis templat.

## Data

Ringkasan sumber, lisensi, dan berkas ada di [`data/README.md`](data/README.md). Pedoman pelabelan ulang ada di `data/pedoman/`.

## Lisensi

Kode berlisensi MIT. `src/colloquial-indonesian-lexicon.csv` berasal dari kamus kata tidak baku Salsabila dkk. (2018). Data di `data/konseling/` adalah terjemahan EmpatheticDialogues (CC BY-NC 4.0) dan DailyDialog (CC BY-NC-SA 4.0), sehingga hanya untuk keperluan nonkomersial dan mengikuti lisensi CC BY-NC-SA 4.0.

## Penulis

Naufal Arrafi Revanza, S1 Informatika, Telkom University.
