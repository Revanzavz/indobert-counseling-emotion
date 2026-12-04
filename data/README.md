# Data

## Sumber

| Dataset | Dipakai untuk | Lisensi | Disertakan |
|---|---|---|---|
| Emotion Dataset from Indonesian Public Opinion (Riccosan dkk., 2022), tweet enam emosi | tahap 1 (data tweet) | lihat sumber | tidak |
| EmpatheticDialogues (Rashkin dkk., 2019) | empat kelas emosi data konseling | CC BY-NC 4.0 | terjemahan |
| DailyDialog (Li dkk., 2017), salinan `ConvLab/dailydialog` | kelas neutral data konseling | CC BY-NC-SA 4.0 | terjemahan |
| EmoT (Saputri dkk., 2018) | uji tambahan tweet Indonesia asli | lihat sumber | tidak |
| Tweet ide bunuh diri berbahasa Indonesia (Nataputra, repositori apricitea) | model krisis | lihat sumber | tidak |
| Sentiment Analysis for Mental Health (Kaggle, suchintikasarkar) | model krisis (terjemahan) | lihat sumber | tidak |

Teks dari dataset yang tidak disertakan dibangun ulang dengan skrip di `data_prep/` setelah dataset aslinya diunduh ke `data/raw/`.

## Berkas

```
konseling/
  latih_label_asli.csv     3.200 kalimat latih, label asli
  validasi_label_asli.csv  400 kalimat validasi, label asli
  uji.csv                  400 kalimat uji, label asli
  uji_label_bersih.csv     400 kalimat uji dengan label_bersih (termasuk ambigu) dan isyarat
  latih_v1.csv             2.621 kalimat latih setelah pelabelan ulang (kalimat ambigu dibuang)
  validasi_v1.csv          367 kalimat validasi setelah pelabelan ulang
  latih_v2.csv             2.618 kalimat latih setelah pemeriksaan ulang kelas neutral
  validasi_v2.csv          368 kalimat validasi setelah pemeriksaan ulang kelas neutral
  log_perubahan_v2.csv     perubahan dari v1 ke v2
label_ulang/
  krisis.csv               182 teks krisis yang dilabel ulang (id saja, tanpa teks)
  reliabilitas_intra_rater.csv  80 kalimat yang dilabel dua kali
uji_chatbot/
  uji_kasus.csv            30 pesan uji fungsional
  uji_krisis.csv           50 pesan uji krisis (30 krisis, 20 bukan krisis)
pedoman/
  pelabelan_emosi.md
  pelabelan_krisis.md
```

Kolom `label` pada data latih dan validasi adalah label yang dipakai untuk pelatihan, sedangkan `label_asli` adalah label dari dataset sumber. Kolom `source` menunjukkan asal kalimat (`empatheticdialogues` atau `dailydialog`). Pesan di `uji_chatbot/` ditulis sendiri oleh penulis.

## Menyusun ulang

Letakkan dataset mentah di `data/raw/`:

```
raw/riccosan/*.csv                       enam berkas per label
raw/empatheticdialogues/{train,valid,test}.csv
raw/dailydialog/dialogues.json
raw/emot/{train,valid}_preprocess.csv
raw/krisis_apricitea/final_dataset.xlsx
raw/kaggle_mental_health/Combined Data.csv
```

Lalu jalankan dari akar repositori:

```
python data_prep/00_analisis_dataset.py
python data_prep/01_ekstrak_empatheticdialogues.py
python data_prep/02_pilih_neutral_dailydialog.py
python data_prep/03_terjemahkan_nllb.py data/interim/ed_kandidat_en.csv data/interim/ed_kandidat_id.csv
python data_prep/03_terjemahkan_nllb.py data/interim/neutral_kandidat_en.csv data/interim/neutral_id.csv
python data_prep/04_cek_terjemahan_neutral.py
python data_prep/05_bangun_dataset.py
python data_prep/06_krisis_id.py
python data_prep/07_krisis_kaggle_pilih.py
python data_prep/03_terjemahkan_nllb.py data/interim/krisis_kandidat_en.csv data/interim/krisis_kandidat_id.csv
python data_prep/08_krisis_kaggle_susun.py
python data_prep/09_emot.py
```

Keluarannya `data/tweet/`, `data/krisis/{id,kaggle}/`, dan `data/emot/`. Data konseling berlabel asli juga ikut terbentuk di `data/konseling/`; berkas yang disertakan adalah versi yang dipakai di penelitian, termasuk hasil verifikasi manual terjemahan.

## Rujukan

- Li, Y., Su, H., Shen, X., Li, W., Cao, Z., & Niu, S. (2017). DailyDialog: A manually labelled multi-turn dialogue dataset. *IJCNLP 2017*.
- Nataputra, A. C. (2023). *Detecting suicidal ideation of tweets using long short-term memory and FastText word embedding*. Skripsi, IPB University. https://github.com/apricitea/text-suicide-ideation-detection
- Rashkin, H., Smith, E. M., Li, M., & Boureau, Y.-L. (2019). Towards empathetic open-domain conversation models: A new benchmark and dataset. *ACL 2019*.
- Riccosan, Saputra, K. E., Pratama, G. D., & Chowanda, A. (2022). Emotion dataset from Indonesian public opinion. *Data in Brief, 43*, 108465.
- Sarkar, S. (2024). *Sentiment Analysis for Mental Health*. Kaggle. https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health
- Saputri, M. S., Mahendra, R., & Adriani, M. (2018). Emotion classification on Indonesian Twitter dataset. *IALP 2018*.
