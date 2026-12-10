# Prediksi dan kalibrasi per run

Folder ini berisi keluaran setiap run tanpa teks. Teks dapat dicocokkan lewat kolom `id` dengan berkas di `data/` (data konseling) atau dengan dataset aslinya (tweet Riccosan, tweet Nataputra, Kaggle), yang tidak didistribusikan ulang.

| Isi | Keterangan |
|---|---|
| `e1/`, `e2/`, `e3/`, `e4/` | satu subfolder per run (nama run berakhiran seed `s42`, `s43`, `s44`) |
| `e5/` | 396 run kurva pembelajaran (akhiran `_f10`, `_f25`, `_f50` menunjukkan ukuran data latih konseling, lalu seed) |
| `e2_dibatalkan/` | dua run percobaan awal model dasar dengan konfigurasi bersama, dihentikan dan digantikan E3 sebelum hasilnya dipakai |
| `model_final/run_final_s44/` | model final hasil pelatihan ulang |
| `krisis/` | 18 run model krisis (6 varian data × 3 seed) |
| `kalibrasi_emosi_per_run.csv` | temperatur, epoch terbaik, macro F1, NLL, dan ECE sebelum dan sesudah kalibrasi (`_T`) untuk validasi dan setiap data uji |
| `kalibrasi_krisis_per_run.csv` | temperatur, ambang krisis, ambang hati-hati, dan epoch terbaik model krisis |
| `riwayat_epoch_per_run.csv` | loss latih, loss validasi, dan F1 validasi setiap epoch |

Berkas prediksi model emosi:

- `tahap2_test.csv`: 400 kalimat uji domain konseling dengan label asli. Label bersih ada di `data/konseling/uji_label_bersih.csv` (cocokkan lewat `id`).
- `tahap2_val_v2.csv`: data validasi hasil pelabelan ulang.
- `tahap1_test.csv`: data uji tweet Riccosan.

Kolom: `label` (label pada berkas tersebut), `pred`, dan peluang kelima kelas setelah kalibrasi.

Berkas prediksi model krisis: `pred_val_gabungan.csv`, `pred_val_id.csv`, `pred_val_kaggle.csv`, `pred_test_id.csv`, `pred_test_kaggle.csv`, dan `pred_uji50.csv`, dengan kolom `p_krisis` (peluang krisis setelah kalibrasi).

Prediksi run Fase 1 sampai 4 (data tweet, satu seed) tidak disertakan; ringkasannya ada di `results/fase1_4/`.
