# Hasil

| Folder | Sumber | Isi |
|---|---|---|
| `fase1_4/` | `experiments/fase1_4.py --rekap` | model dasar, lapisan dan strategi, loss, hyperparameter pada data tweet |
| `e1/` | notebook 01 | pelabelan ulang |
| `e2/` | notebook 02 | skenario pelatihan dengan IndoBERTweet |
| `e3/` | notebook 03 | model dasar lain |
| `e4/` | notebook 04 | satu tahap dengan cross-entropy |
| `model_final/` | notebook 05 | evaluasi model final, prediksi data uji, kecepatan CPU |
| `gemini/` | `gemini_zero_shot.py`, notebook 06 | prediksi Gemini dan uji selisih |
| `emot/` | notebook 07 | prediksi dan metrik pada tweet EmoT (tanpa teks) |
| `krisis/` | notebook 08 | validasi dan uji model krisis |
| `chatbot/` | `chatbot/uji_*.py`, `contoh_percakapan.py` | uji fungsional, uji krisis, uji privasi, contoh percakapan |

Semua `uji_selisih.csv` berisi selisih macro F1, selang kepercayaan 95% bootstrap, nilai p bootstrap, nilai p Holm, dan sign test.
