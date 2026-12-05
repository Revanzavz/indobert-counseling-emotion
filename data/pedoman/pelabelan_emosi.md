# Pedoman pelabelan ulang emosi

Berlaku untuk data konseling (kalimat EmpatheticDialogues dan DailyDialog terjemahan): seluruh 400 kalimat uji, 1.569 kalimat latih, 188 kalimat validasi, dan pemeriksaan ulang 120 kalimat neutral.

## 1. Masalah

Label EmpatheticDialogues adalah emosi situasi yang dipilih penulis sebelum menulis percakapan (Rashkin dkk., 2019), lalu dipasang ke setiap kalimat dari percakapan itu. Akibatnya banyak kalimat yang isinya hanya fakta, rencana, atau pertanyaan tetap berlabel emosi. Penelitian ini mengenali emosi dari teks pesan saja, karena chatbot hanya menerima teks. Label yang tidak didukung teksnya membuat model belajar isyarat lain, misalnya sumber data (kelas neutral hanya dari DailyDialog).

Pada data uji, untuk kalimat EmpatheticDialogues berlabel emosi, label asli sesuai dengan label baru pada 92,8% kalimat yang emosinya tersurat, 68,9% kalimat yang emosinya tersirat, dan 0% kalimat tanpa isyarat emosi (47 kalimat, semuanya neutral).

## 2. Teks yang dilabel ulang

- Data uji: seluruh 400 kalimat.
- Data latih dan validasi: hanya kalimat EmpatheticDialogues yang tidak memuat kata emosi (1.569 latih, 188 validasi). Kalimat yang memuat kata emosi tetap memakai label asli.
- Label asli dan prediksi model tidak ditampilkan selama pelabelan.

## 3. Aturan dua lapis

Setiap kalimat mendapat dua label: kelas emosi (anger, fear, happy, sadness, neutral, atau ambigu) dan isyarat (tersurat, tersirat, tidak ada). Langkah dijalankan berurutan dan berhenti di langkah pertama yang cocok.

| Langkah | Kondisi | Label / isyarat |
|---|---|---|
| 1 | Makna tidak bisa dipahami (terjemahan rusak, potongan kalimat) | ambigu / tidak ada |
| 2 | Ada kata atau nada emosi dari penulis (kata emosi, seruan seperti "Woohoo!" atau "Ugh.", penilaian keras) | kelas itu / tersurat; dua emosi sama kuat: ambigu / tersurat |
| 3 | Kejadian yang diceritakan membuat hampir semua orang (4 dari 5) merasakan satu emosi yang sama: kematian = sadness; dicuri atau diperlakukan tidak adil = anger; terancam bahaya = fear; diterima atau berhasil = happy | kelas itu / tersirat; bisa ke dua emosi: ambigu / tersirat |
| 4 | Selain itu (fakta, rencana, pertanyaan, kejadian sehari-hari tanpa emosi yang jelas) | neutral / tidak ada |

Kalimat ambigu dikeluarkan dari data latih, validasi, dan uji bersih.

## 4. Aturan tambahan

1. "Lelah" karena fisik = neutral; "lelah dengan sesuatu" = anger / tersurat.
2. "Suka" sebagai preferensi = neutral; antusias = happy / tersurat; "tidak suka" yang berarti kesal atau iri = anger.
3. Tanda seru pada salam tidak dihitung; pada kabar pribadi dihitung sebagai nada.
4. Kecewa ringan = sadness / tersirat.
5. Kejadian yang dialami orang lain hanya dihitung bila penulis jelas ikut merasakan.
6. Keyakinan diri atau optimisme tanpa kata emosi ("aku tahu aku akan lulus") = neutral.
7. Emosi di luar lima kelas yang tidak bisa dipetakan (malu, rasa bersalah) = ambigu.

## 5. Dasar keputusan

| Keputusan | Dasar |
|---|---|
| Label berdasarkan teks, bukan situasi | Chatbot hanya melihat pesan. Label situasi EmpatheticDialogues dibuat untuk tugas respons empatik (Rashkin dkk., 2019). |
| Lima kelas | Mengikuti kelas data tweet Riccosan, subset emosi dasar (Ekman, 1992). |
| Tersurat dan tersirat dibedakan | Emosi yang diungkapkan langsung berbeda dengan emosi yang harus disimpulkan dari situasi (Balahur dkk., 2012; Klinger dkk., 2018). |
| Emosi tersirat dari kejadian | Teori penilaian (appraisal): emosi muncul dari cara orang menilai kejadian, misalnya kehilangan = sedih, ancaman = takut, diperlakukan tidak adil = marah, berhasil = senang (Ortony dkk., 1988). |
| Sudut pandang pembaca | Model hanya melihat teks, dan anotasi dari sudut pandang pembaca menghasilkan kesepakatan antaranotator yang lebih tinggi daripada sudut pandang penulis (Buechel dan Hahn, 2017). |
| Ukuran "4 dari 5 orang" | Pilihan peneliti agar aturan konsisten: label tersirat hanya untuk kejadian yang penafsirannya hampir pasti sama di antara pembaca. Angka ini bukan dari pustaka. |
| Kelas ambigu dikeluarkan | Teks tanpa emosi yang jelas atau dengan emosi campuran tidak punya satu jawaban benar (Aman dan Szpakowicz, 2007). |
| Penilaian buta | Mencegah penilaian terbawa label asli atau prediksi model. |

## 6. Reliabilitas dan keterbatasan

- Satu penilai. Konsistensi diukur dengan pelabelan ulang 80 kalimat (40 uji, 40 latih) tanpa melihat label pertama: kappa 0,782 untuk label (selang 0,67 sampai 0,88) dan 0,794 untuk isyarat; tanpa kalimat ambigu 95% sama. Data ada di `data/label_ulang/reliabilitas_intra_rater.csv`.
- Jeda pelabelan ulang 7 sampai 10 hari, sehingga kappa ini batas atas konsistensi.
- Aturan disusun saat melabel data uji, dan data uji dipakai untuk diagnosis selama penelitian.

## Referensi

- Aman, S., & Szpakowicz, S. (2007). Identifying expressions of emotion in text. *Text, Speech and Dialogue (TSD 2007)*, LNCS 4629, 196–205.
- Balahur, A., Hermida, J. M., & Montoyo, A. (2012). Detecting implicit expressions of emotion in text: A comparative analysis. *Decision Support Systems, 53*(4), 742–753.
- Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of EACL 2017, Volume 2: Short Papers*, 578–585.
- Ekman, P. (1992). An argument for basic emotions. *Cognition and Emotion, 6*(3–4), 169–200.
- Klinger, R., De Clercq, O., Mohammad, S. M., & Balahur, A. (2018). IEST: WASSA-2018 Implicit Emotions Shared Task. *Proceedings of WASSA 2018*, 31–42.
- Ortony, A., Clore, G. L., & Collins, A. (1988). *The cognitive structure of emotions*. Cambridge University Press.
- Rashkin, H., Smith, E. M., Li, M., & Boureau, Y.-L. (2019). Towards empathetic open-domain conversation models: A new benchmark and dataset. *Proceedings of ACL 2019*, 5370–5381.
