# Uji privasi lanjutan: identitas pendek, variasi tulisan, dan jalur gagal

Hasil: **LULUS**.

- Pesan uji: 30 (nama dan tempat pendek, nomor, surel, nama akun, variasi titik, spasi, huruf besar-kecil, huruf lebar penuh, aksen, huruf Kiril, karakter lebar nol, emoji, dan bahasa Inggris).
- Keadaan keluaran model yang dilalui: 15 kombinasi label dan keyakinan, dengan penanda hati-hati tunggal dan berulang.
- Permintaan ke Gemini yang disadap: 30.
- Uji identitas: 30 dari 30 permintaan sama persis dengan permintaan untuk pesan pengganti; berbeda: 0.
- Uji kata (semua panjang, setelah normalisasi NFKC dan penghapusan pemisah): 0 kata pengguna ditemukan di luar kosakata templat.
- Riwayat menyimpan teks pengguna: tidak.

## Jalur gagal dan kontrol

- pemeriksa menolak permintaan yang sengaja diberi teks pengguna: ya
- Gemini gagal: balasan dari templat cadangan: ya
- permintaan yang sempat disusun tidak memuat teks pengguna: ya
- rujukan krisis tidak memanggil Gemini: ya
- kontrol negatif: kebocoran sisipan terdeteksi pada 28 dari 28 permintaan: ya

Catatan: keluaran model diganti tiruan karena hanya label dan peluangnya yang masuk ke permintaan; semua kombinasi keadaan dilalui. Uji dengan model asli ada di `uji_privasi.md`.
