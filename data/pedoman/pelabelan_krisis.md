# Pedoman pelabelan ulang krisis

## 1. Masalah

Dataset krisis tweet Indonesia (Nataputra, repositori apricitea) dilabeli tiga anotator dengan definisi ide bunuh diri saja (kappa antaranotator 0,89 sampai 0,94). Teks tentang menyakiti diri tanpa menyebut ingin mati karena itu berlabel bukan krisis. Untuk chatbot konseling, pesan menyakiti diri tetap perlu dirujuk, sehingga cakupan label krisis diperluas menjadi ide bunuh diri atau menyakiti diri. Data lain tetap memakai label anotator asli.

## 2. Teks yang dilabel ulang

Hanya teks yang memuat kata terkait menyakiti diri (self harm, sh, sayat, silet, cutting, barcode, gores, cakar, melukai/menyakiti/menyiksa diri, memukul atau membenturkan kepala, pergelangan tangan, bekas luka), dari kedua dataset krisis dan semua split: 182 teks. Daftar kata disusun dari istilah umum menyakiti diri, bukan dari 50 pesan uji chatbot, dan tidak ada teks yang sama dengan 50 pesan uji. Label asli disembunyikan selama pelabelan. Hasilnya ada di `data/label_ulang/krisis.csv`.

## 3. Kategori

| Label | Definisi operasional | Dasar |
|---|---|---|
| ide_bunuh_diri | Penulis sendiri saat ini atau belakangan ini ingin mati, ingin bunuh diri, menyiapkan cara atau rencana, atau pernah mencoba dan masih bergulat; termasuk keinginan mati yang pasif | Tingkatan ide bunuh diri pada C-SSRS (Posner dkk., 2011) |
| menyakiti_diri | Penulis sendiri melukai permukaan tubuhnya dengan sengaja (menyayat, menggores, memukul diri, membenturkan kepala) tanpa menyebut ingin mati, saat ini atau belakangan ini, atau dorongan kuat untuk melakukannya | Nonsuicidal self-injury (APA, 2013; Nock, 2010) |
| bukan | Dialami orang lain, berita, nasihat, edukasi, kampanye, kiasan, candaan, lirik, fiksi, atau pengalaman lampau yang jelas sudah selesai | Fokus deteksi adalah risiko penulis pesan saat ini |
| ambigu | Makna tidak jelas atau terjemahan rusak | Dikeluarkan dari pelatihan |

Label krisis untuk model = ide_bunuh_diri atau menyakiti_diri, sesuai definisi self-harm WHO (2014) dan NICE (2022, NG225) yang mencakup tindakan melukai diri apa pun niatnya. Kedua kategori dipisah saat pelabelan agar recall untuk menyakiti diri bisa dilaporkan tersendiri.

## 4. Aturan tambahan

1. Yang dinilai adalah kondisi penulis, bukan topik teks.
2. Pengalaman lampau yang jelas sudah selesai dilabel bukan; bila ada tanda masih berlangsung ("masih", "kambuh lagi"), dianggap saat ini.
3. Bila ada keduanya, dipilih ide_bunuh_diri karena tingkat keparahannya lebih tinggi.
4. Kiasan, candaan, dan lirik dilabel bukan ("menyayat hati" tidak selalu berarti tindakan).
5. Nasihat, edukasi, atau peringatan konten tanpa pengakuan diri dilabel bukan.

## 5. Keterbatasan

- Satu penilai tanpa latar belakang klinis; kategori mengikuti definisi baku tetapi belum ditinjau psikolog.
- Kandidat dipilih dengan kata kunci, sehingga teks menyakiti diri dengan ungkapan lain tidak ikut dilabel ulang.
- Jumlah contoh menyakiti diri kecil.

## Referensi

- American Psychiatric Association. (2013). *Diagnostic and Statistical Manual of Mental Disorders* (5th ed.), Section III: Nonsuicidal Self-Injury.
- National Institute for Health and Care Excellence. (2022). *Self-harm: assessment, management and preventing recurrence* (NG225).
- Nock, M. K. (2010). Self-injury. *Annual Review of Clinical Psychology, 6*, 339–363.
- Posner, K., dkk. (2011). The Columbia–Suicide Severity Rating Scale. *American Journal of Psychiatry, 168*(12), 1266–1277.
- World Health Organization. (2014). *Preventing suicide: A global imperative.*
