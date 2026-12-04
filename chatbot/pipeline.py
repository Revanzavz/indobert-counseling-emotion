"""Alur satu pesan: deteksi krisis, pemetaan emosi, lalu modul respons yang hanya menerima peta emosi."""
import time

import krisis
import respons as modul_respons
from jenis_pesan import golongkan

MAKS_GILIRAN = 20


def proses_pesan(teks, riwayat=None, pemeta=None, generator=None, penilai_krisis=None):
    """pemeta, generator, dan penilai_krisis dapat diganti saat pengujian."""
    t0 = time.time()
    teks = (teks or '').strip()
    hasil = {'pesan': teks, 'jenis_pesan': golongkan(teks), 'jalur': None, 'status_krisis': None, 'p_krisis': None,
             'label': None, 'probs': None, 'respons': None, 'sumber_respons': None}
    if not teks:
        hasil.update(jalur='kosong', respons='Aku belum menerima pesanmu. Ceritakan saja apa yang sedang kamu rasakan.')
        return hasil

    status, p = (penilai_krisis or krisis.periksa)(teks)
    hasil.update(status_krisis=status, p_krisis=round(p, 4))
    if status == 'krisis':
        hasil.update(jalur='krisis', respons=krisis.PESAN_KRISIS, sumber_respons='rujukan')
        hasil['waktu_detik'] = round(time.time() - t0, 3)
        return hasil

    if pemeta is None:
        from emosi import petakan_emosi as pemeta
    label, probs = pemeta(teks)
    hasil.update(label=label, probs=probs)

    gen = generator or modul_respons.buat_respons
    teks_r, sumber = gen(teks, label, probs, hati_hati=(status == 'hati_hati'), riwayat=riwayat)
    hasil.update(jalur='respons', respons=teks_r, sumber_respons=sumber)
    hasil['waktu_detik'] = round(time.time() - t0, 3)
    return hasil


def tambah_riwayat(riwayat, hasil):
    """Riwayat tidak menyimpan teks pengguna, hanya label dan probabilitas emosinya."""
    riwayat.append({'peran': 'pengguna', 'label': hasil.get('label'), 'probs': hasil.get('probs'),
                    'hati_hati': hasil.get('status_krisis') == 'hati_hati'})
    riwayat.append({'peran': 'chatbot', 'teks': hasil.get('respons') if hasil.get('jalur') == 'respons' else ''})
    del riwayat[:-2 * MAKS_GILIRAN]
    return riwayat
