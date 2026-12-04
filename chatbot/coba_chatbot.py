"""Mencoba chatbot di terminal tanpa Telegram."""
import krisis
from emosi import petakan_emosi
from konfigurasi import GEMINI_API_KEY
from pipeline import proses_pesan, tambah_riwayat

krisis.periksa('halo')
petakan_emosi('halo')
print('Modul respons:', 'Gemini' if GEMINI_API_KEY else 'respons cadangan')
print("Ketik 'keluar' untuk berhenti.\n")
riwayat = []
while True:
    try:
        t = input('Kamu   : ').strip()
    except (EOFError, KeyboardInterrupt):
        break
    if t.lower() in ('keluar', 'exit', 'q'):
        break
    h = proses_pesan(t, riwayat=riwayat)
    tambah_riwayat(riwayat, h)
    if h['jalur'] == 'krisis':
        print(f"[krisis | p {h['p_krisis']:.2f}]")
    elif h['label']:
        print(f"[{h['label']} {h['probs'][h['label']]:.0%} | p krisis {h['p_krisis']:.2f}"
              f"{' hati-hati' if h['status_krisis'] == 'hati_hati' else ''} | {h['sumber_respons']} | {h['waktu_detik']} dtk]")
    print('Chatbot:', h['respons'], '\n')
