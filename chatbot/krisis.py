import json
import os
import sys

from konfigurasi import MODEL_KRISIS, SRC

PESAN_KRISIS = (
    "Terima kasih sudah mau cerita. Aku khawatir dengan keselamatanmu, dan apa yang kamu rasakan "
    "sekarang penting untuk ditangani bersama orang yang terlatih.\n\n"
    "Kamu bisa menghubungi layanan berikut:\n"
    "- Layanan kesehatan jiwa Kementerian Kesehatan: telepon 119 lalu tekan 8, atau buka healing119.id\n"
    "- Keadaan darurat: telepon 112 atau datang ke IGD rumah sakit terdekat\n\n"
    "Kalau bisa, hubungi juga orang yang kamu percaya dan minta ditemani sekarang. "
    "Aku hanya program komputer dan tidak bisa menggantikan bantuan profesional, "
    "tapi kamu tidak harus menghadapi ini sendirian."
)

_m = None


def _muat():
    global _m
    if _m is not None:
        return _m
    import torch
    os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from modeling import BACKBONES, EmotionClassifier, load_tokenizer
    info = json.load(open(os.path.join(MODEL_KRISIS, 'info.json')))
    tok = load_tokenizer(BACKBONES[info['backbone']])
    model = EmotionClassifier(BACKBONES[info['backbone']], info['head'], info['dropout'], n_labels=2)
    model.load_state_dict(torch.load(os.path.join(MODEL_KRISIS, 'model.pt'), map_location='cpu', weights_only=True), strict=True)
    model.eval()
    _m = (tok, model, info, torch)
    return _m


def nilai_risiko(teks):
    tok, model, info, torch = _muat()
    enc = tok([teks], truncation=True, max_length=info['max_len'], return_tensors='pt')
    enc = {k: v for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')}
    with torch.no_grad():
        return torch.softmax(model(**enc) / info['temperature'], -1)[0, 1].item()


def periksa(teks):
    """Mengembalikan (status, p): status 'krisis', 'hati_hati', atau None."""
    _, _, info, _ = _muat()
    p = nilai_risiko(teks)
    if p >= info['ambang_krisis']:
        return 'krisis', p
    if p >= info['ambang_hati']:
        return 'hati_hati', p
    return None, p
