import os
import sys

from konfigurasi import MODEL_EMOSI, SRC

_petakan = None


def petakan_emosi(teks):
    """Mengembalikan (label, probs) dengan probabilitas terkalibrasi untuk lima emosi."""
    global _petakan
    if _petakan is None:
        os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
        os.environ['MODEL_EMOSI'] = MODEL_EMOSI
        if SRC not in sys.path:
            sys.path.insert(0, SRC)
        from prediksi import petakan_emosi as f
        _petakan = f
    return _petakan(teks)
