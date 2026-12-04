"""Normalisasi teks informal dengan Colloquial Indonesian Lexicon (Salsabila dkk., 2018)."""
import csv
import re


class Normalizer:
    def __init__(self, path):
        self.map = {}
        with open(path, encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                s, f = r['slang'].strip().lower(), r['formal'].strip().lower()
                if s and f and s != f and s not in self.map:
                    self.map[s] = f

    def __call__(self, text):
        t = re.sub(r'(.)\1{2,}', r'\1\1', str(text).lower())
        return ' '.join(self.map.get(w, w) for w in t.split())
