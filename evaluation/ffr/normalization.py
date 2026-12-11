"""Official Kanade evaluation text normalization, fixed to pykakasi."""
from __future__ import annotations

import re
import unicodedata

import pykakasi

_DIGIT_MAP = {
    "1": "イチ", "2": "ニ", "3": "サン", "4": "ヨン", "5": "ゴ",
    "6": "ロク", "7": "ナナ", "8": "ハチ", "9": "キュウ",
}
_ROMAJI_MAP = {
    "a": "エー", "b": "ビー", "c": "シー", "d": "ディー", "e": "イー",
    "f": "エフ", "g": "ジー", "h": "エイチ", "i": "アイ", "j": "ジェー",
    "k": "ケー", "l": "エル", "m": "エム", "n": "エヌ", "o": "オー",
    "p": "ピー", "q": "キュー", "r": "アール", "s": "エス", "t": "ティー",
    "u": "ユー", "v": "ブイ", "w": "ダブリュー", "x": "エックス",
    "y": "ワイ", "z": "ゼット",
}
_PUNCT_RE = re.compile(
    "[!\"#$%&'\\\\()*+,-./:;<=>?@[\\]^_`{|}~「」〔〕“”〈〉『』【】＆＊・（）＄＃＠。、？！｀＋￥％]"
)


KANA_BACKEND_NAME = "pykakasi"
_kks = pykakasi.kakasi()
_norm_cache: dict[str, str] = {}


def normalize_text(text: str) -> str:
    cached = _norm_cache.get(text)
    if cached is not None:
        return cached
    original = text
    out = unicodedata.normalize("NFKC", text).lower()
    for k, v in _DIGIT_MAP.items():
        out = out.replace(k, v)
    for k, v in _ROMAJI_MAP.items():
        out = out.replace(k, v)
    if len(out) >= 200:  # cer.py truncates over-long failed syntheses
        out = out[:200]
    out = "".join(item["kana"] for item in _kks.convert(out))
    out = _PUNCT_RE.sub("", out)
    out = out.replace("\u3000", "").replace(" ", "")
    _norm_cache[original] = out
    return out
