#!/usr/bin/env python3
"""自動判定の分類規則（taxonomy v2）。

1. 3文字以上の一致区間のうち最後の区間を境に、対応区間と末尾を分ける。
   入力文の未対応末尾が5文字以上で、一致区間の末尾までが入力文の90%未満なら早期終了とする。
   認識系列の未対応末尾が10文字以上なら崩壊とする。
2. 対応区間の末尾を除く4文字以上の削除を欠落とする。
   4文字以上の挿入について、先頭最大10文字が認識系列の前後40文字以内に
   現れる場合は反復候補とし、その累積文字数が5以上なら反復とする。
   それ以外の挿入の累積文字数が4以上なら挿入とする。
3. 入力文に3回以上現れる2～8文字の反復単位を、重複を許して数える。
   出現回数が最大の単位を選び、同数なら最長の単位を選ぶ。
   対応区間で出現回数に過不足があり、文字数の差が単位長-1以上なら反復または欠落とする。
4. 対応区間の認識系列に同じ6文字の部分列が3回以上現れ、入力文の
   どの6文字の部分列ともハミング距離が2以上なら反復とする。

認識系列が空の場合は早期終了とする。
"""
from __future__ import annotations

from collections import Counter

import jiwer

ANCHOR_MIN_EQUAL = 3
COLLAPSE_MIN_GARBAGE = 10
INSERTION_FLAG_V2 = 4
OMISSION_MIN_RUN = 4
PT_MIN_TAIL = 5
PT_MAX_COVERAGE = 0.9
REP_MIN_INSERT = 4
REP_FLAG_CHARS = 5
REP_WINDOW = 40
NGRAM_N = 6


def _count_clean_errors(ref: str, hyp: str) -> dict:
    """Count interior deletions and repeated/other insertions in the clean zone."""
    counts = dict(omission_chars=0, repetition_chars=0, insertion_other_chars=0)
    for chunk in jiwer.process_characters(ref, hyp).alignments[0]:
        if chunk.type == "delete":
            length = chunk.ref_end_idx - chunk.ref_start_idx
            if chunk.ref_end_idx < len(ref) and length >= OMISSION_MIN_RUN:
                counts["omission_chars"] += length
        elif chunk.type == "insert":
            length = chunk.hyp_end_idx - chunk.hyp_start_idx
            if length < REP_MIN_INSERT:
                continue
            segment = hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]
            probe = segment[:min(len(segment), 10)]
            before = hyp[max(0, chunk.hyp_start_idx - REP_WINDOW):chunk.hyp_start_idx]
            after = hyp[chunk.hyp_end_idx:chunk.hyp_end_idx + REP_WINDOW]
            key = "repetition_chars" if probe and (probe in before or probe in after) else "insertion_other_chars"
            counts[key] += length
    return counts


def count_overlap(text: str, unit: str) -> int:
    n = i = 0
    while True:
        i = text.find(unit, i)
        if i < 0:
            return n
        n += 1
        i += 1


def repeated_unit(ref: str) -> tuple[str, int] | None:
    best: tuple[str, int] | None = None
    for length in range(2, 9):
        seen = set()
        for i in range(len(ref) - length + 1):
            u = ref[i:i + length]
            if u in seen:
                continue
            seen.add(u)
            n = count_overlap(ref, u)
            if n >= 3 and (best is None or n > best[1]
                           or (n == best[1] and length > len(best[0]))):
                best = (u, n)
    return best


def min_hamming_to_ref_grams(gram: str, ref: str) -> int:
    n = len(gram)
    best = n
    for i in range(max(0, len(ref) - n + 1)):
        d = sum(a != b for a, b in zip(gram, ref[i:i + n]))
        if d < best:
            best = d
            if best == 0:
                break
    return best


def decompose_v2(ref: str, hyp: str) -> dict:
    """正規化済み (ref, hyp) から v2 の failure フラグを返す。"""
    if not hyp:
        return dict(omission=False, repetition=False, premature=True,
                    insertion=False, collapse=False)

    chunks = jiwer.process_characters(ref, hyp).alignments[0]
    last_eq_ref = last_eq_hyp = 0
    for ch in chunks:
        if ch.type == "equal" and (ch.ref_end_idx - ch.ref_start_idx) >= ANCHOR_MIN_EQUAL:
            last_eq_ref = ch.ref_end_idx
            last_eq_hyp = ch.hyp_end_idx
    clean_ref, tail_ref = ref[:last_eq_ref], ref[last_eq_ref:]
    clean_hyp, garbage = hyp[:last_eq_hyp], hyp[last_eq_hyp:]

    coverage2 = last_eq_ref / len(ref) if ref else 1.0
    premature = (len(tail_ref) >= PT_MIN_TAIL
                 and coverage2 < PT_MAX_COVERAGE)
    collapse = len(garbage) >= COLLAPSE_MIN_GARBAGE

    base = _count_clean_errors(clean_ref, clean_hyp) if clean_ref and clean_hyp \
        else dict(omission_chars=0, repetition_chars=0, insertion_other_chars=0)

    omission = base["omission_chars"] >= OMISSION_MIN_RUN

    unit = repeated_unit(ref)
    unit_excess = unit_deficit = 0
    len_diff = len(clean_hyp) - len(clean_ref)
    if unit is not None:
        u, _ = unit
        cr = count_overlap(clean_ref, u)
        chy = count_overlap(clean_hyp, u)
        if chy > cr and len_diff >= len(u) - 1:
            unit_excess = chy - cr
        elif cr > chy and -len_diff >= len(u) - 1:
            unit_deficit = cr - chy
    if unit_deficit >= 1:
        omission = True

    probe_rep = base["repetition_chars"] >= REP_FLAG_CHARS
    novel_selfrep = 0
    if len(clean_hyp) >= NGRAM_N:
        hyp_counts = Counter(clean_hyp[i:i + NGRAM_N]
                             for i in range(len(clean_hyp) - NGRAM_N + 1))
        for g, c in hyp_counts.items():
            if c >= 3 and g not in ref and min_hamming_to_ref_grams(g, ref) >= 2:
                novel_selfrep = max(novel_selfrep, c)
    repetition = unit_excess >= 1 or probe_rep or novel_selfrep >= 3

    insertion = base["insertion_other_chars"] >= INSERTION_FLAG_V2

    return dict(omission=omission, repetition=repetition, premature=premature,
                insertion=insertion, collapse=collapse)
