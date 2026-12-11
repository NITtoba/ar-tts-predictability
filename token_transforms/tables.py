"""Load generated Kanade tables and verify their bundle checksums."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .core import CONDITIONS, FORMAT, LEVELS, TokenTransform, token_ids

TABLES = (*CONDITIONS, 'static')
DEFAULT_TABLE_ROOT = Path(__file__).resolve().parent / 'frozen_tables'


class DoseTransform:
    def __init__(self, condition: str, table_root: Path = DEFAULT_TABLE_ROOT):
        if condition not in TABLES:
            raise ValueError(f'unknown condition: {condition}')
        self.condition = condition
        self.table_root = Path(table_root)
        manifest = json.loads((self.table_root / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('format') != FORMAT or manifest.get('levels') != LEVELS.tolist():
            raise ValueError('expected a generated Kanade table manifest')
        entry = manifest['tables'][condition]
        self.table_file = self.table_root / f'{condition}.json'
        if entry['file'] != self.table_file.name:
            raise ValueError(f'{condition}: unexpected table filename')
        if hashlib.sha256(self.table_file.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'{self.table_file}: SHA256 mismatch')
        self.transform = TokenTransform.load(self.table_file)
        if self.transform.condition != condition:
            raise ValueError(f'{self.table_file}: condition mismatch')

    def forward_tokens(self, tokens):
        return self.transform.forward(tokens).tolist()

    def inverse_tokens(self, tokens):
        return self.transform.inverse(tokens).tolist()

    def check_roundtrip(self, tokens):
        ids = token_ids(tokens)
        if not np.array_equal(ids, self.transform.inverse(self.transform.forward(ids))):
            raise AssertionError('roundtrip failed')
        return True
