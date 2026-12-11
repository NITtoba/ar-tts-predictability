"""Small next-token GRU probe for Kanade's five-axis, 12,800-ID codebook."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from token_transforms.core import BASIS, CODEBOOK_SIZE, LEVELS

TOKEN_RATE = 25.0


class KanadeGRU(nn.Module):
    def __init__(self, mode: str, width: int = 128):
        super().__init__()
        if mode not in ('flat', 'fact'):
            raise ValueError(f'unknown GRU mode: {mode}')
        self.mode = mode
        self.register_buffer('basis', torch.as_tensor(BASIS, dtype=torch.long))
        self.register_buffer('levels', torch.as_tensor(LEVELS, dtype=torch.long))
        if mode == 'flat':
            self.embedding = nn.Embedding(CODEBOOK_SIZE, width)
            self.head = nn.Linear(width, CODEBOOK_SIZE)
        else:
            self.axis_embeddings = nn.ModuleList(nn.Embedding(int(level), width) for level in LEVELS)
            self.axis_heads = nn.ModuleList(nn.Linear(width, int(level)) for level in LEVELS)
        self.gru = nn.GRU(width, width, num_layers=2, batch_first=True)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == 'flat':
            inputs = self.embedding(ids[:, :-1])
        else:
            codes = (ids.unsqueeze(-1) // self.basis) % self.levels
            inputs = sum(emb(codes[:, :-1, axis])
                         for axis, emb in enumerate(self.axis_embeddings))
        hidden, _ = self.gru(inputs)
        target_mask = mask[:, 1:]
        if self.mode == 'flat':
            logits = self.head(hidden)
            losses = F.cross_entropy(
                logits.reshape(-1, CODEBOOK_SIZE), ids[:, 1:].reshape(-1),
                reduction='none').reshape_as(target_mask)
        else:
            losses = torch.zeros_like(target_mask)
            for axis, head in enumerate(self.axis_heads):
                logits = head(hidden)
                losses = losses + F.cross_entropy(
                    logits.reshape(-1, int(LEVELS[axis])),
                    codes[:, 1:, axis].reshape(-1),
                    reduction='none').reshape_as(target_mask)
        return (losses * target_mask).sum(), target_mask.sum()


def batches(sequences: list[np.ndarray], batch_size: int, device: str,
            shuffle_rng: np.random.Generator | None = None):
    order = np.argsort([len(seq) for seq in sequences])
    starts = list(range(0, len(order), batch_size))
    if shuffle_rng is not None:
        shuffle_rng.shuffle(starts)
    for start in starts:
        chunk = [sequences[index] for index in order[start:start + batch_size]]
        ids = torch.zeros((len(chunk), max(map(len, chunk))), dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.float32)
        for row, sequence in enumerate(chunk):
            ids[row, :len(sequence)] = torch.from_numpy(sequence)
            mask[row, :len(sequence)] = 1.0
        yield ids.to(device), mask.to(device)


def evaluate(model: KanadeGRU, sequences: list[np.ndarray], device: str) -> float:
    model.eval()
    total_nll = 0.0
    total_tokens = 0.0
    with torch.no_grad():
        for ids, mask in batches(sequences, 128, device):
            nll, count = model(ids, mask)
            total_nll += nll.item()
            total_tokens += count.item()
    return total_nll / total_tokens


def train_one(mode: str, train_sequences: list[np.ndarray], dev_sequences: list[np.ndarray],
              heldout_sequences: list[np.ndarray], epochs: int, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    model = KanadeGRU(mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    best_dev = math.inf
    best_state = None
    stale_epochs = 0
    start = time.monotonic()

    for epoch in range(epochs):
        model.train()
        for ids, mask in batches(train_sequences, 64, device, shuffle_rng=rng):
            optimizer.zero_grad()
            nll, count = model(ids, mask)
            (nll / count).backward()
            optimizer.step()
        dev_nll = evaluate(model, dev_sequences, device)
        print(f'    ep{epoch}: dev NLL {dev_nll:.4f} ({time.monotonic() - start:.0f}s)', flush=True)
        if dev_nll < best_dev - 1e-4:
            best_dev = dev_nll
            stale_epochs = 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= 3:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    heldout_nll = evaluate(model, heldout_sequences, device)
    return {
        'mode': mode,
        'held_nll': heldout_nll,
        'held_ppl': math.exp(heldout_nll),
        'bps_learn': TOKEN_RATE * heldout_nll / math.log(2),
        'dev_nll': best_dev,
        'epochs_run': epoch + 1,
        'seconds': round(time.monotonic() - start, 1),
    }
