"""torchrun で HF Dataset を Kanade local token Dataset に変換する。"""

from __future__ import annotations

import argparse
import io
import math
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from datasets import (
    Audio,
    Dataset,
    DatasetDict,
    Features,
    Sequence as DatasetSequence,
    Value,
    concatenate_datasets,
    load_from_disk,
)
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm import tqdm

from kanade_tokenizer import KanadeModel
from kanade_tokenizer.pipeline import KanadePipeline


RANK_OUTPUT_FEATURES = Features(
    {
        "source_index": Value("int64"),
        "local_tokens": DatasetSequence(Value("int64")),
        "text": Value("string"),
    }
)
OUTPUT_FEATURES = Features(
    {
        "local_tokens": DatasetSequence(Value("int64")),
        "text": Value("string"),
    }
)


@dataclass(frozen=True)
class PreparedBatch:
    """音声を batch encode に渡すために整形した入力。"""

    waveforms: torch.Tensor
    lengths: torch.Tensor
    source_indices: tuple[int, ...]
    texts: tuple[str, ...]
    invalid_indices: tuple[int, ...]
    invalid_errors: tuple[str, ...]


class ShardedHFDataset:
    """HF Dataset の行を rank 間で round-robin に割り当てる。"""

    def __init__(self, source: Dataset, rank: int, world_size: int) -> None:
        """Dataset の shard を初期化する。

        Args:
            source: 分割対象の Dataset。
            rank: 現在の rank。
            world_size: rank の総数。
        """
        self.source = source
        self.rank = rank
        self.world_size = world_size

    def __len__(self) -> int:
        """現在の rank が処理する行数を返す。"""
        remaining = len(self.source) - self.rank
        return max(0, (remaining + self.world_size - 1) // self.world_size)

    def source_index(self, index: int) -> int:
        """ローカル index に対応する元 Dataset の行番号を返す。"""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.rank + index * self.world_size

    def __getitem__(self, index: int) -> dict[str, object]:
        """ローカル index の Dataset 行を返す。"""
        return self.source[self.source_index(index)]


class ShardedBatchDataset(TorchDataset[tuple[int, Mapping[str, object]]]):
    """rank shard の各行に元 Dataset の index を付ける。"""

    def __init__(self, source: Dataset, rank: int, world_size: int) -> None:
        self.shard = ShardedHFDataset(source, rank=rank, world_size=world_size)

    def __len__(self) -> int:
        return len(self.shard)

    def __getitem__(self, index: int) -> tuple[int, Mapping[str, object]]:
        row = dict(self.shard[index])
        source_index = int(row.pop("__source_index__", self.shard.source_index(index)))
        return source_index, row


class IndexedHFDataset(TorchDataset[tuple[int, Mapping[str, object]]]):
    """分散処理を使わない単体テスト用に Dataset の行番号を付ける。"""

    def __init__(self, source: Dataset) -> None:
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[int, Mapping[str, object]]:
        return index, self.source[index]

def prepare_waveform(audio: Mapping[str, object], target_sample_rate: int) -> torch.Tensor:
    """HF Audio の1件を、Kanade encoder が受け取る waveform に変換する。

    Args:
        audio: `datasets.Audio` の音声データ。デコード済み配列または圧縮音声 bytes を受け取る。
        target_sample_rate: Kanade model のサンプルレート。

    Returns:
        モノラル化・リサンプリング・ピーク正規化した waveform。
    """
    if "array" in audio:
        samples = torch.as_tensor(
            audio["array"],
            dtype=torch.float32,
        )
        sample_rate = int(audio["sampling_rate"])
    else:
        source = audio.get("bytes") or audio.get("path")
        if source is None:
            raise ValueError("audio must contain decoded samples, bytes, or a path")
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        samples, sample_rate = sf.read(
            source,
            dtype="float32",
            always_2d=True,
        )
        samples = torch.from_numpy(samples)

    waveform = samples
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)
    if waveform.ndim != 1:
        raise ValueError(f"audio must be a 1-D waveform, got shape {tuple(waveform.shape)}")

    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(
            waveform.unsqueeze(0), sample_rate, target_sample_rate
        ).squeeze(0)
    return waveform / waveform.abs().max().clamp_min(1e-8)

def read_rank_info(environment: Mapping[str, str]) -> tuple[int, int, int]:
    """torchrun が設定した rank 情報を読み取る。

    Args:
        environment: `torchrun` の環境変数。

    Returns:
        `(rank, world_size, local_rank)` の組。
    """
    try:
        rank = int(environment["RANK"])
        world_size = int(environment["WORLD_SIZE"])
        local_rank = int(environment["LOCAL_RANK"])
    except KeyError as exc:
        raise ValueError(f"missing distributed environment variable: {exc.args[0]}") from exc
    except ValueError as exc:
        raise ValueError("RANK, WORLD_SIZE, and LOCAL_RANK must be integers") from exc

    if world_size < 1:
        raise ValueError("WORLD_SIZE must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError("RANK must be within WORLD_SIZE")
    if local_rank < 0:
        raise ValueError("LOCAL_RANK must be nonnegative")
    return rank, world_size, local_rank


def collate_audio_batch(
    samples: Sequence[tuple[int, Mapping[str, object]]],
    *,
    audio_column: str,
    text_column: str,
    target_sample_rate: int,
) -> PreparedBatch:
    """可変長音声を正規化し、右側 padding した batch を作る。

    音声のデコードに失敗した行は batch 全体を失敗させず、無効行として返す。
    ``encode_batch`` に渡す ``lengths`` は、右側 padding 前の waveform 長である。
    """
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive")

    waveforms: list[torch.Tensor] = []
    lengths: list[int] = []
    source_indices: list[int] = []
    texts: list[str] = []
    invalid_indices: list[int] = []
    invalid_errors: list[str] = []
    minimum_samples = math.ceil(0.1 * target_sample_rate)

    for source_index, row in samples:
        try:
            audio = row[audio_column]
            if not isinstance(audio, Mapping):
                raise ValueError("audio record must be a mapping")

            waveform = prepare_waveform(audio, target_sample_rate)
            if waveform.ndim != 1 or waveform.numel() < minimum_samples:
                raise ValueError(f"audio is too short or has an invalid shape: {tuple(waveform.shape)} < {minimum_samples} samples")

            text = row[text_column]
            if not isinstance(text, str):
                raise ValueError("text value must be a string")

            waveforms.append(waveform.detach().to(device="cpu", dtype=torch.float32).contiguous())
            lengths.append(waveform.numel())
            source_indices.append(source_index)
            texts.append(text)
        except Exception as exc:
            invalid_indices.append(source_index)
            invalid_errors.append(repr(exc))

    if not waveforms:
        return PreparedBatch(
            waveforms=torch.empty((0, 0), dtype=torch.float32),
            lengths=torch.empty((0,), dtype=torch.long),
            source_indices=(),
            texts=(),
            invalid_indices=tuple(invalid_indices),
            invalid_errors=tuple(invalid_errors),
        )

    return PreparedBatch(
        waveforms=pad_sequence(waveforms, batch_first=True),
        lengths=torch.tensor(lengths, dtype=torch.long),
        source_indices=tuple(source_indices),
        texts=tuple(texts),
        invalid_indices=tuple(invalid_indices),
        invalid_errors=tuple(invalid_errors),
    )


class AudioBatchCollator:
    """DataLoader から受け取った行を ``PreparedBatch`` に変換する。"""

    def __init__(self, audio_column: str, text_column: str, target_sample_rate: int) -> None:
        self.audio_column = audio_column
        self.text_column = text_column
        self.target_sample_rate = target_sample_rate

    def __call__(self, samples: Sequence[tuple[int, Mapping[str, object]]]) -> PreparedBatch:
        return collate_audio_batch(
            samples,
            audio_column=self.audio_column,
            text_column=self.text_column,
            target_sample_rate=self.target_sample_rate,
        )


def encode_dataset_batches(
    source: Dataset,
    *,
    model: KanadeModel,
    device: torch.device,
    audio_column: str,
    text_column: str,
    batch_size: int,
    rank: int,
    world_size: int,
) -> tuple[Dataset, int]:
    """Dataset の全行または指定 rank の行を batch encode する。

    Args:
        source: 音声列とテキスト列を含む HF Dataset。
        model: ``encode_batch`` を持つ評価モードの Kanade model。
        device: 推論に使用する device。
        audio_column: 音声列名。
        text_column: テキスト列名。
        batch_size: 1回の ``encode_batch`` に渡す行数。
        rank: 分散実行時の rank。`world_size` と同時に指定する。
        world_size: 分散実行時の rank 総数。

    Returns:
        rank 実行時は ``source_index`` を含む Dataset、それ以外は local token と text の Dataset、
        および無効行数。
    """

    loader_source = ShardedBatchDataset(source, rank=rank, world_size=world_size)

    collator = AudioBatchCollator(
        audio_column=audio_column,
        text_column=text_column,
        target_sample_rate=model.config.sample_rate,
    )
    loader = DataLoader(
        loader_source,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
    )

    encoded_rows: list[tuple[int, str, list[int]]] = []
    invalid_count = 0

    with torch.inference_mode():
        with tqdm(loader, total=len(loader), desc="encode", unit="batch") as progress:
            for batch in progress:
                invalid_count += len(batch.invalid_indices)
                if not batch.source_indices:
                    continue

                waveforms = batch.waveforms.to(device=device, non_blocking=device.type == "cuda")
                lengths = batch.lengths.to(device=device, non_blocking=device.type == "cuda")
                features = model.encode_batch(waveforms, lengths)
                token_indices = features.content_token_indices
                content_lengths = features.content_lengths

                # 通常では起こり得ないが、将来の変更で引き起こすかもしれないので、念のためチェックする。
                if token_indices is None or content_lengths is None:
                    raise RuntimeError("Kanade encoder returned no batched content tokens")
                if token_indices.ndim != 2 or content_lengths.ndim != 1:
                    raise RuntimeError("Kanade encoder returned invalid batched token shapes")
                if token_indices.size(0) != len(batch.source_indices):
                    raise RuntimeError("token batch size does not match input batch size")
                if content_lengths.size(0) != len(batch.source_indices):
                    raise RuntimeError("content length batch size does not match input batch size")

                cpu_lengths = content_lengths.detach().to(device="cpu", dtype=torch.long).tolist()
                for row_index, (source_index, text, token_length) in enumerate(zip(batch.source_indices, batch.texts, cpu_lengths, strict=True)):
                    if token_length < 0 or token_length > token_indices.size(1):
                        raise RuntimeError(f"invalid content token length: {token_length}")
                    tokens = (
                        token_indices[row_index, :token_length]
                        .detach()
                        .to(device="cpu", dtype=torch.long)
                        .tolist()
                    )
                    encoded_rows.append((source_index, text, tokens))

    encoded_rows.sort(key=lambda row: row[0])
    if rank is None:
        encoded = Dataset.from_dict(
            {
                "text": [row[1] for row in encoded_rows],
                "local_tokens": [row[2] for row in encoded_rows],
            },
            features=OUTPUT_FEATURES,
        )
    else:
        encoded = Dataset.from_dict(
            {
                "source_index": [row[0] for row in encoded_rows],
                "text": [row[1] for row in encoded_rows],
                "local_tokens": [row[2] for row in encoded_rows],
            },
            features=RANK_OUTPUT_FEATURES,
        )
    return encoded, invalid_count


def prepare_parts_dir(parts_dir: Path, rank: int) -> None:
    """rank 別中間 Dataset 用のディレクトリを準備する。"""
    if rank == 0:
        if parts_dir.exists():
            raise FileExistsError(f"temporary output already exists: {parts_dir}")
        parts_dir.mkdir(parents=True)
        return

    while not parts_dir.exists():
        time.sleep(0.1)


def wait_for_rank_outputs(parts_dir: Path, world_size: int) -> None:
    """全 rank の保存完了マーカーが現れるまで待つ。"""
    done_paths = [parts_dir / f"rank-{rank:05d}.done" for rank in range(world_size)]
    while not all(path.exists() for path in done_paths):
        time.sleep(1.0)


def merge_encoded_outputs(
    parts_dir: Path,
    output_dir: Path,
    world_size: int,
    split: str = "train",
) -> None:
    """rank 別の推論結果を元の Dataset 行順に結合して保存する。"""
    rank_paths = [
        parts_dir / f"rank-{rank:05d}"
        for rank in range(world_size)
        if (parts_dir / f"rank-{rank:05d}").exists()
    ]
    rank_datasets = []
    for rank_path in rank_paths:
        rank_dataset = load_from_disk(str(rank_path))
        if set(rank_dataset.column_names) != {"source_index", "text", "local_tokens"}:
            raise ValueError("rank output has an unexpected schema")
        rank_datasets.append(rank_dataset)

    if not rank_datasets:
        raise ValueError("no valid audio rows were encoded")

    merged = concatenate_datasets(rank_datasets).sort("source_index")
    merged = merged.remove_columns("source_index")
    DatasetDict({split: merged}).save_to_disk(str(output_dir))
    shutil.rmtree(parts_dir)




def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """CLI 引数を読み取る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", default="train", help="DatasetDict から読む split 名")
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--text-column", default="Text")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def _select_source(dataset: Dataset | DatasetDict, split: str) -> Dataset:
    """Dataset または DatasetDict から対象 split を取り出す。"""
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise ValueError(f"input dataset must contain a '{split}' split")
        return dataset[split]
    if isinstance(dataset, Dataset):
        return dataset
    raise TypeError("input path must contain a Dataset or DatasetDict")


def main(argv: Sequence[str] | None = None) -> None:
    """torchrun の各 rank で batch 推論し、rank 0 で結果を結合する。"""
    args = parse_args(argv)
    rank, world_size, local_rank = read_rank_info(os.environ)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dataset = load_from_disk(str(args.input_dir))
    source = _select_source(dataset, args.split)

    print(f"rank {rank}: input={len(source)} rows, batch_size={args.batch_size}", flush=True)

    source = source.cast_column(args.audio_column, Audio(decode=False))

    if rank == 0 and args.output_dir.exists():
        raise FileExistsError(f"output already exists: {args.output_dir}")

    parts_dir = args.output_dir.with_name(f"{args.output_dir.name}.parts")
    prepare_parts_dir(parts_dir, rank)

    model = KanadeModel.from_pretrained(
        "frothywater/kanade-25hz",
        revision="16c9a61ff94a1a197306ab0d4c71865a2ffafbd1",
    ).eval().to(device)

    rank_output, invalid_count = encode_dataset_batches(
        source,
        rank=rank,
        world_size=world_size,
        model=model,
        device=device,
        audio_column=args.audio_column,
        text_column=args.text_column,
        batch_size=args.batch_size,
    )
    print(f"rank {rank}: encoded={len(rank_output)}, invalid={invalid_count}", flush=True)

    if len(rank_output) > 0:
        rank_output.save_to_disk(str(parts_dir / f"rank-{rank:05d}"))
    (parts_dir / f"rank-{rank:05d}.done").touch()

    if rank == 0:
        wait_for_rank_outputs(parts_dir, world_size)
        merge_encoded_outputs(
            parts_dir=parts_dir,
            output_dir=args.output_dir,
            world_size=world_size,
            split=args.split,
        )
    else:
        while not args.output_dir.exists():
            time.sleep(1.0)


if __name__ == "__main__":
    main()
