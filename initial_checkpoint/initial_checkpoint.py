#!/usr/bin/env python3
"""論文の実験に使用した、音声トークン追加後の初期モデルを作成する。"""

import argparse
from pathlib import Path

import torch
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer


# 元モデルを固定し、Hub 上の更新によって結果が変わることを防ぐ。
BASE_MODEL = "llm-jp/llm-jp-3-150m-instruct3"
BASE_REVISION = "5be263e1a3613cd5c163f41ad828c8de6a2aa6ec"
BASE_TOKENIZER_LENGTH = 99_574

# Kanade の音声トークン数と、埋め込み行の初期化に使う seed。
SEMANTIC_COUNT = 12_800
INPUT_EMBEDDING_SEED = 42
VOCABULARY_ALIGNMENT = 32


def audio_tokens() -> list[str]:
    """学習データで使う順に、境界トークンと音声トークンを並べる。"""
    boundary_tokens = [
        "<|start_semantic_token|>",
        "<|end_semantic_token|>",
    ]
    semantic_tokens = [
        f"<|semantic_{index}|>" for index in range(SEMANTIC_COUNT)
    ]
    return boundary_tokens + semantic_tokens


def padded_vocab_size(tokenizer_length: int) -> int:
    """モデルの語彙サイズを、tokenizer 長以上の最小の 32 の倍数にする。"""
    return (
        (tokenizer_length + VOCABULARY_ALIGNMENT - 1)
        // VOCABULARY_ALIGNMENT
        * VOCABULARY_ALIGNMENT
    )


def reinitialize_embedding_rows(
    weight: torch.Tensor,
    first_new_token_id: int,
    standard_deviation: float,
    seed: int,
) -> None:
    """指定 ID 以降の行を CPU 上の正規乱数で初期化する。"""
    if weight.device.type != "cpu":
        raise ValueError("埋め込みの初期化は CPU 上で実行してください。")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    new_rows = torch.empty(
        weight[first_new_token_id:].shape,
        dtype=weight.dtype,
        device="cpu",
    )
    new_rows.normal_(mean=0.0, std=standard_deviation, generator=generator)

    with torch.no_grad():
        weight[first_new_token_id:].copy_(new_rows)


def initialize_added_rows(model, first_new_token_id: int, seed: int) -> None:
    """追加 token と padding の行を入力・出力それぞれで初期化する。"""
    standard_deviation = float(model.config.initializer_range)
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight

    reinitialize_embedding_rows(input_weight, first_new_token_id, standard_deviation, seed)
    reinitialize_embedding_rows(output_weight, first_new_token_id, standard_deviation, seed + 1)


def build(output_dir: Path) -> None:
    """元モデルを読み込み、token を追加して初期チェックポイントを保存する。"""
    # 1. 語彙サイズを変更する前に、元モデルと tokenizer を読み込む。
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        dtype=torch.float32,
        device_map="cpu",
    )

    if len(tokenizer) != BASE_TOKENIZER_LENGTH:
        raise ValueError(f"元の tokenizer の長さが想定外です: {len(tokenizer)}")
    if model.get_input_embeddings().weight is model.get_output_embeddings().weight:
        raise ValueError("入力と出力の埋め込みが共有されています。")

    # 2. 境界 token 2 個、semantic token 12,800 個をこの順に追加する。
    tokens = audio_tokens()
    added_tokens = [
        AddedToken(
            token,
            normalized=False,
            rstrip=False,
            lstrip=False,
            single_word=False,
        )
        for token in tokens
    ]
    num_added = tokenizer.add_tokens(added_tokens)
    actual_ids = tokenizer.convert_tokens_to_ids(tokens)
    expected_ids = list(range(BASE_TOKENIZER_LENGTH, BASE_TOKENIZER_LENGTH + len(tokens)))
    if num_added != len(tokens) or actual_ids != expected_ids:
        raise ValueError("追加 token の ID が実験時の設定と一致しません。")

    # 3. 語彙を 32 の倍数に拡張する。tokenizer に対応しない末尾行も作られる。
    model_vocab_size = padded_vocab_size(len(tokenizer))
    model.resize_token_embeddings(model_vocab_size, mean_resizing=False)
    model.config.vocab_size = model_vocab_size

    # 4. 元モデルは tokenizer 長より 10 行多い埋め込みを持つ。
    #    その余剰行にも新 token が割り当たるため、tokenizer の元の末尾から padding の末尾までを再初期化する。既存 token の行には触れない。
    initialize_added_rows(model, BASE_TOKENIZER_LENGTH, INPUT_EMBEDDING_SEED)

    # 5. モデルと tokenizer を同じディレクトリに保存する。
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir, safe_serialization=True)
    print(f"保存先: {output_dir}")
    print(f"tokenizer の長さ: {len(tokenizer)}")
    print(f"モデルの語彙サイズ: {model_vocab_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="空の保存先ディレクトリ")
    args = parser.parse_args()

    if args.output_dir.exists():
        if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
            parser.error("保存先には空のディレクトリを指定してください。")
    build(args.output_dir)


if __name__ == "__main__":
    main()
