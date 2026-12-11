from datasets import load_dataset, Audio, concatenate_datasets, Dataset, load_from_disk

# datasetの読み込み
dataset_1 = load_dataset(
    "amphion/Emilia-Dataset",
    data_files={"ja": "Emilia/JA/*.tar"},
    split="ja",
    num_proc=8,
    revision="d7f2f7340a6385696f3766c8049fa920a4707c07",
)

dataset_2 = load_dataset(
    "amphion/Emilia-Dataset",
    data_files={"ja": "Emilia-YODAS/JA/*.tar"},
    split="ja",
    num_proc=8,
    revision="d7f2f7340a6385696f3766c8049fa920a4707c07",
)

# mp3列をAudio型に変換する
dataset_1:Dataset = dataset_1.cast_column("mp3", Audio(decode=False))
dataset_2:Dataset = dataset_2.cast_column("mp3", Audio(decode=False))

# 2つのデータセットを結合する
dataset = concatenate_datasets([dataset_1, dataset_2])

# json列からtext列を作成, mp3列をaudio列にリネームする
dataset = dataset.map(lambda x: {"text": x['json']["text"]}, num_proc=12)
dataset = dataset.rename_column('mp3', "audio")

# 保存
dataset.save_to_disk(f"./raw-tts-dataset_emilia", max_shard_size="5GB")