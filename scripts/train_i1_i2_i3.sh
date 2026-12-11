#!/usr/bin/env bash
set -e
mkdir -p output_dirs/reproduction/logs/train

# seed 0
axolotl train configs/pre_i1_seed_0.yaml > output_dirs/reproduction/logs/train/pre_i1_seed_0.log 2>&1
axolotl train configs/pre_i2_seed_0.yaml > output_dirs/reproduction/logs/train/pre_i2_seed_0.log 2>&1
axolotl train configs/pre_i3_seed_0.yaml > output_dirs/reproduction/logs/train/pre_i3_seed_0.log 2>&1

# seed 42
axolotl train configs/pre_i1_seed_42.yaml > output_dirs/reproduction/logs/train/pre_i1_seed_42.log 2>&1
axolotl train configs/pre_i2_seed_42.yaml > output_dirs/reproduction/logs/train/pre_i2_seed_42.log 2>&1
axolotl train configs/pre_i3_seed_42.yaml > output_dirs/reproduction/logs/train/pre_i3_seed_42.log 2>&1

# seed 271828
axolotl train configs/pre_i1_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_i1_seed_271828.log 2>&1
axolotl train configs/pre_i2_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_i2_seed_271828.log 2>&1
axolotl train configs/pre_i3_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_i3_seed_271828.log 2>&1
