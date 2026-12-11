#!/usr/bin/env bash
set -e
mkdir -p output_dirs/reproduction/logs/train

# seed 0
axolotl train configs/pre_d0_seed_0.yaml > output_dirs/reproduction/logs/train/pre_d0_seed_0.log 2>&1
axolotl train configs/pre_d1_seed_0.yaml > output_dirs/reproduction/logs/train/pre_d1_seed_0.log 2>&1
axolotl train configs/pre_d2_seed_0.yaml > output_dirs/reproduction/logs/train/pre_d2_seed_0.log 2>&1
axolotl train configs/pre_static_seed_0.yaml > output_dirs/reproduction/logs/train/pre_static_seed_0.log 2>&1


# seed 42
axolotl train configs/pre_d0_seed_42.yaml > output_dirs/reproduction/logs/train/pre_d0_seed_42.log 2>&1
axolotl train configs/pre_d1_seed_42.yaml > output_dirs/reproduction/logs/train/pre_d1_seed_42.log 2>&1
axolotl train configs/pre_d2_seed_42.yaml > output_dirs/reproduction/logs/train/pre_d2_seed_42.log 2>&1
axolotl train configs/pre_static_seed_42.yaml > output_dirs/reproduction/logs/train/pre_static_seed_42.log 2>&1


# seed 271828
axolotl train configs/pre_d0_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_d0_seed_271828.log 2>&1
axolotl train configs/pre_d1_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_d1_seed_271828.log 2>&1
axolotl train configs/pre_d2_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_d2_seed_271828.log 2>&1
axolotl train configs/pre_static_seed_271828.yaml > output_dirs/reproduction/logs/train/pre_static_seed_271828.log 2>&1
