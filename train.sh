#!/usr/bin/env bash
ABLATION=${ABLATION:-full}
python -u train.py --config_file configs/train_mosi.yaml --ablation "$ABLATION"
