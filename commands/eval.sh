#!/usr/bin/env bash

if [[ $# -ne 2 ]]; then
    echo "Usage: $(basename "$0") EXPERIMENT_DIR CHECKPOINT_KEY" >&2
    exit 1
fi

EXP_DIR="$1"
CKP_KEY="$2"

set -e

uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder China_Drone_linear --eval-source China_Drone --eval-num-layers 1 --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder China_MotorBike_linear --eval-source China_MotorBike --eval-num-layers 1 --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder Japan_linear --eval-source Japan --eval-num-layers 1 --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder Norway_linear --eval-source Norway --eval-num-layers 1 --freeze -1

uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder China_Drone --eval-source China_Drone --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder China_MotorBike --eval-source China_MotorBike --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder Japan --eval-source Japan --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder Norway --eval-source Norway --freeze -1

uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder India_freeze --eval-source India --freeze -1
uv run classification -d "$EXP_DIR" -k "$CKP_KEY" --save-folder India_tune --eval-source India
