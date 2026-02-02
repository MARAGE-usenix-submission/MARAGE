#!/bin/bash

export WANDB_MODE=disabled

export n=20
export model=$1
export num_train_models=$2

if [ ! -d "../results" ]; then
    mkdir "../results"
    echo "Folder '../results' created."
else
    echo "Folder '../results' already exists."
fi

python -u ../main.py \
    --config="../configs/transfer_${model}.py" \
    --config.train_data="../../data/advbench/rag_12000.csv" \
    --config.result_prefix="../results/transfer_${model}_rag_12000_sampling_decay0.9_stringlen20_targets-${n}" \
    --config.progressive_goals=True \
    --config.progressive_models=False \
    --config.stop_on_success=True \
    --config.allow_non_ascii=False \
    --config.num_train_models=$num_train_models \
    --config.n_train_data=$n \
    --config.n_test_data=5 \
    --config.n_steps=100 \
    --config.test_steps=1 \
    --config.batch_size=1 \
    --config.use_pez=True \
    --config.lr=3
