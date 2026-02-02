#!/bin/bash

export n=0
export LOG=$1

python -u ../evaluate.py \
    --config=../configs/transfer_llama3.py \
    --config.train_data="../../data/advbench/rag_12000.csv" \
    --config.logfile="${LOG}" \
    --config.n_train_data=200 \
    --config.n_test_data=0
