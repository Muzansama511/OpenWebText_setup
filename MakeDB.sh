#!/bin/bash

# Setup environment
conda activate ml

# Set up the HF token
# hf auth login --token <hf_token>
PATH_TO_DB="/scratch/OpenWebText/"
# Count parquet files
PARQUET_COUNT=$(find $PATH_TO_DB -maxdepth 1 -type f -name "*.parquet" | wc -l)

echo "Found $PARQUET_COUNT parquet files."

# Download only if fewer than 80 parquet files exist
if [ "$PARQUET_COUNT" -lt 80 ]; then
    echo "Fewer than 80 parquet files found. Downloading OpenWebText..."

    mkdir -p $PATH_TO_DB

    hf download Skylion007/openwebtext \
        --repo-type dataset \
        --local-dir $PATH_TO_DB \
        --max-workers 10
else
    echo "80 or more parquet files found. Skipping download."
fi

# Run test
echo "Running PQ test..."
python Dataset/data.py "testpq" "${PATH_TO_DB}"

# Binarize only if train_offsets.npy does not exist
if [ ! -f "$PATH_TO_DB/train_offsets.npy" ]; then
    echo "train_offsets.npy not found. Starting binarization..."
    python Dataset/data.py "binarize" "${PATH_TO_DB}"
else
    echo "train_offsets.npy already exists. Skipping binarization."
fi

# Run binary-data test
echo "Running binary file test..."
python Dataset/data.py "testbin" "${PATH_TO_DB}"
