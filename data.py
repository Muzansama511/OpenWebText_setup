from collections import deque
import random
import sys
import pandas as pd
from torch.utils.data import Dataset
import tiktoken
import torch
import numpy as np
import os
from tqdm import tqdm
from functools import partial
from time import time
import pyarrow.parquet as pq

'''
MASK is '♥' <Alt + 147896323>
'''

def get_tiktokenizer():
    base = tiktoken.get_encoding("cl100k_base")
    # print(base._special_tokens)
    custom_special_tokens = {
        **base._special_tokens,
        "♣": 100277,   # CLS
        "♦": 100278,   # SEP
        "♥": 100279,   # MASK
        "♠": 100280,   # PAD
    }

    enc = tiktoken.Encoding(
        name="cl100k_worldmodel",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens=custom_special_tokens,
    )

    CLS_ID = enc._special_tokens["♣"]
    SEP_ID = enc._special_tokens["♦"]
    TOTAL_VOCAB_SIZE = enc.n_vocab
    SPECIAL_VOCAB_SIZE = len(enc._special_tokens)
    return enc, {"CLS_ID": CLS_ID, "SEP_ID": SEP_ID, "MASK_ID": enc._special_tokens["♥"], "PAD_ID": enc._special_tokens["♠"], "VOCAB_SIZE": TOTAL_VOCAB_SIZE - SPECIAL_VOCAB_SIZE, "SPECIAL_VOCAB_SIZE" : SPECIAL_VOCAB_SIZE}


def make_dataset_to_bin(dataset_dir="/scratch/OpenWebText/plain_text"):

    parquet_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if f.endswith('.parquet')]
    out_parent = os.path.dirname(dataset_dir) if dataset_dir[-1] != '/' else os.path.dirname(os.path.dirname(dataset_dir))

    block_size = 512
    content_size = block_size - 2   # leaves room for CLS + SEP per chunk
    val_fraction = 0.05
    chunk_size = 2000                # texts processed per tokenize call
    num_threads = 4
    min_chunk_tokens = 32             # drop tiny leftover tail chunks (mostly padding, low signal)

    enc, meta = get_tiktokenizer()
    CLS_ID = meta["CLS_ID"]
    SEP_ID = meta["SEP_ID"]

    train_bin_path = os.path.join(out_parent, "train.bin")
    val_bin_path = os.path.join(out_parent, "val.bin")

    train_offsets = [0]
    val_offsets = [0]
    train_total = 0
    val_total = 0
    doc_counter = 0

    with open(train_bin_path, "wb") as f_train, open(val_bin_path, "wb") as f_val:
        for pf in tqdm(parquet_files, desc="parquet files"):
            table = pq.read_table(pf, columns=["text"])
            texts = table.column("text").to_pylist()
            del table

            for start in tqdm(range(0, len(texts), chunk_size), desc=f"chunks in {os.path.basename(pf)}", leave=False):
                text_chunk = texts[start:start + chunk_size]
                body_ids_batch = enc.encode_ordinary_batch(text_chunk)

                for body_ids in body_ids_batch:
                    if not body_ids:
                        continue

                    # split this single document into multiple non-overlapping content_size pieces
                    for i in range(0, len(body_ids), content_size):
                        piece = body_ids[i:i + content_size]
                        if len(piece) < min_chunk_tokens:
                            continue  # skip negligible tail fragments

                        seq = np.array([CLS_ID] + piece + [SEP_ID], dtype=np.uint32)

                        if doc_counter % int(1 / val_fraction) == 0:
                            f_val.write(seq.tobytes())
                            val_total += len(seq)
                            val_offsets.append(val_total)
                        else:
                            f_train.write(seq.tobytes())
                            train_total += len(seq)
                            train_offsets.append(train_total)

                        doc_counter += 1
                print(f"train: {train_total} tokens, {len(train_offsets)-1} chunks -> {train_total*4/1e6:.1f} MB")
                print(f"val:   {val_total} tokens, {len(val_offsets)-1} chunks -> {val_total*4/1e6:.1f} MB")

                del text_chunk, body_ids_batch

            del texts

    np.save(os.path.join(out_parent, "train_offsets.npy"), np.array(train_offsets, dtype=np.int64))
    np.save(os.path.join(out_parent, "val_offsets.npy"), np.array(val_offsets, dtype=np.int64))


class OpenWebTextDatasetFromBin(Dataset):
    def __init__(self, train_or_val='train', perc_to_use = 0.9, parent_dir = '/scratch/OpenWebText/'):
        '''
        cutoff is the size of the text sample
        '''
        self.file_cache = deque(maxlen=10)  # Cache for 10 files
        self.parent_dir = parent_dir
        self.perc_to_use = perc_to_use
        assert 0<perc_to_use<=1, 'perc_to_use Should be a valid percentage'
        self.return_tokens = True # Can only return tokens
        if train_or_val == 'train':
            self.bin_path = os.path.join(self.parent_dir, 'train.bin')
            # print(self.bin_path)
            self.offsets = np.load(os.path.join(self.parent_dir, 'train_offsets.npy'))
    
        else:    
            self.bin_path = os.path.join(self.parent_dir, 'val.bin')
            self.offsets = np.load(os.path.join(self.parent_dir, 'val_offsets.npy'))
        
        self.data = np.memmap(self.bin_path, dtype=np.uint32, mode="r")
        
        # self.enc = tiktoken.get_encoding("cl100k_base")  # Used by GPT-4, GPT-3.5-turbo
    def __len__(self):
        return int((len(self.offsets)-1)*self.perc_to_use)

    def __getitem__(self, idx):
        # Find which file the index belongs to
        # s_loc = time()
        start = self.offsets[idx]
        end = self.offsets[idx+1]
             
        return self.data[start:end].copy()

if __name__ == "__main__":
    goal = sys.argv[1] if len(sys.argv)>1 else "continue"
    db_dir = sys.argv[2] if len(sys.argv)>2 else "Dataset"
    if goal=="binarize":
        if os.path.exists(os.path.join(db_dir, "train.bin")):
            os.remove(os.path.join(db_dir, "train.bin"))
        if os.path.exists(os.path.join(db_dir, "val.bin")):
            os.remove(os.path.join(db_dir, "val.bin"))
        make_dataset_to_bin(os.path.join(db_dir, "plain_text"))
    elif goal=="testpq":
        try:
            if len([f for f in os.listdir(os.path.join(db_dir, "plain_text")) if f.endswith(".parquet")])==80:
                print("Succesfully tested the presence of 80 pq files of OWT")
            else:
                print("Not all PQ files are installed")
        except:
            print("PQ check failed")
    elif goal=="testbin":
        try:
            d = OpenWebTextDatasetFromBin(parent_dir=db_dir)
            a = d[10]
            print("Successfully tested the bin file")
        except:
            print("Unsuccessful in making the bin file")
        
    else:
        pass
    exit()