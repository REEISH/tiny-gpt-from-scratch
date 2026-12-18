"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_char_vocab
def build_char_vocab(text):
    # TODO: return a dict mapping each unique character in text to an integer id in sorted order
    mapping = {}
    i = 0
    for char in sorted(text):
        if char not in mapping:
            mapping[char] = i
            i += 1
    return mapping

# Step 2 - build_id_to_char
def build_id_to_char(char_to_id):
    # TODO: invert the char->id dict into an id->char dict for decoding
    id_to_char = {}
    keys = char_to_id.keys()
    for key in keys:
        if char_to_id[key] not in id_to_char:
            id_to_char[char_to_id[key]] = key 
    return id_to_char

# Step 3 - encode_text
import numpy as np

def encode_text(text, char_to_id):
    # TODO: convert the string into a 1D int64 numpy array of token ids using char_to_id
    x = []
    for char in text:
        x.append(char_to_id[char])
    return np.asarray(x, dtype='int64')

# Step 4 - decode_ids
def decode_ids(ids, id_to_char):
    # TODO: convert a sequence of integer token ids back into the original string
    original_string = []
    for idx in ids:
        original_string.append(id_to_char[idx])
    return "".join(original_string)

# Step 5 - make_batches
import numpy as np

def make_batches(data, batch_size, block_size, rng):
    # TODO: sample batch_size random windows of length block_size from data and return (x, y) where y is x shifted by one.
    data = np.asarray(data)
    ix = rng.integers(0, len(data) - block_size, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y

