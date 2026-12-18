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

