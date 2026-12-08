#!/usr/bin/env python3
"""Attention with hand-made queries, keys, and values.

Each position is described by the k-mer starting there, one-hot encoded
(4k numbers). We pick one position to ask the question, the query. Every
position offers a key, here the same k-mer vector. The score between the
query and each key is their dot product, which is just the number of
matching bases. Softmax turns the scores into weights that add to 1.

    weight_j = exp(score_j / T) / sum_i exp(score_i / T)

T (temperature) sets how sharp the weights are. Each position also offers a
value. Here the value is the position's own index, so the attention output,
the weighted average of the values, is where the model "thinks" the
best match is.

The query's own position is skipped, since a k-mer always matches itself.

Usage:
    python attention_by_hand.py --seq ACGTTGCAAGTACGTTCCA --query 0 --k 4 --T 0.5
"""
import argparse

import numpy as np


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seq', required=True)
    p.add_argument('--query', type=int, default=0)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--T', type=float, default=0.5)
    p.add_argument('-o', '--output', help='write position and weight here')
    return p.parse_args()


def onehot(kmer):
    v = np.zeros(4 * len(kmer))
    for i, b in enumerate(kmer):
        v[4 * i + 'ACGT'.index(b)] = 1
    return v


def main():
    args = get_args()
    s, k = args.seq, args.k
    n = len(s) - k + 1
    keys = np.array([onehot(s[i:i + k]) for i in range(n)])
    q = keys[args.query]
    scores = keys @ q
    scores[args.query] = -np.inf
    w = np.exp((scores - scores[np.isfinite(scores)].max()) / args.T)
    w /= w.sum()
    values = np.arange(n)
    out = (w * values).sum()
    print(f'query: position {args.query}, {s[args.query:args.query + k]}')
    print(f'{"pos":>4s} {"kmer":>{k + 1}s} {"score":>6s} {"weight":>7s}')
    for i in range(n):
        if i == args.query:
            continue
        print(f'{i:4d} {s[i:i + k]:>{k + 1}s} {scores[i]:6.0f} {w[i]:7.3f}')
    print(f'output (weighted average of positions) = {out:.2f}')
    if args.output:
        with open(args.output, 'w') as f:
            f.write('position\tweight\n')
            for i in range(n):
                f.write(f'{i}\t{w[i]:.4f}\n')


if __name__ == '__main__':
    main()
