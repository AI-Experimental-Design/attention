#!/usr/bin/env python3
"""Generate labeled DNA sequences for two tasks that need long-range context.

--task match   The first 6 bases are a random barcode. Label 1 if an exact
               copy of the barcode appears somewhere else in the sequence.
               Label 0 if it does not. With --decoy_frac, that fraction of the
               negatives contain a decoy, a copy with one base changed. The barcode is different in
               every sequence, so there is no fixed motif to learn. The model
               has to compare the start of the sequence to the rest of it,
               the way an enhancer has to be compatible with its promoter.

--task order   Every sequence contains motif A (TATAAA) and motif B
               (GGGCGG) once each, at random positions. Label 1 if A comes
               before B. Both classes contain exactly the same motifs, so the
               only difference is their order.

The column 'distance' records how far apart the two copies (match) or the
two motifs (order) are.

Usage:
    python make_tasks.py --task match --n 20000 --out out/match.tsv
    python make_tasks.py --task order --n 20000 --out out/order.tsv
"""
import argparse

import numpy as np

BASES = np.array(list('ACGT'))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['match', 'order'], required=True)
    p.add_argument('--n', type=int, default=20000)
    p.add_argument('--length', type=int, default=100)
    p.add_argument('--k', type=int, default=6, help='barcode length')
    p.add_argument('--decoy_frac', type=float, default=0.0,
                   help='match: fraction of negatives with a one-mismatch decoy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


def has_copy(seq, kmer, start):
    return kmer in seq[start:]


def make_match(rng, L, k, decoy_frac):
    while True:
        s = rng.choice(BASES, size=L)
        bc = s[:k].copy()
        label = int(rng.random() < 0.5)
        pos = rng.integers(k + 2, L - k + 1)
        if label:
            s[pos:pos + k] = bc
        elif rng.random() < decoy_frac:
            decoy = bc.copy()
            j = rng.integers(k)
            decoy[j] = rng.choice([b for b in BASES if b != bc[j]])
            s[pos:pos + k] = decoy
        seq = ''.join(s)
        # reject sequences where the label is wrong by chance
        if has_copy(seq, seq[:k], 1) == bool(label):
            return seq, label, int(pos)


def make_order(rng, L):
    A, B = 'TATAAA', 'GGGCGG'
    while True:
        s = rng.choice(BASES, size=L)
        p1, p2 = sorted(rng.choice(L - 6, size=2, replace=False))
        if p2 - p1 < 7:
            continue
        label = int(rng.random() < 0.5)
        first, second = (A, B) if label else (B, A)
        s[p1:p1 + 6] = list(first)
        s[p2:p2 + 6] = list(second)
        seq = ''.join(s)
        if seq.count(A) == 1 and seq.count(B) == 1:
            return seq, label, int(p2 - p1)


def main():
    args = get_args()
    rng = np.random.default_rng(args.seed)
    with open(args.out, 'w') as f:
        f.write('seq\tlabel\tdistance\n')
        labels = []
        for _ in range(args.n):
            if args.task == 'match':
                seq, y, d = make_match(rng, args.length, args.k, args.decoy_frac)
            else:
                seq, y, d = make_order(rng, args.length)
            labels.append(y)
            f.write(f'{seq}\t{y}\t{d}\n')
    print(f'wrote {args.out}: {args.n} sequences, {np.mean(labels):.1%} label 1')


if __name__ == '__main__':
    main()
