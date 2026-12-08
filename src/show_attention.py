#!/usr/bin/env python3
"""Run one sequence through a trained attention model and save its attention
weights.

Writes the full matrix (row i = where position i looks, each row sums to 1)
for one head, and prints where the positions at the start of each motif
look most.

Usage:
    python show_attention.py --model out/order.attn.pt --data out/order.tsv --index 16000 --head 0 -o out/attn.ex
"""
import argparse

import numpy as np
import torch

import models

LUT = {b: i for i, b in enumerate('ACGT')}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--index', type=int, default=16000)
    p.add_argument('--head', type=int, default=0)
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('-o', '--out_prefix', required=True)
    return p.parse_args()


def main():
    args = get_args()
    ck = torch.load(args.model, weights_only=False)
    model = models.MODELS[ck['model']](**ck['config'])
    model.load_state_dict(ck['state'])
    model.eval()
    rows = [l.rstrip('\n').split('\t') for l in open(args.data)][1:]
    seq, label = rows[args.index][0], rows[args.index][1]
    x = torch.tensor([[LUT[b] for b in seq]])
    with torch.no_grad():
        p = torch.sigmoid(model(x)).item()
    W = model.blocks[args.layer].attn.last_weights[0, args.head].numpy()
    np.savetxt(args.out_prefix + '.matrix.tsv', W, fmt='%.4f', delimiter='\t')
    print(f'sequence {args.index}, label {label}, predicted P(A before B) = {p:.3f}')
    for name, m in [('A', 'TATAAA'), ('B', 'GGGCGG')]:
        pos = seq.find(m)
        top = np.argsort(W[pos])[::-1][:3]
        print(f'motif {name} {m} at {pos}: looks most at positions '
              + ', '.join(f'{t} ({W[pos, t]:.2f})' for t in top))
    with open(args.out_prefix + '.rows.tsv', 'w') as f:
        a, b = seq.find('TATAAA'), seq.find('GGGCGG')
        f.write('position\tfrom_A\tfrom_B\n')
        for j in range(W.shape[1]):
            f.write(f'{j}\t{W[a, j]:.4f}\t{W[b, j]:.4f}\n')


if __name__ == '__main__':
    main()
