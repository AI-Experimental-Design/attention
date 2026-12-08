#!/usr/bin/env python3
"""Count a model's parameters, part by part.

Usage:
    python count_params.py --model attn --layers 1
"""
import argparse

import models


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=list(models.MODELS), default='attn')
    p.add_argument('--d', type=int, default=32)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--length', type=int, default=100)
    return p.parse_args()


def main():
    args = get_args()
    m = models.MODELS[args.model](d=args.d, heads=args.heads, layers=args.layers,
                                  length=args.length)
    total = 0
    for name, p in m.named_parameters():
        print(f'{name:28s} {str(tuple(p.shape)):12s} {p.numel():7d}')
        total += p.numel()
    print(f'{"total":28s} {"":12s} {total:7d}')


if __name__ == '__main__':
    main()
