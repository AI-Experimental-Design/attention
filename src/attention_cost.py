#!/usr/bin/env python3
"""How many attention weights does one layer compute?

Every position attends to every position, so a layer with L positions and
h heads computes h * L * L weights. Models that read long sequences first
shrink L by pooling neighboring bases into bins.

Usage:
    python attention_cost.py --length 100 1000 196608 --bin 1 128 --heads 8
"""
import argparse


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--length', type=int, nargs='+', required=True)
    p.add_argument('--bin', type=int, nargs='+', default=[1])
    p.add_argument('--heads', type=int, default=8)
    return p.parse_args()


def main():
    args = get_args()
    print(f'{"bases":>9s} {"bin":>5s} {"positions":>10s} {"weights per layer":>18s} {"memory (float32)":>17s}')
    for L in args.length:
        for b in args.bin:
            n = L // b
            if n == 0:
                continue
            w = args.heads * n * n
            mem = w * 4
            unit = 'GB' if mem >= 1e9 else 'MB' if mem >= 1e6 else 'KB'
            val = mem / {'GB': 1e9, 'MB': 1e6, 'KB': 1e3}[unit]
            print(f'{L:9d} {b:5d} {n:10d} {w:18,d} {val:13.1f} {unit}')


if __name__ == '__main__':
    main()
