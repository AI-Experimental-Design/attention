#!/usr/bin/env python3
"""Train a CNN or attention model on a task from make_tasks.py.

The first 80% of the file is training data and the last 20% is test data.
Reports test accuracy overall and binned by distance.

Requires: torch

Usage:
    python train.py --data out/match.tsv --model cnn --out_prefix out/match.cnn
    python train.py --data out/match.tsv --model attn --out_prefix out/match.attn
    python train.py --data out/order_200.tsv --load out/order.attn.pt
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

import models

LUT = {b: i for i, b in enumerate('ACGT')}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--model', choices=list(models.MODELS))
    p.add_argument('--d', type=int, default=32)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--kernel', type=int, default=9, help='cnn kernel width')
    p.add_argument('--no_pos', action='store_true')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--load', help='skip training, load this saved model, and test it on all of --data')
    p.add_argument('--out_prefix')
    return p.parse_args()


def load(path):
    rows = [l.rstrip('\n').split('\t') for l in open(path)][1:]
    x = torch.tensor([[LUT[b] for b in r[0]] for r in rows])
    y = torch.tensor([float(r[1]) for r in rows])
    d = np.array([int(r[2]) for r in rows])
    return x, y, d


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    x, y, dist = load(args.data)
    if args.load:
        ck = torch.load(args.load, weights_only=False)
        model = models.MODELS[ck['model']](**ck['config'])
        model.load_state_dict(ck['state'])
        model.eval()
        with torch.no_grad():
            ok = ((model(x) > 0).float() == y).numpy()
        print(f'{args.load} on {args.data}: accuracy {ok.mean():.3f} (n={len(y)})')
        return
    n_tr = int(0.8 * len(y))
    config = dict(d=args.d, length=x.shape[1], heads=args.heads, layers=args.layers,
                  kernel=args.kernel, use_pos=not args.no_pos)
    model = models.MODELS[args.model](**config)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f'{args.model}: {sum(p.numel() for p in model.parameters())} parameters, '
          f'{n_tr} training and {len(y) - n_tr} test sequences')
    t0 = time.time()
    with open(args.out_prefix + '.log.tsv', 'w') as log:
        log.write('epoch\ttrain_loss\ttrain_acc\ttest_acc\n')
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr)
            tot, correct = 0.0, 0
            for i in range(0, n_tr, args.batch):
                idx = perm[i:i + args.batch]
                logit = model(x[idx])
                loss = F.binary_cross_entropy_with_logits(logit, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
                correct += ((logit > 0).float() == y[idx]).sum().item()
            model.eval()
            with torch.no_grad():
                pred = (model(x[n_tr:]) > 0).float()
            test_acc = (pred == y[n_tr:]).float().mean().item()
            log.write(f'{epoch}\t{tot / n_tr:.4f}\t{correct / n_tr:.4f}\t{test_acc:.4f}\n')
            print(f'epoch {epoch:02d} loss={tot / n_tr:.4f} train_acc={correct / n_tr:.3f} '
                  f'test_acc={test_acc:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    ok = (pred == y[n_tr:]).numpy()
    d_te = dist[n_tr:]
    print('test accuracy by distance')
    for lo, hi in [(0, 25), (25, 50), (50, 75), (75, 101)]:
        m = (d_te >= lo) & (d_te < hi)
        print(f'  {lo:3d}-{hi - 1:3d}  n={m.sum():4d}  acc={ok[m].mean():.3f}')
    torch.save({'model': args.model, 'config': config, 'state': model.state_dict()},
               args.out_prefix + '.pt')
    print(f'wrote {args.out_prefix}.pt {args.out_prefix}.log.tsv')


if __name__ == '__main__':
    main()
