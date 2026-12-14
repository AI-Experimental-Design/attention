#!/usr/bin/env python3
"""Train a CNN or single-head attention model on masked DNA."""

import argparse
import csv
import math
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BASES = 'ACGT?'


class Model(nn.Module):
    def __init__(self, kind, emb_dim=8, hidden=64, kernel=9):
        super().__init__()

        self.kind = kind

        self.embed = nn.Embedding(5, emb_dim)

        self.conv1 = nn.Conv1d(
            emb_dim, hidden, kernel,
            padding=kernel // 2
        )

        self.conv2 = nn.Conv1d(
            hidden, hidden, kernel,
            padding=kernel // 2
        )

        if kind == 'attention':
            self.q = nn.Linear(hidden, hidden, bias=False)
            self.k = nn.Linear(hidden, hidden, bias=False)
            self.v = nn.Linear(hidden, hidden, bias=False)

        self.out = nn.Linear(hidden, 4)

    def forward(self, x, mask):

        # Initial embeddings.
        h = self.embed(x).transpose(1, 2)

        # Contextual embeddings.
        h = self.conv1(h).relu()
        h = self.conv2(h).relu()
        h = h.transpose(1, 2)

        # Representation at the masked position.
        row = torch.arange(len(x), device=x.device)
        target = h[row, mask]

        if self.kind == 'attention':

            # Query at the masked position.
            q = self.q(target)

            # Keys and values at every position.
            k = self.k(h)
            v = self.v(h)

            # Scaled dot-product attention.
            s = (q[:, None, :] * k).sum(-1)
            s = s / math.sqrt(k.shape[-1])
            a = s.softmax(-1)

            # Weighted sum of values.
            o = (a[:, :, None] * v).sum(1)

        else:
            a = None
            o = target

        return self.out(o), a


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f, delimiter='\t'))

    return TensorDataset(
        torch.tensor([
            [BASES.index(b) for b in r['sequence']]
            for r in rows
        ]),
        torch.tensor([
            int(r['mask']) for r in rows
        ]),
        torch.tensor([
            BASES.index(r['label']) for r in rows
        ]),
        torch.tensor([
            int(r['distance']) for r in rows
        ]),
        torch.tensor([
            int(r['partner']) for r in rows
        ]),
        torch.tensor([
            int(r['decoy']) for r in rows
        ])
    )


def get_args():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument('--train', required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--test', required=True)

    p.add_argument('--model',
                   choices=['cnn', 'attention'],
                   required=True)

    p.add_argument('--emb_dim', type=int, default=8)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--kernel', type=int, default=9)

    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--seed', type=int, default=1)

    p.add_argument('--save_epochs',
                   action='store_true',
                   help='Save model after every epoch')

    p.add_argument('--out_prefix', required=True)

    args = p.parse_args()

    if args.kernel < 1 or args.kernel % 2 == 0:
        p.error('--kernel must be a positive odd integer')

    return args


def motif_weight(weights, starts):
    """Sum attention weights across each 6 bp motif."""

    offsets = torch.arange(6, device=weights.device)
    indices = starts[:, None] + offsets[None, :]

    return weights.gather(1, indices).sum(1)


def evaluate(model, loader, device, loss_fn, output=None):
    """Evaluate prediction accuracy and attention weights."""

    model.eval()

    total = 0
    correct = 0
    loss_sum = 0.0

    partner_sum = 0.0
    partner_n = 0

    decoy_sum = 0.0
    decoy_n = 0

    if output is not None:
        print(
            'distance\tcorrect\tpartner_weight\tdecoy_weight',
            file=output
        )

    with torch.no_grad():

        for x, m, y, d, p, decoy in loader:

            x = x.to(device)
            m = m.to(device)
            y = y.to(device)

            logits, weights = model(x, m)
            loss = loss_fn(logits, y)

            c = logits.argmax(1) == y

            total += len(y)
            correct += c.sum().item()
            loss_sum += loss.item() * len(y)

            if weights is not None:

                pw = motif_weight(
                    weights, p.to(device)
                ).cpu()

                partner_sum += pw.sum().item()
                partner_n += len(pw)

                dw = torch.full(
                    (len(y),), float('nan')
                )

                valid = decoy >= 0

                if valid.any():

                    valid_device = valid.to(device)

                    values = motif_weight(
                        weights[valid_device],
                        decoy[valid].to(device)
                    ).cpu()

                    dw[valid] = values

                    decoy_sum += values.sum().item()
                    decoy_n += len(values)

            else:

                pw = torch.full(
                    (len(y),), float('nan')
                )

                dw = torch.full(
                    (len(y),), float('nan')
                )

            if output is not None:

                c = c.cpu()

                for i in range(len(y)):
                    print(
                        f'{d[i].item()}\t'
                        f'{int(c[i])}\t'
                        f'{pw[i].item():.6f}\t'
                        f'{dw[i].item():.6f}',
                        file=output
                    )

    return {
        'loss': loss_sum / total,
        'acc': correct / total,
        'partner_weight': (
            partner_sum / partner_n
            if partner_n else float('nan')
        ),
        'decoy_weight': (
            decoy_sum / decoy_n
            if decoy_n else float('nan')
        )
    }


def main():
    args = get_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    model = Model(
        args.model,
        emb_dim=args.emb_dim,
        hidden=args.hidden,
        kernel=args.kernel
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    train = DataLoader(
        load(args.train),
        batch_size=args.batch,
        shuffle=True
    )

    val = DataLoader(
        load(args.val),
        batch_size=args.batch
    )

    test = DataLoader(
        load(args.test),
        batch_size=args.batch
    )

    loss_fn = nn.CrossEntropyLoss()

    n_params = sum(p.numel() for p in model.parameters())

    print(f'Model: {args.model}')
    print(f'Device: {device}')
    print(f'Parameters: {n_params:,}')
    print(f'Training sequences: {len(train.dataset)}')
    print(f'Validation sequences: {len(val.dataset)}')
    print(f'Test sequences: {len(test.dataset)}')

    updates = 0
    t0 = time.time()

    with open(args.out_prefix + '.log.tsv', 'w') as f:

        header = (
            'epoch\t'
            'updates\t'
            'loss\t'
            'train_acc\t'
            'val_loss\t'
            'val_acc\t'
            'val_partner_weight\t'
            'val_decoy_weight\t'
            'elapsed'
        )

        print(header)
        print(header, file=f)

        for epoch in range(args.epochs + 1):

            if epoch > 0:

                model.train()

                total = 0
                correct = 0
                loss_sum = 0.0

                for x, m, y, _, _, _ in train:

                    x = x.to(device)
                    m = m.to(device)
                    y = y.to(device)

                    opt.zero_grad()

                    logits, _ = model(x, m)
                    loss = loss_fn(logits, y)

                    loss.backward()
                    opt.step()

                    updates += 1

                    total += len(y)

                    correct += (
                        logits.argmax(1) == y
                    ).sum().item()

                    loss_sum += loss.item() * len(y)

                train_loss = loss_sum / total
                train_acc = correct / total

            else:

                train_loss = float('nan')
                train_acc = float('nan')

            # Evaluate the model after each epoch.
            metrics = evaluate(
                model, val, device, loss_fn
            )

            elapsed = time.time() - t0

            line = (
                f'{epoch}\t'
                f'{updates}\t'
                f'{train_loss:.5f}\t'
                f'{train_acc:.5f}\t'
                f'{metrics["loss"]:.5f}\t'
                f'{metrics["acc"]:.5f}\t'
                f'{metrics["partner_weight"]:.6f}\t'
                f'{metrics["decoy_weight"]:.6f}\t'
                f'{elapsed:.2f}'
            )

            print(line, flush=True)
            print(line, file=f, flush=True)

            if args.save_epochs:
                torch.save(
                    model.state_dict(),
                    f'{args.out_prefix}.epoch{epoch:03d}.pt'
                )

    # Evaluate the final model on the held-out test set.
    with open(args.out_prefix + '.test.tsv', 'w') as f:

        metrics = evaluate(
            model, test, device, loss_fn,
            output=f
        )

    print(f'Test loss: {metrics["loss"]:.4f}')
    print(f'Test accuracy: {metrics["acc"]:.4f}')
    print(f'Partner weight: {metrics["partner_weight"]:.6f}')
    print(f'Decoy weight: {metrics["decoy_weight"]:.6f}')

    torch.save(
        model.state_dict(),
        args.out_prefix + '.pt'
    )


if __name__ == '__main__':
    main()
