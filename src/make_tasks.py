#!/usr/bin/env python3
"""Generate masked DNA prediction tasks."""

import argparse
import csv
import random

BASES = 'ACGT'

FAMILIES = [
    ('GA?TCA', ['CCGGAT', 'TTAGGA', 'ATCCGT', 'GGATCT']),
    ('TC?AGG', ['ACCTTG', 'GTCAAC', 'CTTGGA', 'AAGCCT'])
]

KEYS = {k for _, group in FAMILIES for k in group}


def generate(rng, task, length, max_attempts=10000):

    for _ in range(max_attempts):

        # Select nonoverlapping insertion positions.
        starts = rng.sample(
            range(length - 5),
            3 if task == 'association' else 2
        )

        if any(abs(a - b) < 6
               for i, a in enumerate(starts)
               for b in starts[i + 1:]):
            continue

        target, partner = starts[:2]
        decoy = -1

        # Generate the motifs.
        if task == 'similarity':
            motif = ''.join(rng.choices(BASES, k=6))
            label = motif[2]

            inserts = [
                (target, motif),
                (partner, motif)
            ]

        else:
            family = rng.randrange(len(FAMILIES))
            template, keys = FAMILIES[family]

            label = rng.choice(BASES)
            motif = template.replace('?', label)

            decoy = starts[2]
            decoy_motif = rng.choice(FAMILIES[1 - family][1])

            inserts = [
                (target, motif),
                (partner, keys[BASES.index(label)]),
                (decoy, decoy_motif)
            ]

        # Generate a random background sequence.
        seq = list(rng.choices(BASES, k=length))

        # Insert the motifs.
        for start, motif in inserts:
            seq[start:start + 6] = motif

        # Mask the third base of the target motif.
        mask = target + 2
        seq[mask] = '?'
        seq = ''.join(seq)

        # Reject sequences containing ambiguous matches.
        if task == 'similarity':
            pattern = seq[target:target + 6]

            matches = [
                i for i in range(length - 5)
                if i != target
                and '?' not in seq[i:i + 6]
                and seq[i:i + 2] == pattern[:2]
                and seq[i + 3:i + 6] == pattern[3:]
            ]

            if matches != [partner]:
                continue

        else:
            matches = [
                i for i in range(length - 5)
                if seq[i:i + 6] in KEYS
            ]

            if sorted(matches) != sorted([partner, decoy]):
                continue

        return (
            seq,
            mask,
            label,
            partner,
            abs(target - partner),
            decoy
        )

    raise RuntimeError(
        f'Failed to generate a valid {task} sequence '
        f'after {max_attempts} attempts'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--task',
                        choices=['similarity', 'association'],
                        required=True)

    parser.add_argument('--n',
                        type=int,
                        default=20000)

    parser.add_argument('--length',
                        type=int,
                        default=100)

    parser.add_argument('--seed',
                        type=int,
                        default=1)

    parser.add_argument('--out',
                        required=True)

    args = parser.parse_args()

    if args.length < 24:
        parser.error('length must be at least 24')

    if args.n < 1:
        parser.error('n must be positive')

    rng = random.Random(args.seed)

    with open(args.out, 'w') as f:
        writer = csv.writer(f,
                            delimiter='\t',
                            lineterminator='\n')

        writer.writerow([
            'sequence',
            'mask',
            'label',
            'partner',
            'distance',
            'decoy'
        ])

        for _ in range(args.n):
            writer.writerow(
                generate(rng, args.task, args.length)
            )

    print(f'Wrote {args.n} {args.task} sequences to {args.out}')


if __name__ == '__main__':
    main()
