"""Shared protocol for the detailed arm's feedback-delay experiments."""

import csv
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "results/reference/delays"
DELAYS = [0, 20, 40, 60, 70, 75, 80, 100, 125, 150, 175, 200]
PD_DELAYS = sorted(set(range(0, 501, 10)) | {45} | set(range(71, 80)))
SEEDS = list(range(7, 12))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
