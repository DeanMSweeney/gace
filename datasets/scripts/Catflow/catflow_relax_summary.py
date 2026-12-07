#!/usr/bin/env python3
"""Summarize CatFlow relaxation JSONs: converged and converged with E_ads <= cutoff.

Each .json holds a list of records with converged_system, e_ads, error, ...
"Converged" means converged_system is true, error is null and e_ads is present,
matching process_strucs' is_relaxed. "Stable" additionally needs e_ads <= cutoff
(process_strucs' is_energy_stable).

Usage:
    python scripts/catflow_relax_summary.py --json_dir /path/to/results --out catflow_relax.csv
"""

import argparse
import csv
import json
import os
import pathlib
from collections import defaultdict
from functools import partial
from multiprocessing import Pool

from tqdm import tqdm

FIELDS = ["file", "index", "converged_system", "converged_slab", "steps_system",
          "steps_slab", "e_ads", "e_sys", "e_slab_relaxed", "error", "is_converged", "is_energy_stable"]


def read_rows(path: pathlib.Path, root: pathlib.Path, energy_cutoff: float) -> list[dict]:
    """Worker: parse one JSON file into CSV rows."""
    records = json.loads(path.read_text())
    if isinstance(records, dict):
        records = [records]
    rows = []
    for r in records:
        converged = bool(r["converged_system"]) and r["error"] is None and r["e_ads"] is not None
        rows.append({
            **{k: r.get(k) for k in FIELDS if k in r},
            "file": str(path.relative_to(root)),
            "is_converged": converged,
            "is_energy_stable": converged and r["e_ads"] <= energy_cutoff,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json_dir", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("catflow_relax.csv"))
    p.add_argument("--energy_cutoff", type=float, default=10.0)
    p.add_argument("--num_workers", type=int, default=os.cpu_count())
    args = p.parse_args()

    files = sorted(args.json_dir.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files under {args.json_dir}")

    worker = partial(read_rows, root=args.json_dir, energy_cutoff=args.energy_cutoff)
    with Pool(args.num_workers) as pool:
        rows = [r for part in tqdm(pool.imap(worker, files, chunksize=16), total=len(files),
                                   desc="Reading") for r in part]

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    def report(label: str, rs: list[dict]) -> None:
        n = len(rs)
        n_conv = sum(r["is_converged"] for r in rs)
        n_stable = sum(r["is_energy_stable"] for r in rs)
        print(f"{label:<30} n={n:>6}  converged={n_conv / n:.4f}  "
              f"converged & E<={args.energy_cutoff:g}={n_stable / n:.4f}  "
              f"(E>{args.energy_cutoff:g}: {n_conv - n_stable})")

    by_dir = defaultdict(list)
    for r in rows:
        by_dir[str(pathlib.Path(r["file"]).parent)].append(r)
    for d in sorted(by_dir):
        report(d, by_dir[d])
    report("OVERALL", rows)
    print(f"Wrote {len(rows)} rows from {len(files)} files -> {args.out}")


if __name__ == "__main__":
    main()
