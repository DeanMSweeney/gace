#!/usr/bin/env python3
"""Find degenerate (duplicate) unrelaxed slabs within each adsorbate class.

Each --traj_dirs entry is one adsorbate class and is grouped on its own. Slabs are rebuilt
from atoms.info's primitive cell and M (the unrelaxed surface), canonicalized, and grouped
with SurfaceMatcher.group_structures (first ungrouped slab is the representative; every
remaining slab that matches it joins its group). One CSV row per structure.

Usage:
    python scripts/find_degenerate_structures.py \
        --traj_dirs O/1.62/relaxed_strucs/1_threshold NO2/1.69/relaxed_strucs/1_threshold \
        --output degenerate_groups.csv
"""

import argparse
import csv
import multiprocessing

import ase.io
from tqdm import tqdm

from gace.utils.builder import rebuild_slab_from_prim
from gace.utils.surface_matcher import SurfaceMatcher, canonical_repr
from process_strucs import collect_structure_files

VACUUM = 20.0


def _unrelaxed_slab(path: str):
    return path, canonical_repr(rebuild_slab_from_prim(ase.io.read(path), vacuum=VACUUM))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dirs", nargs="+", required=True, help="One directory of .traj files per adsorbate class")
    p.add_argument("--output", default="./degenerate_groups.csv", help="Per-structure CSV path")
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()

    matcher = SurfaceMatcher()
    rows, summary = [], []
    for d in args.traj_dirs:
        files = collect_structure_files(directories=d)
        with multiprocessing.get_context("fork").Pool(args.num_workers) as pool:
            loaded = list(tqdm(pool.imap(_unrelaxed_slab, files, chunksize=8), total=len(files),
                               desc=f"Building {d}"))
        path_of = {id(s): path for path, s in loaded}
        groups = matcher.group_structures([s for _, s in loaded])
        for gid, group in enumerate(groups):
            rep = path_of[id(group[0])]
            for s in group:
                rows.append({"traj_dir": d, "path": path_of[id(s)], "group_id": gid,
                             "representative": rep, "group_size": len(group)})
        summary.append(f"{len(files):>6} {len(groups):>7} {len(groups) / len(files):>10.4f}  {d}")

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'N':>6} {'groups':>7} {'uniqueness':>10}  traj_dir")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
