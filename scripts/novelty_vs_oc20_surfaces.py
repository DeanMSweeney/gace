#!/usr/bin/env python3
"""Novelty of generated slabs against every unique OC20 surface (any adsorbate).

Reference: one unrelaxed structure per OC20 surface, from collect_unique_surfaces.py.
For each generated slab, candidates are the reference slabs with the same element set
and every atomic fraction within --composition_tol (process_strucs._comps_match).
Compositions come from the actual slab atoms (tags != 2) on both sides. Only candidates
go through the matcher (SurfaceMatcher on canonicalized slabs by default, plain
StructureMatcher with --no-surface_matcher), on the slab rebuilt from prim + M by default;
the first hit marks the generated slab not novel. Each --traj_dirs entry is one row.

Usage:
    python scripts/novelty_vs_oc20_surfaces.py \
        --traj_dirs O/1.62/relaxed_strucs/1_threshold NO2/1.69/relaxed_strucs/1_threshold \
        --eval_novelty_against datasets/scripts/oc20/oc20_unrelaxed_unique_surfaces/train \
        --ref_cache ./ref_index_oc20_train.pkl
"""

import argparse
import csv
import multiprocessing
import pickle
import time
from collections import defaultdict
from pathlib import Path

import ase.io
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition
from pymatgen.io.ase import AseAtomsAdaptor
from tqdm import tqdm

from gace.utils.builder import rebuild_slab_from_prim
from gace.utils.surface_matcher import SurfaceMatcher, canonical_repr
from process_strucs import _comps_match, _frac, collect_structure_files

ADSORBATE_TAG = 2
VACUUM = 20.0

# Set in main before any fork pool starts; workers inherit them.
_REBUILD_FROM_PRIM = True
_SURFACE_MATCHER = True
_MATCHER = None
_REF_STRUCTURES: dict = {}


def _slab_frac(atoms) -> dict:
    slab = atoms[atoms.get_tags() != ADSORBATE_TAG]
    return _frac(Composition(slab.get_chemical_formula()))


def _reduced(slab):
    """Convert (canonicalized with surface_matcher) and reduce once, so fit() can skip reduction."""
    slab.center(vacuum=VACUUM, axis=2)
    structure = canonical_repr(slab) if _SURFACE_MATCHER else AseAtomsAdaptor().get_structure(slab)
    return StructureMatcher._get_reduced_structure(structure, primitive_cell=True, niggli=True)


def _ref_entry(path: str) -> tuple[str, int, dict]:
    atoms = ase.io.read(path)
    return path, int(atoms.info["sid"]), _slab_frac(atoms)


def _ref_structure(item: tuple[int, str]):
    i, path = item
    atoms = ase.io.read(path)
    return i, _reduced(atoms[atoms.get_tags() != ADSORBATE_TAG])


def _gen_entry(path: str):
    atoms = ase.io.read(path)
    slab = atoms[atoms.get_tags() != ADSORBATE_TAG]
    frac = _slab_frac(atoms)
    formula = Composition(slab.get_chemical_formula()).reduced_formula
    if not _REBUILD_FROM_PRIM:
        return path, formula, frac, _reduced(slab)
    rebuilt = rebuild_slab_from_prim(atoms, vacuum=VACUUM)
    rebuilt_frac = _frac(Composition(rebuilt.get_chemical_formula()))
    if not _comps_match(frac, rebuilt_frac, 1e-6):
        raise ValueError(f"{path}: stored slab {frac} != rebuilt slab {rebuilt_frac}")
    return path, formula, frac, _reduced(rebuilt)


def _match(job):
    """(gen index, structure, candidate ids) -> (gen index, matched ref id or None, n checked, s)."""
    g, structure, cands = job
    t0 = time.time()
    for n, i in enumerate(cands, start=1):
        if _MATCHER.fit(_REF_STRUCTURES[i], structure, skip_structure_reduction=True):
            return g, i, n, time.time() - t0
    return g, None, len(cands), time.time() - t0


def load_ref_index(ref_dirs: list[str], cache: Path | None, pool) -> list[tuple[str, int, dict]]:
    if cache is not None and cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    files = collect_structure_files(directories=ref_dirs)
    refs = list(tqdm(pool.imap(_ref_entry, files, chunksize=64), total=len(files),
                     desc="Reference compositions"))
    if cache is not None:
        with open(cache, "wb") as f:
            pickle.dump(refs, f)
    return refs


def main():
    global _REBUILD_FROM_PRIM, _SURFACE_MATCHER, _MATCHER
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_dirs", nargs="+", required=True,
                   help="One or more directories of generated structure files; each is one row of the report")
    p.add_argument("--eval_novelty_against", nargs="+", required=True,
                   help="One or more directories of reference structures (e.g. OC20 unique surfaces)")
    p.add_argument("--composition_tol", type=float, default=0.05,
                   help="Max per-element atomic-fraction difference for a reference to be a candidate")
    p.add_argument("--rebuild_from_prim", default=True, action=argparse.BooleanOptionalAction,
                   help="Rebuild generated slabs from atoms.info's primitive cell and M (--no-rebuild_from_prim to use stored positions)")
    p.add_argument("--surface_matcher", default=True, action=argparse.BooleanOptionalAction,
                   help="Canonicalize slabs and match with SurfaceMatcher (--no-surface_matcher for plain StructureMatcher)")
    p.add_argument("--ref_cache", type=Path, default=None,
                   help="Pickle of reference compositions; loaded if it exists, written otherwise")
    p.add_argument("--output", default="./novelty_report.txt", help="Summary report path")
    p.add_argument("--novelty_csv", default="./novelty_per_structure.csv", help="Per-structure CSV path")
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()

    _REBUILD_FROM_PRIM = args.rebuild_from_prim
    _SURFACE_MATCHER = args.surface_matcher
    _MATCHER = SurfaceMatcher() if args.surface_matcher else StructureMatcher()
    ctx = multiprocessing.get_context("fork")

    # Generated first: cheap, and fails fast on bad inputs.
    gen_files = [(d, f) for d in args.traj_dirs for f in collect_structure_files(directories=d)]
    with ctx.Pool(args.num_workers) as pool:
        gens = list(tqdm(pool.imap(_gen_entry, [f for _, f in gen_files], chunksize=8),
                         total=len(gen_files), desc="Generated slabs"))
        refs = load_ref_index(ref_dirs=args.eval_novelty_against, cache=args.ref_cache, pool=pool)
    print(f"{len(gens)} generated slabs, {len(refs)} reference surfaces")

    buckets = defaultdict(list)
    for i, (_, _, frac) in enumerate(refs):
        buckets[frozenset(frac)].append(i)

    # Closest composition first, for an earlier exit.
    cands = []
    for _, _, frac, _ in gens:
        hits = [i for i in buckets[frozenset(frac)] if _comps_match(frac, refs[i][2], args.composition_tol)]
        hits.sort(key=lambda i: max(abs(frac[k] - refs[i][2][k]) for k in frac))
        cands.append(hits)
    needed = sorted({i for c in cands for i in c})
    print(f"{sum(map(len, cands))} candidate pairs, {len(needed)} distinct reference surfaces to build")

    with ctx.Pool(args.num_workers) as pool:
        for i, s in tqdm(pool.imap_unordered(_ref_structure, [(i, refs[i][0]) for i in needed], chunksize=8),
                         total=len(needed), desc="Reference structures"):
            _REF_STRUCTURES[i] = s

    jobs = [(g, gens[g][3], cands[g]) for g in range(len(gens)) if cands[g]]
    results = {g: (None, 0, 0.0) for g in range(len(gens))}
    with ctx.Pool(args.num_workers) as pool:
        for g, hit, n, dt in tqdm(pool.imap_unordered(_match, jobs), total=len(jobs), desc="Matching"):
            results[g] = (hit, n, dt)

    rows = []
    for g, ((traj_dir, path), (_, formula, _, _)) in enumerate(zip(gen_files, gens)):
        hit, n_checked, dt = results[g]
        rows.append({
            "traj_dir": traj_dir, "path": path, "formula": formula,
            "n_candidates": len(cands[g]), "n_checked": n_checked,
            "novel": hit is None,
            "matched_sid": "" if hit is None else refs[hit][1],
            "matched_ref": "" if hit is None else refs[hit][0],
            "seconds": f"{dt:.3f}",
        })
    with open(args.novelty_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [f"Novelty vs {len(refs)} reference surfaces in {args.eval_novelty_against}",
             f"composition_tol={args.composition_tol}, rebuild_from_prim={args.rebuild_from_prim}, "
             f"surface_matcher={args.surface_matcher}",
             f"{'N':>6} {'novelty':>8} {'comp_novel':>10} {'mean_cands':>10}  traj_dir"]
    for d in args.traj_dirs:
        sub = [r for r in rows if r["traj_dir"] == d]
        n = len(sub)
        lines.append(f"{n:>6} {sum(r['novel'] for r in sub) / n:>8.4f} "
                     f"{sum(r['n_candidates'] == 0 for r in sub) / n:>10.4f} "
                     f"{sum(r['n_candidates'] for r in sub) / n:>10.1f}  {d}")
    report = "\n".join(lines)
    print(report)
    Path(args.output).write_text(report + "\n")


if __name__ == "__main__":
    main()
