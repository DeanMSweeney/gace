#!/usr/bin/env python3
"""Evaluate forge-generated structure sets for uniqueness and binding energy.

Usage:
    python scripts/eval_scripts/eval_process_strucs.py --traj_dirs ./gen_strucs
    python scripts/eval_scripts/eval_process_strucs.py --traj_dirs ./run_a ./run_b --relax --n_strucs 500
"""

import csv
import glob
import logging
import os
import pickle
import statistics
import time
from functools import partial
from multiprocessing import Pool, get_context
import pathlib

import ase.io
from ase import Atoms
from tqdm import tqdm

from gace.utils.builder import rebuild_slab_from_prim
from gace.utils.surface_matcher import SurfaceMatcher, canonical_repr
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition
from pymatgen.io.ase import AseAtomsAdaptor

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# File collection
# ---------------------------------------------------------------------------

def collect_structure_files(directories: str | list[str]) -> list[str]:
    """Return sorted .traj files across one or more directories."""
    if isinstance(directories, str):
        directories = [directories]

    files: list[str] = []
    for d in directories:
        found = sorted(str(p) for p in pathlib.Path(d).rglob("*.traj"))
        if not found:
            raise FileNotFoundError(f"No .traj files found in directory: {d}")
        log.info(f"Found {len(found)} .traj files in {d}")
        files.extend(found)

    log.info(f"Found {len(files)} .traj files across {len(directories)} directories")
    return files

# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------

def _load_full_atoms(path: str) -> tuple[str, "Atoms | None"]:
    """Worker: load full atoms (with adsorbate) and return (path, atoms)."""
    try:
        return path, ase.io.read(path)
    except Exception:
        return path, None


def load_atoms_parallel(files: list[str], num_workers: int) -> dict[str, "Atoms | None"]:
    """Load all structure files in parallel. Returns path → Atoms mapping."""
    log.info(f"Loading {len(files)} structures ({num_workers} workers)...")
    t0 = time.time()
    with Pool(processes=num_workers) as pool:
        pairs = list(tqdm(pool.imap(_load_full_atoms, files),
                          total=len(files), desc="Loading"))
    log.info(f"Loaded in {time.time() - t0:.1f}s")
    return dict(pairs)


def rebuild_slabs_parallel(atoms: list, num_workers: int) -> list:
    """Rebuild bare slabs from primitive cell + M in parallel; skips None entries."""
    atoms = [a for a in atoms if a is not None]
    log.info(f"Rebuilding {len(atoms)} slabs from primitive cell ({num_workers} workers)...")
    rebuild = partial(rebuild_slab_from_prim, vacuum=20.0)
    with Pool(processes=num_workers) as pool:
        return list(tqdm(pool.imap(rebuild, atoms, chunksize=8),
                         total=len(atoms), desc="Building"))


def _make_matcher(surface_matcher: bool) -> StructureMatcher:
    """SurfaceMatcher for canonicalized slabs, else plain StructureMatcher."""
    return SurfaceMatcher() if surface_matcher else StructureMatcher()


def _atoms_to_slab_structure(a: "Atoms | None", surface_matcher: bool = False):
    """Convert full Atoms to a slab-only Structure; None if None / empty / unconvertible.

    With surface_matcher, the slab is canonicalized (surface normal along +z).
    """
    if a is None:
        return None
    try:
        slab = a[a.get_tags() != 2]
        slab.center(vacuum=20, axis=2)
        if len(slab) == 0:
            return None
        if not surface_matcher:
            return AseAtomsAdaptor().get_structure(slab)
    except Exception:
        return None
    return canonical_repr(slab)


def slab_structures_parallel(atoms, surface_matcher: bool, num_workers: int) -> list:
    """_atoms_to_slab_structure over atoms in parallel; output aligns with input (None kept).

    Shows a "Canonicalizing" bar only when surface_matcher is set.
    """
    atoms = list(atoms)
    convert = partial(_atoms_to_slab_structure, surface_matcher=surface_matcher)
    with Pool(processes=num_workers) as pool:
        return list(tqdm(pool.imap(convert, atoms, chunksize=8), total=len(atoms),
                         desc="Canonicalizing", disable=not surface_matcher))


def _atoms_to_slab_structures(atoms, surface_matcher: bool, num_workers: int) -> list:
    """Convert full Atoms to slab-only pymatgen Structures in parallel.

    Strips adsorbate atoms (tags == 2); skips None / empty / unconvertible slabs.
    """
    structures = slab_structures_parallel(atoms, surface_matcher=surface_matcher,
                                          num_workers=num_workers)
    return [s for s in structures if s is not None]


def compute_uniqueness(atoms: list, paths: list[str], surface_matcher: bool = False,
                       num_workers: int = 8) -> tuple[dict, list[dict]]:
    """Batch structural uniqueness over a list of Atoms.

    Strips adsorbate (tags == 2), groups slabs via StructureMatcher (SurfaceMatcher on
    canonicalized slabs with surface_matcher). Returns a uniqueness ratio dict
    e.g. {'uniqueness (100)': 0.85} and one row per slab with its group id,
    representative (first member) and group size.
    """
    structures = slab_structures_parallel(atoms, surface_matcher=surface_matcher,
                                          num_workers=num_workers)
    path_of = {id(s): p for p, s in zip(paths, structures, strict=True) if s is not None}
    structures = [s for s in structures if s is not None]
    log.info(f"Grouping {len(structures)} slabs (single process)...")
    groups = _make_matcher(surface_matcher=surface_matcher).group_structures(structures)
    rows = [{"path": path_of[id(s)], "group_id": gid, "representative": path_of[id(group[0])],
             "group_size": len(group)}
            for gid, group in enumerate(groups) for s in group]
    uniqueness = len(groups) / len(structures) if structures else 0.0
    return {f"uniqueness ({len(structures)})": uniqueness}, rows


def write_uniqueness_csv(rows: list[dict], output_path: str) -> None:
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "group_id", "representative", "group_size"])
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"Per-file uniqueness groups written to {output_path}")


def _frac(comp) -> dict:
    """Element symbol -> atomic fraction for a pymatgen Composition."""
    return {el.symbol: x for el, x in comp.fractional_composition.items()}


def _comps_match(a: dict, b: dict, tol: float) -> bool:
    """True if a and b have the same element set and every element fraction is within tol."""
    if a.keys() != b.keys():
        return False
    return all(abs(a[k] - b[k]) <= tol for k in a)


def _unique_fracs(structures: list) -> dict:
    """Reduced formula -> fractional composition, one entry per distinct reduced formula."""
    return {s.composition.reduced_formula: _frac(s.composition) for s in structures}


def compute_composition_uniqueness(atoms: list, composition_tol: float,
                                   num_workers: int = 8) -> dict:
    """Fraction of distinct slab compositions among generated slabs.

    Composition-only counterpart to compute_uniqueness; adsorbate (tags == 2) stripped.
    Two slabs share a composition if they contain the same elements and every element
    fraction agrees within composition_tol (e.g. FeRh3 and Fe10Rh27 match at 0.03).
    Distinct reduced formulas are grouped greedily: each joins the first group whose
    representative is within tolerance, otherwise it starts a new group. The tolerance
    is not transitive, so the group count can shift slightly with input order.
    Returns e.g. {'composition_uniqueness (500, tol=0.03)': 0.07}.
    """
    structures = _atoms_to_slab_structures(atoms, surface_matcher=False,
                                           num_workers=num_workers)
    if not structures:
        return {f"composition_uniqueness (0, tol={composition_tol})": 0.0}
    reps: list[dict] = []
    for frac in _unique_fracs(structures).values():
        if not any(_comps_match(frac, r, composition_tol) for r in reps):
            reps.append(frac)
    return {f"composition_uniqueness ({len(structures)}, tol={composition_tol})":
            len(reps) / len(structures)}


# Per-worker globals, populated once per process by _init_novelty_worker so the
# (large) reference set is shipped to each worker once rather than per task.
_NOVELTY_REF_STRUCTURES: list | None = None
_NOVELTY_MATCHER: "StructureMatcher | None" = None


def _init_novelty_worker(ref_structures: list, surface_matcher: bool) -> None:
    global _NOVELTY_REF_STRUCTURES, _NOVELTY_MATCHER
    _NOVELTY_REF_STRUCTURES = ref_structures
    _NOVELTY_MATCHER = _make_matcher(surface_matcher=surface_matcher)


def _is_novel(struc) -> bool:
    """True if struc matches no reference slab."""
    return not any(_NOVELTY_MATCHER.fit(ref, struc) for ref in _NOVELTY_REF_STRUCTURES)


def compute_novelty(atoms: list, paths: list[str], reference_atoms: list,
                    composition_tol: float,
                    num_workers: int = 8,
                    surface_matcher: bool = False) -> tuple[dict, list[dict]]:
    """Fraction of generated slabs absent from a reference set (e.g. OC20).

    A generated slab is novel if it matches no reference slab under
    StructureMatcher (SurfaceMatcher with surface_matcher). Each slab is compared independently against the fixed
    reference, so this measures pure novelty (no inter-generated dedup).
    Generated slabs are checked in parallel across num_workers processes.
    paths must align with atoms; unconvertible slabs are dropped from both outputs.
    Returns ({'novelty (100)': 0.42}, per-file rows of path / formula / novel / composition_novel).
    """
    if len(atoms) != len(paths):
        raise ValueError(f"atoms ({len(atoms)}) and paths ({len(paths)}) are misaligned")
    converted = slab_structures_parallel(atoms, surface_matcher=surface_matcher,
                                         num_workers=num_workers)
    pairs = [(p, s) for p, s in zip(paths, converted) if s is not None]
    gen_structures = [s for _, s in pairs]
    ref_structures = _atoms_to_slab_structures(reference_atoms,
                                               surface_matcher=surface_matcher,
                                               num_workers=num_workers)
    log.info(f"Novelty: {len(gen_structures)} generated vs {len(ref_structures)} reference slabs "
             f"({num_workers} workers)")

    if not gen_structures:
        return {"novelty (0)": 0.0}, []

    workers = max(1, min(num_workers, len(gen_structures)))
    with Pool(workers, initializer=_init_novelty_worker,
              initargs=(ref_structures, surface_matcher)) as pool:
        flags = list(tqdm(pool.imap(_is_novel, gen_structures, chunksize=8),
                          total=len(gen_structures), desc="Matching"))

    ref_fracs = list(_unique_fracs(ref_structures).values())
    rows = []
    for (path, s), novel in zip(pairs, flags):
        frac = _frac(s.composition)
        rows.append({"path": path, "formula": s.composition.reduced_formula, "novel": novel,
                     "composition_novel": not any(_comps_match(frac, r, composition_tol)
                                                  for r in ref_fracs)})

    n_novel = sum(flags)
    return {f"novelty ({len(gen_structures)})": n_novel / len(gen_structures)}, rows


def write_novelty_csv(rows: list[dict], output_path: str) -> None:
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"Per-file novelty written to {output_path}")


def compute_composition_novelty(atoms: list, reference_atoms: list, composition_tol: float,
                                num_workers: int = 8) -> dict:
    """Fraction of generated slabs whose chemical formula is absent from the reference.

    Purely composition-based: ignores geometry, lattice, and vacuum entirely, so it
    is unaffected by the slab/vacuum limitations of StructureMatcher. Adsorbate atoms
    (tags == 2) are stripped first, consistent with compute_novelty, so this compares
    catalyst slab compositions only. A generated slab is composition-novel if no
    reference slab has the same element set with every element fraction within
    composition_tol (so Pd2Cu == CuPd2 == Cu2Pd4, and FeRh3 ~ Fe10Rh27 at 0.03).

    Returns e.g. {'composition_novelty (500, tol=0.03)': 0.12, 'unique_gen_formulas': 37,
                  'ref_formulas': 210}.
    """
    gen_structures = _atoms_to_slab_structures(atoms, surface_matcher=False,
                                               num_workers=num_workers)
    ref_structures = _atoms_to_slab_structures(reference_atoms, surface_matcher=False,
                                               num_workers=num_workers)
    if not gen_structures:
        return {f"composition_novelty (0, tol={composition_tol})": 0.0}

    ref_fracs = _unique_fracs(ref_structures)
    gen_formulas = [s.composition.reduced_formula for s in gen_structures]
    gen_fracs = _unique_fracs(gen_structures)
    # Novelty is decided per distinct formula, then counted over all generated slabs.
    novel_formula = {f: not any(_comps_match(fr, r, composition_tol) for r in ref_fracs.values())
                     for f, fr in gen_fracs.items()}
    n_novel = sum(novel_formula[f] for f in gen_formulas)
    log.info(f"Composition novelty (tol={composition_tol}): {len(set(gen_formulas))} unique "
             f"generated formulas, {len(ref_fracs)} reference formulas, "
             f"{n_novel} with no reference match")
    return {
        f"composition_novelty ({len(gen_formulas)}, tol={composition_tol})": n_novel / len(gen_formulas),
        "unique_gen_formulas": len(set(gen_formulas)),
        "ref_formulas": len(ref_fracs),
    }


# --composition_prefilter path. Set before the fork pools start; workers inherit them.
_PREFILTER_SURFACE_MATCHER = True
_PREFILTER_MATCHER: "StructureMatcher | None" = None
_PREFILTER_REFS: dict = {}


def _slab_frac(atoms) -> dict:
    """Atomic fractions of the slab atoms (tags != 2)."""
    slab = atoms[atoms.get_tags() != 2]
    return _frac(Composition(slab.get_chemical_formula()))


def _reduced_slab(atoms):
    """Slab only, centered, canonicalized (surface_matcher), reduced once so fit() can skip reduction."""
    slab = atoms[atoms.get_tags() != 2]
    slab.center(vacuum=20.0, axis=2)
    s = canonical_repr(slab) if _PREFILTER_SURFACE_MATCHER else AseAtomsAdaptor().get_structure(slab)
    return StructureMatcher._get_reduced_structure(s, primitive_cell=True, niggli=True)


def _ref_comp_entry(path: str) -> tuple[str, dict]:
    return path, _slab_frac(ase.io.read(path))


def _ref_reduced(item: tuple[int, str]):
    i, path = item
    return i, _reduced_slab(ase.io.read(path))


def _first_match(job):
    """(gen index, structure, candidate ids) -> (gen index, matched ref id or None, n checked)."""
    g, structure, cands = job
    for n, i in enumerate(cands, start=1):
        if _PREFILTER_MATCHER.fit(_PREFILTER_REFS[i], structure, skip_structure_reduction=True):
            return g, i, n
    return g, None, len(cands)


def compute_novelty_prefiltered(atoms: list, paths: list[str], reference_dirs: list[str],
                                composition_tol: float, surface_matcher: bool, num_workers: int,
                                ref_cache: pathlib.Path | None = None,
                                stored_atoms: list | None = None) -> tuple[dict, dict, list[dict]]:
    """Structural and composition novelty against a large reference set (e.g. all OC20 surfaces).

    A generated slab's candidates are the reference slabs with the same element set and every
    fraction within composition_tol; a slab with none is composition-novel. Candidates are tried
    closest composition first, stopping at the first structural match, and only candidate
    references are built. Compositions come from the slab atoms (tags != 2) on both sides.
    stored_atoms, aligned with atoms, are the structures before rebuild_from_prim; their slab
    composition must equal the rebuilt one.
    ref_cache: pickle of reference compositions, loaded if it exists, written otherwise.
    Returns (novelty dict, composition-novelty dict, per-file rows).
    """
    global _PREFILTER_SURFACE_MATCHER, _PREFILTER_MATCHER
    if len(atoms) != len(paths):
        raise ValueError(f"atoms ({len(atoms)}) and paths ({len(paths)}) are misaligned")
    _PREFILTER_SURFACE_MATCHER = surface_matcher
    _PREFILTER_MATCHER = _make_matcher(surface_matcher=surface_matcher)
    _PREFILTER_REFS.clear()
    ctx = get_context("fork")

    fracs = [_slab_frac(a) for a in atoms]
    if stored_atoms is not None:
        for path, a, frac in zip(paths, stored_atoms, fracs, strict=True):
            stored = _slab_frac(a)
            if not _comps_match(stored, frac, 1e-6):
                raise ValueError(f"{path}: stored slab {stored} != rebuilt slab {frac}")

    with ctx.Pool(num_workers) as pool:
        gen_structures = list(tqdm(pool.imap(_reduced_slab, atoms, chunksize=8),
                                   total=len(atoms), desc="Generated slabs"))
        if ref_cache is not None and ref_cache.exists():
            with open(ref_cache, "rb") as f:
                refs = pickle.load(f)
        else:
            ref_files = collect_structure_files(reference_dirs)
            refs = list(tqdm(pool.imap(_ref_comp_entry, ref_files, chunksize=64),
                             total=len(ref_files), desc="Reference compositions"))
            if ref_cache is not None:
                with open(ref_cache, "wb") as f:
                    pickle.dump(refs, f)
    log.info(f"Novelty (prefiltered): {len(atoms)} generated vs {len(refs)} reference slabs")

    buckets = {}
    for i, (_, frac) in enumerate(refs):
        buckets.setdefault(frozenset(frac), []).append(i)
    cands = []
    for frac in fracs:
        hits = [i for i in buckets.get(frozenset(frac), []) if _comps_match(frac, refs[i][1], composition_tol)]
        hits.sort(key=lambda i: max(abs(frac[k] - refs[i][1][k]) for k in frac))
        cands.append(hits)
    needed = sorted({i for c in cands for i in c})
    log.info(f"{sum(map(len, cands))} candidate pairs, {len(needed)} reference slabs to build")

    with ctx.Pool(num_workers) as pool:
        for i, s in tqdm(pool.imap_unordered(_ref_reduced, [(i, refs[i][0]) for i in needed], chunksize=8),
                         total=len(needed), desc="Reference structures"):
            _PREFILTER_REFS[i] = s

    jobs = [(g, gen_structures[g], cands[g]) for g in range(len(atoms)) if cands[g]]
    results = {g: (None, 0) for g in range(len(atoms))}
    with ctx.Pool(num_workers) as pool:
        for g, hit, n in tqdm(pool.imap_unordered(_first_match, jobs), total=len(jobs), desc="Matching"):
            results[g] = (hit, n)

    rows = []
    for g, (path, s) in enumerate(zip(paths, gen_structures)):
        hit, n_checked = results[g]
        rows.append({"path": path, "formula": s.composition.reduced_formula, "novel": hit is None,
                     "composition_novel": not cands[g], "n_candidates": len(cands[g]),
                     "n_checked": n_checked, "matched_ref": "" if hit is None else refs[hit][0]})
    n = len(rows)
    novelty = {f"novelty ({n})": sum(r["novel"] for r in rows) / n}
    composition_novelty = {
        f"composition_novelty ({n}, tol={composition_tol})": sum(r["composition_novel"] for r in rows) / n,
        "ref_slabs": len(refs),
    }
    return novelty, composition_novelty, rows


# ---------------------------------------------------------------------------
# Summarise sanitisation + relaxation results
# ---------------------------------------------------------------------------

# Reported in this order; each is a per-stage flag written by CatalystForge.
# A value of None means the check did not run for that structure (its stage was
# disabled, or an earlier check already failed), so it is excluded from both the
# numerator and the denominator — rates are conditional on the check running.
_CHECK_KEYS = ["is_valid", "is_valid_base", "is_unique", "is_relaxed", "is_energy_stable", "passed_all_checks"]


def summarize_results(rows: list[dict]) -> dict:
    checks = {}
    for key in _CHECK_KEYS:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if vals:
            checks[key] = {"n": len(vals), "rate": sum(bool(v) for v in vals) / len(vals)}

    diffs = [float(r["binding_E_diff"]) for r in rows if r.get("binding_E_diff")]
    energy_stats = {}
    if diffs:
        threshold_multipliers = [1, 2, 3, 5, 10]
        within_pct = {}
        for m in threshold_multipliers:
            key = f"within_{m}T"
            flagged = [r[key] for r in rows if r.get(key) is not None]
            within_pct[key] = sum(flagged) / len(flagged) if flagged else 0.0
        energy_stats = {
            "n_relaxed": len(diffs),
            "n_total":   len(rows),
            "mean":      statistics.mean(diffs),
            "median":    statistics.median(diffs),
            "std":       statistics.stdev(diffs) if len(diffs) > 1 else 0.0,
            "min":       min(diffs),
            "max":       max(diffs),
            **within_pct,
        }

    return {"checks": checks, "energy_stats": energy_stats}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def format_report(
    directories: list[str],
    uniqueness: dict | None,
    sanitisation: dict | None,
    n_strucs: int | None,
    seed: int | None,
    novelty: dict | None = None,
    composition_novelty: dict | None = None,
    composition_uniqueness: dict | None = None,
) -> str:
    from datetime import datetime
    lines = [
        "=" * 50,
        "GACE Evaluation Report",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Directories : {', '.join(directories)}",
        "=" * 50,
    ]
    if uniqueness is not None:
        lines += ["", "Uniqueness"]
        for key, val in uniqueness.items():
            lines.append(f"  {key} : {val:.4f}")

    if composition_uniqueness is not None:
        lines += ["", "Composition uniqueness"]
        for key, val in composition_uniqueness.items():
            lines.append(f"  {key} : {val:.4f}")

    if novelty is not None:
        lines += ["", "Novelty"]
        for key, val in novelty.items():
            lines.append(f"  {key} : {val:.4f}")

    if composition_novelty is not None:
        lines += ["", "Composition novelty"]
        for key, val in composition_novelty.items():
            lines.append(f"  {key} : {val:.4f}" if isinstance(val, float) else f"  {key} : {val}")

    if sanitisation is not None:
        checks = sanitisation["checks"]
        energy_stats = sanitisation["energy_stats"]

        lines += ["", f"Structure checks  (n={n_strucs}, seed={seed})"]
        if checks:
            width = max(len(k) for k in checks)
            for key, stat in checks.items():
                lines.append(f"  {key:<{width}} : {stat['rate']:.4f}   (n={stat['n']})")

        if energy_stats:
            lines += [
                "",
                f"  Binding Energy  ({energy_stats['n_relaxed']} / {energy_stats['n_total']} relaxed)",
                f"  Mean ΔE   : {energy_stats['mean']:.4f} eV",
                f"  Median ΔE : {energy_stats['median']:.4f} eV",
                f"  Std ΔE    : {energy_stats['std']:.4f} eV",
                f"  Min ΔE    : {energy_stats['min']:.4f} eV",
                f"  Max ΔE    : {energy_stats['max']:.4f} eV",
                "",
                "  Within threshold (T=0.10 eV)",
                f"  ≤ 1×T (0.10 eV) : {energy_stats['within_1T']:.2%}",
                f"  ≤ 2×T (0.20 eV) : {energy_stats['within_2T']:.2%}",
                f"  ≤ 3×T (0.30 eV) : {energy_stats['within_3T']:.2%}",
                f"  ≤ 5×T (0.50 eV) : {energy_stats['within_5T']:.2%}",
                f"  ≤10×T (1.00 eV) : {energy_stats['within_10T']:.2%}",
            ]

    lines += ["", "=" * 50]
    return "\n".join(lines)


def write_report(report: str, output_path: str) -> None:
    print(report)
    with open(output_path, "w") as f:
        f.write(report + "\n")
    log.info(f"Report written to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Evaluate forge-generated structures.")
    p.add_argument("--traj_dirs", nargs="+", help="One or more directories of generated structure files")
    p.add_argument("--eval_uniqueness", default=False, action="store_true", help="Run structural uniqueness check")
    p.add_argument("--eval_novelty_against", nargs="+", default=None, help="One or more directories of reference structures (e.g. OC20); reports fraction of generated slabs absent from them")
    p.add_argument("--composition_tol", type=float, default=0.05, help="Max per-element atomic-fraction difference for two slabs (same element set) to count as the same composition, used by composition uniqueness and novelty")
    p.add_argument("--rebuild_from_prim", default=True, action=argparse.BooleanOptionalAction, help="For uniqueness/novelty, rebuild generated slabs from atoms.info's primitive cell and M instead of using stored positions (--no-rebuild_from_prim to use stored positions)")
    p.add_argument("--composition_prefilter", default=False, action="store_true", help="For novelty, match each generated slab only against reference slabs within --composition_tol (closest first, stop at first match). Needed for large references such as all OC20 surfaces")
    p.add_argument("--ref_cache", type=pathlib.Path, default=None, help="With --composition_prefilter, pickle of reference compositions; loaded if it exists, written otherwise")
    p.add_argument("--surface_matcher", default=True, action=argparse.BooleanOptionalAction, help="For uniqueness/novelty, canonicalize slabs (surface normal along +z) and match with SurfaceMatcher instead of StructureMatcher (--no-surface_matcher for plain StructureMatcher)")
    p.add_argument("--sanitize", default=False, action="store_true", help="Run sanitisation checks")
    p.add_argument("--dedupe", default=False, action="store_true", help="Mark duplicate structures (records is_unique). With --sanitize, only valid structures are deduped; without it, every built structure is.")
    p.add_argument("--relax", default=False, action="store_true", help="Relax structures with the MLFF and report binding energies")
    p.add_argument("--n_strucs", type=int, default=None, help="Number of structures to process (default: all)")
    p.add_argument("--mlff_checkpoint", default="uma-s-1p1", help="UMA model name")
    p.add_argument("--uma_task", default="oc20", help="UMA task head")
    p.add_argument("--relax_workers", type=int, default=32, help="Concurrent relaxations sharing one UMA batcher")
    p.add_argument("--energy_cutoff", type=float, default=10.0, help="Max binding energy (eV) for is_energy_stable; relaxed structures above it are not written")
    p.add_argument("--fmax", type=float, default=0.05, help="Force convergence criterion (eV/Å)")
    p.add_argument("--steps", type=int, default=200, help="Max optimizer steps")
    p.add_argument("--catalyst_dist_cutoff", type=float, default=0.75, help="Catalyst inter-atom distance cutoff (fraction of covalent radii sum)")
    p.add_argument("--cpu", action="store_true", help="Force CPU for MLFF")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8, help="Parallel workers for structure loading")
    p.add_argument("--relaxed_strucs", default="./relaxed_strucs", help="Output directory for relaxed structures")
    p.add_argument("--sanitized_strucs", default="./sanitized_strucs", help="Output directory for sanitized structures")
    p.add_argument("--output", default="./eval_report.txt", help="Path for output report")
    p.add_argument("--uniqueness_csv", default="./uniqueness.csv", help="Per-file uniqueness groups CSV (written with --eval_uniqueness)")
    p.add_argument("--novelty_csv", default="./novelty.csv", help="Per-file novelty CSV (written with --eval_novelty_against)")
    return p.parse_args()


def main(**kwargs):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    for k, v in kwargs.items():
        setattr(args, k, v)

    files = collect_structure_files(args.traj_dirs)
    preloaded = load_atoms_parallel(files, args.num_workers)
    # Drop failed loads here so gen_paths stays aligned with gen_atoms through the rebuild.
    gen_paths = [p for p, a in preloaded.items() if a is not None]
    gen_atoms = [preloaded[p] for p in gen_paths]
    # Only the generated set is rebuilt; reference structures and sanitize/relax use stored positions.
    if args.rebuild_from_prim:
        gen_atoms = rebuild_slabs_parallel(gen_atoms, args.num_workers)

    # Uniqueness and novelty are pure post-processing passes over the loaded set.
    uniqueness = None
    if args.eval_uniqueness:
        uniqueness, uniqueness_rows = compute_uniqueness(gen_atoms, paths=gen_paths,
                                                         surface_matcher=args.surface_matcher,
                                                         num_workers=args.num_workers)
        write_uniqueness_csv(rows=uniqueness_rows, output_path=args.uniqueness_csv)
    composition_uniqueness = compute_composition_uniqueness(gen_atoms, composition_tol=args.composition_tol,
                                                            num_workers=args.num_workers) \
        if args.eval_uniqueness else None

    novelty = None
    composition_novelty = None
    if args.eval_novelty_against and args.composition_prefilter:
        novelty, composition_novelty, novelty_rows = compute_novelty_prefiltered(
            gen_atoms, paths=gen_paths, reference_dirs=args.eval_novelty_against,
            composition_tol=args.composition_tol, surface_matcher=args.surface_matcher,
            num_workers=args.num_workers, ref_cache=args.ref_cache,
            stored_atoms=[preloaded[p] for p in gen_paths] if args.rebuild_from_prim else None)
        write_novelty_csv(rows=novelty_rows, output_path=args.novelty_csv)
    elif args.eval_novelty_against:
        ref_files = collect_structure_files(args.eval_novelty_against)
        ref_atoms = list(load_atoms_parallel(ref_files, args.num_workers).values())
        novelty, novelty_rows = compute_novelty(gen_atoms, paths=gen_paths, reference_atoms=ref_atoms,
                                                composition_tol=args.composition_tol,
                                                num_workers=args.num_workers,
                                                surface_matcher=args.surface_matcher)
        write_novelty_csv(rows=novelty_rows, output_path=args.novelty_csv)
        composition_novelty = compute_composition_novelty(gen_atoms, reference_atoms=ref_atoms,
                                                          composition_tol=args.composition_tol,
                                                          num_workers=args.num_workers)

    sanitisation = None
    if args.sanitize or args.relax or args.dedupe:
        from gace.utils.forge import CatalystForge

        uma_batcher = None
        if args.relax:
            from gace.utils.relaxation import make_uma_batcher
            log.info(f"Loading UMA: {args.mlff_checkpoint}/{args.uma_task}")
            uma_batcher = make_uma_batcher(
                uma_model=args.mlff_checkpoint,
                device="cpu" if args.cpu else "cuda",
                max_workers=args.relax_workers,
            )

        cf = CatalystForge(
            batch_idx=0,
            uma_batcher=uma_batcher,
            uma_model=args.mlff_checkpoint,
            uma_task=args.uma_task,
            catalyst_dist_cutoff=args.catalyst_dist_cutoff,
            sanitize_otf=args.sanitize,
            dedupe_otf=args.dedupe,
            relax_otf=args.relax,
            energy_cutoff=args.energy_cutoff,
            fmax=args.fmax,
            steps=args.steps,
            generated_strucs=None,  # only read on the opt_graph (OTF) path
            relaxed_strucs=args.relaxed_strucs,
            sanitized_strucs=args.sanitized_strucs,
            preloaded_atoms=preloaded,
            n_strucs=args.n_strucs,
            seed=args.seed,
        )
        rows = cf.fire()
        if uma_batcher is not None:
            uma_batcher.shutdown()
        sanitisation = summarize_results(rows)

    report = format_report(
        directories=args.traj_dirs,
        novelty=novelty,
        composition_novelty=composition_novelty,
        uniqueness=uniqueness,
        composition_uniqueness=composition_uniqueness,
        sanitisation=sanitisation,
        n_strucs=args.n_strucs if (args.sanitize or args.relax or args.dedupe) else None,
        seed=args.seed if (args.sanitize or args.relax or args.dedupe) else None,
    )
    write_report(report, args.output)


if __name__ == "__main__":
    main()
