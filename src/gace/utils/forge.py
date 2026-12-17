import csv
import logging
import os
import random
import time
import numpy as np
import torch
import ase.io
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from tqdm import tqdm

from gace.utils.builder import build_slab_adsorbate, lattice_params_to_matrix
from gace.utils.relaxation import relax_adslab_uma

_CSV_DECIMALS = 6
_FMT = f".{_CSV_DECIMALS}f"
_BINDING_E_THRESHOLD = 0.10  # eV
_THRESHOLD_MULTIPLIERS = [1, 2, 3, 5, 10]

# Per-stage check flags, each owned by exactly one stage:
#   is_built                      <- build_from_factorized_repr()
#   is_valid / is_valid_base      <- sanitize()
#   is_unique                     <- purge_duplicates_otf()
#   is_relaxed / is_energy_stable <- relax()
# A check that did not run records None (blank in the CSV, skipped by logging),
# which keeps reported rates conditional on the check having run.
_CHECK_KEYS = ("is_built", "is_valid", "is_valid_base", "is_unique", "is_relaxed", "is_energy_stable")

# is_valid_base is a looser diagnostic variant of is_valid and is deliberately
# excluded from the aggregate.
_AGGREGATE_KEYS = ("is_built", "is_valid", "is_unique", "is_relaxed", "is_energy_stable")

# The individual sanitisation criteria behind is_valid / is_valid_base. These are
# recorded per structure in the CSV row only — sanitize() returns them and never
# writes them to atoms.info, which carries just the summary flags above.
_CRITERIA_KEYS = (
    "vol_ok",
    "cat_dist_ok",
    "cat_dist_ok_naive",
    "cat_atom_types_ok",
    "ads_dist_ok",
    "cat_ads_dist_ok",
)

# UMA relaxation details, recorded per structure in the CSV row and on atoms.info.
# Energies are set only when both the adslab and the slab converged.
_UMA_ENERGY_KEYS = ("E_adslab_relaxed", "E_slab_relaxed", "E_adsorbate_ref")
_UMA_CONVERGENCE_KEYS = ("is_adslab_converged", "is_slab_converged", "steps_adslab", "steps_slab")


def _passed_all_checks(checks: dict) -> bool:
    """True when every check that actually ran passed. None = check not run."""
    return all(checks[k] for k in _AGGREGATE_KEYS if checks.get(k) is not None)


def _csv_fmt(v) -> str:
    if isinstance(v, float):
        return format(v, _FMT)
    return str(v) if v is not None else ""


def _threshold_flags(diff: float | None) -> dict:
    """Return within_NT booleans for each multiplier of _BINDING_E_THRESHOLD."""
    if diff is None:
        return {f"within_{m}T": None for m in _THRESHOLD_MULTIPLIERS}
    return {f"within_{m}T": float(diff <= m * _BINDING_E_THRESHOLD) for m in _THRESHOLD_MULTIPLIERS}


_THRESHOLD_SUBDIRS = {1: "1_threshold", 2: "2_threshold", 3: "3_threshold", 5: "5_threshold", 10: "10_threshold"}


def _threshold_subdir(diff: float | None) -> str:
    """Return the tightest threshold subdirectory name, or 'inf_threshold' if outside all."""
    if diff is not None:
        for m in _THRESHOLD_MULTIPLIERS:
            if diff <= m * _BINDING_E_THRESHOLD:
                return _THRESHOLD_SUBDIRS[m]
    return "inf_threshold"

class CatalystForge:
    """Build, sanitize, relax, and write generated catalyst structures.

    Two modes controlled by what is provided at construction:
        OTF        — opt_graph is set; builds structures from model output batch.
        Preloaded  — preloaded_atoms is set; dict[path, Atoms] supplied by caller.

    Usage (OTF):
        cf = CatalystForge(opt_graph=opt_graph, binding_energies=..., batch_idx=..., ...)
        metrics = cf.fire()

    Usage (post-processing):
        preloaded = load_atoms_parallel(files, num_workers)
        cf = CatalystForge(preloaded_atoms=preloaded, gen_POS="./gen_strucs", ...)
        rows = cf.fire()
    """

    def __init__(
        self,
        batch_idx: int,
        uma_batcher,
        catalyst_dist_cutoff: float,
        generated_strucs: str | None,
        relaxed_strucs: str | None,
        sanitized_strucs: str | None,
        opt_graph=None,
        binding_energies: list[float] | None = None,
        preloaded_atoms: dict[str, "Atoms | None"] | None = None,
        file_ext: str = ".vasp",
        energy_cutoff: float = 10.0,
        sanitize_otf: bool = True,
        relax_otf: bool = False,
        dedupe_otf: bool = False,
        gen_slabs_memory: list | None = None,
        n_strucs: int | None = None,
        seed: int = 42,
        fmax: float = 0.05,
        steps: int = 200,
        uma_model: str = "uma-s-1p1",
        uma_task: str = "oc20",
    ):
        self.opt_graph = opt_graph
        self.preloaded_atoms = preloaded_atoms
        self.binding_energies = binding_energies
        self.batch_idx = batch_idx
        # InferenceBatcher from make_uma_batcher (None when relax_otf is off)
        self.uma_batcher = uma_batcher
        self.uma_model = uma_model
        self.uma_task = uma_task
        self.relax_otf = relax_otf
        self.catalyst_dist_cutoff = catalyst_dist_cutoff
        self.generated_strucs = generated_strucs
        self.relaxed_strucs = relaxed_strucs
        self.sanitized_strucs = sanitized_strucs
        self.file_ext = file_ext
        self.energy_cutoff = energy_cutoff
        self.sanitize_otf = sanitize_otf
        self.n_strucs = n_strucs
        self.seed = seed
        self.fmax = fmax
        self.steps = steps
        self.dedupe_otf = dedupe_otf

        self._all_atoms: list[Atoms | None] = []
        # Running record of seen slabs for OTF dedup. Accept a shared list so the
        # caller can persist it across batches; otherwise keep a local record.
        self.gen_slabs_memory: list = gen_slabs_memory if gen_slabs_memory is not None else []
        # Count of valid structures passed to the OTF dedup check (the denominator
        # for uniqueness; excludes structures that failed to build or sanitize).
        self.num_slabs_checked: int = 0

    def _construct_atoms_objects(self) -> list["Atoms | None"]:
        prim_batch = self.opt_graph.batch[self.opt_graph.tags == 1]
        ads_batch  = self.opt_graph.batch[self.opt_graph.tags == 2]
        num_graphs = int(self.opt_graph.batch.max().item()) + 1
        items = []
        for b in range(num_graphs):
            atoms = self.build_from_factorized_repr(b, prim_batch, ads_batch)
            if atoms is not None:
                atoms.info["fname"]             = f"{self.batch_idx}_{b}{self.file_ext}"
                atoms.info["target_binding_E"]  = self.binding_energies[b]
                sid                             = getattr(self.opt_graph, "sid", None)
                atoms.info["sid"]               = sid[b].item() if sid is not None else ""
            items.append(atoms)
        return items

    def _list_atoms_objects(self) -> list["Atoms | None"]:
        files = sorted(self.preloaded_atoms.keys())
        n = len(files) if self.n_strucs is None else min(self.n_strucs, len(files))
        sample = sorted(random.Random(self.seed).sample(files, n))
        logging.info(f"Processing {len(sample)} structures (preloaded, seed={self.seed})")
        return [self.preloaded_atoms.get(path) for path in sample]

    def build_from_factorized_repr(self, b: int, prim_batch, ads_batch) -> Atoms | None:
        try:
            lengths  = self.opt_graph.lengths_generated[b]
            angles   = self.opt_graph.angles_generated[b]
            M        = self.opt_graph.M_generated[b]
            cell     = lattice_params_to_matrix(lengths.unsqueeze(0), angles.unsqueeze(0)).squeeze(0)
            prim_pos = self.opt_graph.pos_generated[prim_batch == b] @ cell
            ads_pos  = self.opt_graph.ads_pos_generated[ads_batch == b]
            atoms = build_slab_adsorbate(
                prim_pos=prim_pos,
                lattice_params=torch.cat([lengths, angles]),
                transformation_matrix=M,
                ads_pos=ads_pos,
                prim_atomic_numbers=self.opt_graph.atomic_numbers_generated[prim_batch == b],
                ads_atomic_numbers=self.opt_graph.ads_atomic_numbers[ads_batch == b] + 1,
                vacuum=15.0,
            )
            atoms.set_constraint(FixAtoms(atoms.get_tags() == 0))
            return atoms
        except Exception as e:
            logging.warning(f"[build] graph {b}: {e}")
            return None

    def sanitize(self, atoms: Atoms | None) -> dict:
        """Run the geometry/composition checks on one structure.

        Writes only the is_valid / is_valid_base summaries to atoms.info and
        returns the individual criteria (_CRITERIA_KEYS) for the CSV row, so the
        per-criterion breakdown lives in the CSV without bloating atoms.info.
        """
        if atoms is None:
            # Could not be built: it fails every criterion by construction.
            return dict.fromkeys(_CRITERIA_KEYS, False)

        try:
            vol_ok = float(atoms.get_volume()) >= 0.1

            tags = atoms.get_tags()
            cat_mask = tags != 2
            ads_mask = tags == 2

            cat_atoms = atoms[cat_mask]
            ads_idx = np.where(ads_mask)[0]
            cat_idx = np.where(cat_mask)[0]

            dists = atoms.get_all_distances(mic=True)
            np.fill_diagonal(dists, np.inf)

            ads_dists = dists[np.ix_(ads_idx, ads_idx)]
            ads_dist_ok = bool(ads_dists.min() >= 0.5)

            cat_dists = dists[np.ix_(cat_idx, cat_idx)]
            cat_atomic_numbers = cat_atoms.get_atomic_numbers()
            atomic_radii = covalent_radii[cat_atomic_numbers]
            sum_atomic_radii = atomic_radii[:, None] + atomic_radii[None, :]
            sum_atomic_radii[sum_atomic_radii == 0.0] = np.inf
            cat_dist_ok = bool((cat_dists >= self.catalyst_dist_cutoff * sum_atomic_radii).all())
            cat_dist_ok_naive = bool(cat_dists.min() >= 0.5)

            cat_oc20_atom_types = np.arange(22, 84)
            cat_atom_types = np.unique(cat_atomic_numbers)
            cat_atom_types_ok = bool(np.isin(cat_atom_types, cat_oc20_atom_types).any())

            cat_ads_dists = dists[cat_mask, :]
            cat_ads_dist_ok = bool(cat_ads_dists.min() >= 0.5)

        except Exception as e:
            vol_ok = False
            cat_dist_ok = False
            cat_dist_ok_naive = False
            cat_atom_types_ok = False
            ads_dist_ok = False
            cat_ads_dist_ok = False

        atoms.info["is_valid"]       = vol_ok and cat_dist_ok and ads_dist_ok and cat_ads_dist_ok and cat_atom_types_ok
        atoms.info["is_valid_base"]  = cat_dist_ok_naive and ads_dist_ok and cat_ads_dist_ok and vol_ok

        return {
            "vol_ok":            vol_ok,
            "cat_dist_ok":       cat_dist_ok,
            "cat_dist_ok_naive": cat_dist_ok_naive,
            "cat_atom_types_ok": cat_atom_types_ok,
            "ads_dist_ok":       ads_dist_ok,
            "cat_ads_dist_ok":   cat_ads_dist_ok,
        }

    def relax_batch(self, atoms_list: list[Atoms]) -> list[dict | None]:
        """Relax all structures concurrently; InferenceBatcher shares GPU batches across them.

        A structure whose relaxation raises gets None (logged), so one failure never
        fails the batch.
        """
        def relax_one(atoms: Atoms) -> dict | None:
            try:
                return relax_adslab_uma(
                    atoms=atoms,
                    predict_unit=self.uma_batcher.batch_predict_unit,
                    uma_model=self.uma_model,
                    uma_task=self.uma_task,
                    fmax=self.fmax,
                    steps=self.steps,
                )
            except Exception as e:
                logging.warning(f"[relax] {atoms.info.get('fname')}: {e}")
                return None

        if not atoms_list:
            return []
        return list(self.uma_batcher.executor.map(relax_one, atoms_list))

    def relax(self, atoms: Atoms, result: dict | None) -> Atoms | None:
        """Record a relax_adslab_uma result on atoms.info and return the structure to write.

        is_relaxed: the adslab and the slab both converged (False if relaxation raised).
        is_energy_stable: computed binding energy <= energy_cutoff (set only when relaxed).
        Energies are recorded only for relaxed structures; convergence flags and step
        counts whenever the relaxation finished. Only structures passing both flags are
        returned (and so written). Sole writer of these flags; it never touches is_valid.
        """
        if result is None:
            atoms.info["is_relaxed"] = False
            return None

        for k in _UMA_CONVERGENCE_KEYS:
            atoms.info[k] = result[k]
        atoms.info["is_relaxed"] = result["is_adslab_converged"] and result["is_slab_converged"]
        if not atoms.info["is_relaxed"]:
            return None

        computed_E = result["computed_binding_E"]
        for k in _UMA_ENERGY_KEYS:
            atoms.info[k] = result[k]
        atoms.info["computed_binding_E"] = computed_E
        atoms.info["is_energy_stable"] = computed_E <= self.energy_cutoff
        if not atoms.info["is_energy_stable"]:
            return None

        atoms_rlxd = result["adslab"]
        # Detach UMA: keep the final energy/forces for writing
        atoms_rlxd.calc = SinglePointCalculator(atoms_rlxd, energy=result["E_adslab_relaxed"],
                                                forces=atoms_rlxd.get_forces())
        atoms_rlxd.info["is_relaxed"] = True
        atoms_rlxd.info["is_energy_stable"] = True
        atoms_rlxd.info["computed_binding_E"] = computed_E
        target_E = atoms.info.get("target_binding_E")
        if target_E is not None:
            atoms_rlxd.info["binding_E_diff"] = abs(computed_E - target_E)
        return atoms_rlxd
    
    def purge_duplicates_otf(self, atoms) -> bool:
        """OTF duplicate check against the running record of seen slabs.

        Checks the slab (tags != 2) against self.gen_slabs_memory, appending it
        if unique. Returns True if unique (write), False if duplicate (skip).

        The vacuum-padded slab is reduced once up front (in-plane primitive;
        the vacuum keeps the facet/termination intact) and gen_slabs_memory
        stores the reduced form, so every fit() compares already-reduced cells
        (skip_structure_reduction=True) instead of re-reducing the supercell on
        each comparison. Reduction is the dominant cost of fit(), so caching it
        turns the per-comparison cost from O(supercell) to O(primitive).
        """
        self.num_slabs_checked += 1

        slab = atoms #[atoms.get_tags() != 2]
        slab.center(vacuum=15, axis=2)
        pymg_struc = AseAtomsAdaptor().get_structure(slab)
        
        # reduce the slab to its primitive cell 
        matcher = StructureMatcher()
        reduced_pymg_struc = matcher._get_reduced_structure(pymg_struc, matcher._primitive_cell, niggli=True)
        is_unique = True
        for seen_pymg_struc in self.gen_slabs_memory:
            if matcher.fit(seen_pymg_struc, reduced_pymg_struc, skip_structure_reduction=True): 
                is_unique = False
                break

        atoms.info["is_unique"] = is_unique
        if is_unique:
            self.gen_slabs_memory.append(reduced_pymg_struc)
        return is_unique

    def _check_struc(self, atoms: Atoms | None, fname: str | None) -> tuple[dict, dict]:
        """Pass 1: build/sanitize/dedupe checks on one structure (no relaxation).

        Writes the generated or sanitized file when relax_otf is off. Returns
        (checks, criteria); relaxation is filled in by pass 2 in fire().
        """
        checks: dict = dict.fromkeys(_CHECK_KEYS, None)
        criteria: dict = dict.fromkeys(_CRITERIA_KEYS, None)
        checks["is_built"] = atoms is not None

        if atoms is None:
            # Could not be built: it fails the geometry checks by construction.
            if self.sanitize_otf:
                checks["is_valid"] = checks["is_valid_base"] = False
                criteria = self.sanitize(atoms=None)
        else:
            if self.sanitize_otf:
                criteria = self.sanitize(atoms=atoms)
                checks["is_valid"]      = bool(atoms.info.get("is_valid"))
                checks["is_valid_base"] = bool(atoms.info.get("is_valid_base"))
            elif self.opt_graph:
                # No sanitisation: this is the first pass over freshly generated
                # structures, so write them out unfiltered.
                ase.io.write(os.path.join(self.generated_strucs, fname), atoms)

            # Only dedup structures that passed sanitisation, so poor builds never
            # enter the uniqueness memory or its denominator.
            if self.dedupe_otf and checks["is_valid"] is not False:
                checks["is_unique"] = self.purge_duplicates_otf(atoms=atoms)

            # With relax_otf, survivors are relaxed together in fire(); otherwise write them now.
            if not self.relax_otf and self.sanitize_otf and _passed_all_checks(checks):
                ase.io.write(os.path.join(self.sanitized_strucs, fname), atoms)

        return checks, criteria

    def _build_row(
        self,
        atoms: Atoms | None,
        fname: str | None,
        target_E: float | None,
        checks: dict,
        criteria: dict,
        atoms_rlxd: Atoms | None,
    ) -> dict:
        """Pass 2: write the relaxed structure (if any) and return the CSV row.

        The row carries the same keys in every mode (checks that did not run are
        None), so the CSV schema frozen by fire() is stable.
        """
        passed = _passed_all_checks(checks)

        if atoms_rlxd is not None:
            diff = atoms_rlxd.info.get("binding_E_diff")
            subdir = _threshold_subdir(diff)
            atoms_rlxd.info["threshold_subdir"] = subdir
            out_path = os.path.join(self.relaxed_strucs, subdir, fname)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            ase.io.write(out_path, atoms_rlxd)
        else:
            diff = None

        info = atoms.info if atoms is not None else {}
        return {
            "fname":              fname,
            "target_binding_E":   target_E,
            # Set by relax() for every converged structure, including those above energy_cutoff.
            "computed_binding_E": info.get("computed_binding_E"),
            "binding_E_diff":     diff,
            **_threshold_flags(diff),
            **{k: (float(checks[k]) if checks[k] is not None else None) for k in _CHECK_KEYS},
            "passed_all_checks":  float(passed),
            # Per-criterion breakdown behind is_valid / is_valid_base; CSV only.
            **{k: (float(criteria[k]) if criteria[k] is not None else None) for k in _CRITERIA_KEYS},
            # UMA relaxation details; None when not relaxed (energies only if converged).
            **{k: (float(v) if isinstance(v, bool) else v)
               for k in _UMA_ENERGY_KEYS + _UMA_CONVERGENCE_KEYS for v in [info.get(k)]},
        }

    def fire(self) -> list[dict]:
        """Process structures from opt_graph (OTF) or from preloaded files.

        Returns:
            List of metric/row dicts, one per structure.
        """
        if self.opt_graph is not None:
            items = self._construct_atoms_objects()
            if self.relax_otf: 
                os.makedirs(self.relaxed_strucs, exist_ok=True)
            else:
                os.makedirs(self.sanitized_strucs if self.sanitize_otf else self.generated_strucs, exist_ok=True)
        else:
            items = self._list_atoms_objects()
            os.makedirs(self.sanitized_strucs, exist_ok=True)

        csv_path = None
        write_header = False
        csv_dir, csv_name = None, None
        if self.relax_otf:
            csv_dir, csv_name = self.relaxed_strucs, "relaxed_strucs_data.csv"
        elif self.sanitize_otf:
            csv_dir, csv_name = self.sanitized_strucs, "sanitized_strucs_data.csv"

        if csv_dir is not None:
            os.makedirs(csv_dir, exist_ok=True)
            csv_path = os.path.join(csv_dir, csv_name)
            if self.opt_graph is not None and self.batch_idx == 0 and os.path.isfile(csv_path):
                os.remove(csv_path)
            write_header = not os.path.isfile(csv_path)

        atoms_dict_list: list[dict] = []
        csv_fieldnames: list[str] | None = None

        # Pass 1: checks per structure, in order (keeps OTF dedup memory/counts unchanged)
        checked = []
        for atoms in tqdm(items, desc="Checking", disable=self.opt_graph is not None):
            fname = atoms.info.get("fname") if atoms is not None else None
            checks, criteria = self._check_struc(atoms=atoms, fname=fname)
            checked.append((atoms, fname, checks, criteria))

        # Relax every survivor in one concurrent call
        to_relax = [i for i, (atoms, _, checks, _) in enumerate(checked)
                    if self.relax_otf and atoms is not None and _passed_all_checks(checks)]
        results = self.relax_batch([checked[i][0] for i in to_relax])
        relaxed = {}
        for i, result in zip(to_relax, results):
            atoms, _, checks, _ = checked[i]
            relaxed[i] = self.relax(atoms=atoms, result=result)
            checks["is_relaxed"] = atoms.info.get("is_relaxed")
            checks["is_energy_stable"] = atoms.info.get("is_energy_stable")

        # Pass 2: rows (and relaxed files) in the original order
        for i, (atoms, fname, checks, criteria) in enumerate(checked):
            target_E = atoms.info.get("target_binding_E") if atoms is not None else None
            atoms_dict = self._build_row(atoms=atoms, fname=fname, target_E=target_E, checks=checks,
                                         criteria=criteria, atoms_rlxd=relaxed.get(i))
            atoms_dict_list.append(atoms_dict)
            self._all_atoms.append(atoms)

            if csv_path is not None:
                if csv_fieldnames is None:
                    csv_fieldnames = list(atoms_dict.keys())
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=csv_fieldnames)
                    if write_header:
                        w.writeheader()
                        write_header = False
                    w.writerow({k: _csv_fmt(atoms_dict.get(k)) for k in csv_fieldnames})

        return atoms_dict_list
