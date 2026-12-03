#!/usr/bin/env python3
"""Relax every .traj in a directory with UMA and record convergence and adsorption energy.

Same recipe as the CatFlow relaxed_energies: UMA (fairchem v2), system and bare slab
relaxed separately, and the adsorption energy computed the OC20 way so it is directly
comparable to the target_binding_E stored in atoms.info:

    E_ads = E(relaxed slab+adsorbate) - E(relaxed bare slab) - sum(gas-phase refs)

Only .traj files directly in --traj_dir are used (no subfolders). E_ads is recorded for
every finished relaxation; is_energy_stable flags E_ads <= --energy_cutoff.

Outputs in --out_dir:
    details.csv   one row per structure: energies, convergence, steps, is_energy_stable, error
    relaxed/      relaxed structures that converged and are energy-stable (--save_relaxed)

Usage:
    python scripts/relax_w_uma.py --traj_dir ads_0 --out_dir ads_0/uma
"""

import argparse
import contextlib
import csv
import functools
import io
import logging
import multiprocessing
import statistics
import sys
from pathlib import Path

import torch
from ase.constraints import FixAtoms
from ase.io import read
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# OC20 reference energies computed via UMA from gas-phase molecules
# C = E(CO) - E(H2O) + E(H2), H = 0.5*E(H2), N = 0.5*E(N2), O = E(H2O) - E(H2)
OC20_GAS_PHASE_ENERGIES = {
    "H": -3.48483361833793,
    "O": -7.185616160375758,
    "C": -7.232295041080779,
    "N": -8.09079187764214,
}

# Written to details.csv, one row per structure
DETAIL_FIELDS = [
    "filename",
    "adsorption_E",
    "target_binding_E",
    "binding_E_diff",
    "e_sys_relaxed",
    "e_slab_relaxed",
    "e_adsorbate_ref",
    "converged_system",
    "converged_slab",
    "steps_system",
    "steps_slab",
    "is_energy_stable",
    "error",
]


def get_adsorbate_ref_energy(atoms) -> float:
    """Sum of gas-phase reference energies over the adsorbate atoms (tag == 2)."""
    total = 0.0
    for symbol, tag in zip(atoms.get_chemical_symbols(), atoms.get_tags()):
        if tag == 2:
            if symbol not in OC20_GAS_PHASE_ENERGIES:
                raise ValueError(f"No UMA reference energy for adsorbate element '{symbol}'")
            total += OC20_GAS_PHASE_ENERGIES[symbol]
    return total


def make_optimizer(name: str):
    from ase.optimize import BFGS, FIRE, LBFGS

    return {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}[name]


# ---------------------------------------------------------------------------
# Per-structure relaxation (runs inside a worker thread of a GPU process)
# ---------------------------------------------------------------------------

def process_single_traj(
    traj_path: str,
    batch_predict_unit=None,
    uma_task: str = "oc20",
    fmax: float = 0.05,
    steps: int = 200,
    optimizer: str = "LBFGS",
    energy_cutoff: float = 10.0,
    relaxed_dir: str | None = None,
) -> dict:
    from fairchem.core import FAIRChemCalculator

    traj_path = Path(traj_path)

    result = {field: None for field in DETAIL_FIELDS}
    result.update({
        "filename": traj_path.name,
        "converged_system": False,
        "converged_slab": False,
        "steps_system": 0,
        "steps_slab": 0,
    })

    try:
        atoms = read(traj_path)
        result["target_binding_E"] = atoms.info.get("target_binding_E")

        if 2 not in atoms.get_tags():
            result["error"] = "No adsorbate atoms (tags == 2)"
            return result

        # Full slab+adsorbate and the bare slab, both with subsurface atoms fixed
        system = atoms.copy()
        if 0 in system.get_tags():
            system.set_constraint(FixAtoms(indices=[a.index for a in system if a.tag == 0]))

        slab = atoms.copy()[atoms.get_tags() != 2]
        if 0 in slab.get_tags():
            slab.set_constraint(FixAtoms(indices=[a.index for a in slab if a.tag == 0]))

        e_adsorbate_ref = get_adsorbate_ref_energy(atoms=atoms)
        result["e_adsorbate_ref"] = e_adsorbate_ref

        calculator = FAIRChemCalculator(batch_predict_unit, task_name=uma_task)
        opt_class = make_optimizer(name=optimizer)

        system.calc = calculator
        opt_sys = opt_class(system, logfile=None)
        with contextlib.redirect_stdout(io.StringIO()):
            converged_system = opt_sys.run(fmax=fmax, steps=steps)
        e_sys_relaxed = system.get_potential_energy()

        slab.calc = calculator
        opt_slab = opt_class(slab, logfile=None)
        with contextlib.redirect_stdout(io.StringIO()):
            converged_slab = opt_slab.run(fmax=fmax, steps=steps)
        e_slab_relaxed = slab.get_potential_energy()

        result.update({
            "e_sys_relaxed": e_sys_relaxed,
            "e_slab_relaxed": e_slab_relaxed,
            "converged_system": bool(converged_system),
            "converged_slab": bool(converged_slab),
            "steps_system": opt_sys.get_number_of_steps(),
            "steps_slab": opt_slab.get_number_of_steps(),
        })

        # Recorded for every finished relaxation; filter on is_energy_stable downstream.
        e_ads = e_sys_relaxed - e_slab_relaxed - e_adsorbate_ref
        result["adsorption_E"] = e_ads
        result["is_energy_stable"] = e_ads <= energy_cutoff
        target_E = result["target_binding_E"]
        if target_E is not None:
            result["binding_E_diff"] = abs(e_ads - target_E)

        if relaxed_dir is not None and result["converged_system"] and result["is_energy_stable"]:
            out_path = Path(relaxed_dir) / traj_path.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            system.calc = None
            system.info["adsorption_E"] = e_ads
            if result["binding_E_diff"] is not None:
                system.info["binding_E_diff"] = result["binding_E_diff"]
            system.write(str(out_path))

    except Exception as exc:
        result["error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# GPU worker process
# ---------------------------------------------------------------------------

def run_gpu_process(gpu_id: int, tasks: list, num_workers: int, worker_kwargs: dict) -> list:
    """Load UMA once per process, then relax this process's share of the structures."""
    import os

    import ray._private.services
    from fairchem.core import pretrained_mlip
    from fairchem.core.calculate import InferenceBatcher

    # Ray picks the node IP by routing to the internet; on DeltaAI that is a public
    # 141.142.x address the node cannot connect to itself, so the GCS never comes up.
    # Single-node only, so bind Ray to loopback.
    ray._private.services.node_ip_address_from_perspective = lambda *args, **kwargs: "127.0.0.1"

    try:
        if gpu_id >= 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            device = "cuda"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            device = "cpu"

        predict_unit = pretrained_mlip.get_predict_unit(worker_kwargs.pop("uma_model"), device=device)
        batcher = InferenceBatcher(
            predict_unit,
            concurrency_backend_options={"max_workers": num_workers},
        )
        process_fn = functools.partial(
            process_single_traj,
            batch_predict_unit=batcher.batch_predict_unit,
            **worker_kwargs,
        )
        return list(batcher.executor.map(process_fn, tasks))

    except Exception:
        import traceback

        print(traceback.format_exc(), file=sys.stderr)
        return []


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def log_summary(rows: list[dict], energy_cutoff: float) -> None:
    n = len(rows)
    n_conv = sum(1 for r in rows if r["converged_system"])
    n_stable = sum(1 for r in rows if r["converged_system"] and r["is_energy_stable"])
    log.info(f"n={n}  converged_system={n_conv / n:.4f}  "
             f"converged & E_ads<={energy_cutoff:g}={n_stable / n:.4f}  "
             f"converged_slab={sum(1 for r in rows if r['converged_slab']) / n:.4f}  "
             f"errors={sum(1 for r in rows if r['error'])}")
    diffs = [r["binding_E_diff"] for r in rows
             if r["converged_system"] and r["is_energy_stable"] and r["binding_E_diff"] is not None]
    if diffs:
        log.info(f"|dE| (converged & stable): mean={statistics.mean(diffs):.4f} "
                 f"median={statistics.median(diffs):.4f} eV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj_dir", type=Path, required=True,
                        help="Directory of .traj files to relax (subfolders are ignored)")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory for details.csv and relaxed/")
    parser.add_argument("--uma_model", type=str, default="uma-s-1p1", help="UMA checkpoint name")
    parser.add_argument("--uma_task", type=str, default="oc20", help="UMA task head")
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--optimizer", type=str, default="LBFGS", choices=["BFGS", "LBFGS", "FIRE"])
    parser.add_argument("--energy_cutoff", type=float, default=10.0,
                        help="is_energy_stable = E_ads <= this (eV)")
    parser.add_argument("--num_workers", type=int, default=32, help="Concurrent relaxations per GPU process")
    parser.add_argument("--num_gpus", type=int, default=None, help="GPUs to use (default: all available)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if GPUs are visible")
    parser.add_argument("--save_relaxed", action="store_true",
                        help="Write converged, energy-stable relaxed structures to <out_dir>/relaxed/")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    relaxed_dir = str(args.out_dir / "relaxed") if args.save_relaxed else None

    tasks = sorted(str(p) for p in args.traj_dir.glob("*.traj"))
    if not tasks:
        raise FileNotFoundError(f"No .traj files directly in {args.traj_dir}")

    worker_kwargs = {
        "uma_model": args.uma_model,
        "uma_task": args.uma_task,
        "fmax": args.fmax,
        "steps": args.steps,
        "optimizer": args.optimizer,
        "energy_cutoff": args.energy_cutoff,
        "relaxed_dir": relaxed_dir,
    }

    num_gpus = 0
    if not args.cpu and torch.cuda.is_available():
        num_gpus = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()

    all_results: list[dict] = []
    if num_gpus > 0:
        log.info(f"Relaxing {len(tasks)} structures on {num_gpus} GPU(s), {args.num_workers} concurrent each")
        tasks_per_gpu = [[] for _ in range(num_gpus)]
        for i, task in enumerate(tasks):
            tasks_per_gpu[i % num_gpus].append(task)

        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=num_gpus) as pool:
            async_results = [
                pool.apply_async(run_gpu_process, (gpu_id, chunk, args.num_workers, dict(worker_kwargs)))
                for gpu_id, chunk in enumerate(tasks_per_gpu)
                if chunk
            ]
            for res in tqdm(async_results, desc="GPU batches"):
                all_results.extend(res.get())
    else:
        log.info(f"Relaxing {len(tasks)} structures on CPU, {args.num_workers} concurrent")
        all_results = run_gpu_process(-1, tasks, args.num_workers, dict(worker_kwargs))

    if len(all_results) != len(tasks):
        raise RuntimeError(f"Got {len(all_results)} results for {len(tasks)} structures; a GPU process failed")
    all_results.sort(key=lambda r: r["filename"])

    details_path = args.out_dir / "details.csv"
    with open(details_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        for row in all_results:
            writer.writerow({k: row.get(k) for k in DETAIL_FIELDS})
    log.info(f"Wrote {details_path}: {len(all_results)} rows")
    log_summary(rows=all_results, energy_cutoff=args.energy_cutoff)


if __name__ == "__main__":
    main()
