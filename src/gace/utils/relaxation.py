import contextlib
import logging
import os
import shutil
import subprocess
import sys

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torchdiffeq import odeint
from typing import Optional, Literal, Union, Tuple

import io

from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.optimize import BFGS, LBFGS, FIRE

from huggingface_hub import hf_hub_download

from gace.utils.atoms import data_to_atoms

# UMA OC20 gas-phase reference energies (eV), same as DeltaAI scripts/relax_w_uma.py:
# C = E(CO) - E(H2O) + E(H2), H = 0.5*E(H2), N = 0.5*E(N2), O = E(H2O) - E(H2)
UMA_GAS_REFERENCE_ENERGIES = {
    "H": -3.48483361833793,
    "O": -7.185616160375758,
    "C": -7.232295041080779,
    "N": -8.09079187764214,
}

class Silent:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')

        # Save original file descriptors
        self._original_stdout_fd = os.dup(1)
        self._original_stderr_fd = os.dup(2)

        # Redirect low-level file descriptors
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore low-level file descriptors
        os.dup2(self._original_stdout_fd, 1)
        os.dup2(self._original_stderr_fd, 2)
        os.close(self._original_stdout_fd)
        os.close(self._original_stderr_fd)

        # Restore Python streams
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

def config_DFT(
    data: Data,
    gen_POS: str,
    in_POS: Optional[str]=None, 
    rlxd_POS: Optional[str]=None,
):
    print(">>> Running VASP DFT calculations w/ user provided input files  🖲️")
    # Get the current working directory to return to later
    original_dir = os.getcwd()

    try:
        # Get the sid from the data object
        sid = data.sid.item()

        # Create the strucs directory if it doesn't exist
        if not os.path.exists("./strucs"):
            os.makedirs("./strucs")

        # Create the sid directory within strucs
        sid_dir = os.path.join("./strucs", str(sid))
        os.makedirs(sid_dir, exist_ok=True)
        
        # Function to build simulation directory
        def build_vasp_dir(sim_dir: Optional[bool]=None, struc_file: Optional[bool]=None):
            sim_path = os.path.join(sid_dir, sim_dir)
            os.makedirs(sim_path, exist_ok=True)
            shutil.move(struc_file, os.path.join(sim_path, "POSCAR"))
            
            for file in ["INCAR", "KPOINTS", "VASP.sh"]:
                if os.path.exists(file):
                    shutil.copy(file, sim_path)
                else: 
                    raise AttributeError(f"Missing {file} file for VASP run.")

            # Submit the .sh file in each directory
            os.chdir(sim_path)
            subprocess.run(["potcar.sh"])
            os.chdir(original_dir)
            
        # Move and rename files to their respective directories
        if os.path.exists(gen_POS):
            build_vasp_dir(sim_dir="generated", struc_file=gen_POS)
        else: 
            raise AttributeError("Generated strucutre file does not exist")
        
        if os.path.exists(in_POS):
            build_vasp_dir(sim_dir="inputted", struc_file=in_POS)
            
        if os.path.exists(rlxd_POS) and hasattr(data, "pos_relaxed"):
            build_vasp_dir(sim_dir="relaxed", struc_file=rlxd_POS)
            
    finally:
        # Always return to the original directory
        os.chdir(original_dir)
   
def relax_w_mlff(
    atoms: Atoms,
    calculator: Calculator,
    fmax: float = 0.05,
    steps: int = 200,
    optimizer: str = "BFGS",
) -> tuple[Atoms, bool, int]:
    """
    Relax an atomic structure using the MLFF calculator.

    Args:
        atoms: ASE Atoms object to relax
        calculator: OCP calculator with MLFF model
        fmax: Force convergence criterion (eV/A)
        steps: Maximum optimization steps
        optimizer: Optimizer type ("BFGS", "LBFGS", or "FIRE")

    Returns:
        Tuple of (relaxed_atoms, converged, num_steps)
    """
    atoms = atoms.copy()
    atoms.calc = calculator

    # Select optimizer
    optimizers = {
        "BFGS": BFGS,
        "LBFGS": LBFGS,
        "FIRE": FIRE,
    }
    opt_class = optimizers.get(optimizer, BFGS)

    # Run optimization
    opt = opt_class(atoms, logfile=None)
    converged = opt.run(fmax=fmax, steps=steps)

    #if bool(converged) == False:
       # atoms = None

    return atoms, bool(converged)


def get_adsorbate_ref_energy(atoms: Atoms) -> float:
    """Sum of UMA gas-phase reference energies over the adsorbate atoms (tag 2)."""
    total = 0.0
    for symbol, tag in zip(atoms.get_chemical_symbols(), atoms.get_tags()):
        if tag == 2:
            if symbol not in UMA_GAS_REFERENCE_ENERGIES:
                raise ValueError(f"No UMA reference energy for adsorbate element '{symbol}'")
            total += UMA_GAS_REFERENCE_ENERGIES[symbol]
    return total


def make_uma_batcher(uma_model: str, device: str, max_workers: int):
    """Load a UMA predict unit once and wrap it in an InferenceBatcher.

    Concurrent relax_adslab_uma calls (batcher.executor.map) share GPU batches through
    batcher.batch_predict_unit. Ray is bound to 127.0.0.1: on DeltaAI it otherwise
    picks an unreachable node IP.
    """
    import ray._private.services
    from fairchem.core import pretrained_mlip
    from fairchem.core.calculate import InferenceBatcher

    ray._private.services.node_ip_address_from_perspective = lambda *args, **kwargs: "127.0.0.1"
    # get_predict_unit calls torch.manual_seed(41); restore the caller's RNG so sampling keeps cfg.seed
    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        predict_unit = pretrained_mlip.get_predict_unit(uma_model, device=device)
        return InferenceBatcher(predict_unit, concurrency_backend_options={"max_workers": max_workers})


def relax_adslab_uma(
    atoms: Atoms,
    predict_unit,
    uma_model: str = "uma-s-1p1",
    uma_task: str = "oc20",
    fmax: float = 0.05,
    steps: int = 200,
) -> dict:
    """Relax an adslab and its bare slab with UMA (LBFGS, tag 0 fixed) and compute E_ads.

    Same recipe as DeltaAI scripts/rerelax_w_uma.py, except the bare slab is the input
    adslab minus its adsorbate (tag 2). E_ads = E_adslab - E_slab - sum(E_ref).
    The caller decides what to write; this only relaxes and reports.

    Args:
        atoms: Unrelaxed adslab with tags (0 subsurface, 1 surface, 2 adsorbate).
        predict_unit: batcher.batch_predict_unit from make_uma_batcher.

    Returns:
        Dict with the relaxed adslab and slab, energies, convergence and step counts.
        adslab.info gets mlff, E_adslab_relaxed, E_slab_relaxed, E_adsorbate_ref,
        is_slab_converged and relaxed_slab_positions.
    """
    from fairchem.core import FAIRChemCalculator

    tags = atoms.get_tags()
    adslab = atoms.copy()
    adslab.set_constraint(FixAtoms(mask=tags == 0))
    slab = atoms[tags != 2]  # bare slab = adslab minus adsorbate (a copy)
    slab.set_constraint(FixAtoms(mask=slab.get_tags() == 0))

    # One calculator per call: ASE calculators cache results, so threads can't share one
    calculator = FAIRChemCalculator(predict_unit, task_name=uma_task)

    adslab.calc = calculator
    opt_adslab = LBFGS(adslab, logfile=None)
    with contextlib.redirect_stdout(io.StringIO()):
        is_adslab_converged = opt_adslab.run(fmax=fmax, steps=steps)
    E_adslab_relaxed = adslab.get_potential_energy()

    slab.calc = calculator
    opt_slab = LBFGS(slab, logfile=None)
    with contextlib.redirect_stdout(io.StringIO()):
        is_slab_converged = opt_slab.run(fmax=fmax, steps=steps)
    E_slab_relaxed = slab.get_potential_energy()

    E_adsorbate_ref = get_adsorbate_ref_energy(atoms=atoms)
    computed_binding_E = E_adslab_relaxed - E_slab_relaxed - E_adsorbate_ref

    adslab.info["mlff"] = f"{uma_model}/{uma_task}"
    adslab.info["E_adslab_relaxed"] = E_adslab_relaxed
    adslab.info["E_slab_relaxed"] = E_slab_relaxed
    adslab.info["E_adsorbate_ref"] = E_adsorbate_ref
    adslab.info["is_slab_converged"] = bool(is_slab_converged)
    adslab.info["relaxed_slab_positions"] = slab.get_positions()

    return {
        "adslab": adslab,
        "slab": slab,
        "E_adslab_relaxed": E_adslab_relaxed,
        "E_slab_relaxed": E_slab_relaxed,
        "E_adsorbate_ref": E_adsorbate_ref,
        "computed_binding_E": computed_binding_E,
        "is_adslab_converged": bool(is_adslab_converged),
        "is_slab_converged": bool(is_slab_converged),
        "steps_adslab": opt_adslab.get_number_of_steps(),
        "steps_slab": opt_slab.get_number_of_steps(),
    }
