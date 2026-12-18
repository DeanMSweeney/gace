# Generative Adsorbate–Catalyst Engineer (GACE)

A flow-matching model that generates catalyst + adsorbate structures de novo.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/gace_build_dark.webp">
    <img src="docs/assets/gace_build_light.webp" alt="GACE generating catalyst surfaces with CO*, ethanol* and NO2* adsorbates over flow time" width="100%">
  </picture>
</p>

> [!TIP]
> **We highly recommend using GACE through an AI agent** that can run commands on your machine or cluster (e.g. Claude Code or Codex). Point the agent at this README and it can set up GACE, run generation, and summarize the results for you. For example, start with:
>
> ```text
> Set up GACE from https://github.com/DeanMSweeney/gace following the README. Use the
> gace_release Docker image that matches this machine's architecture (arm64 or amd64),
> make sure the container has GPU access, and run a short test to confirm it works.
> ```
>
> Then ask for what you need:
>
> ```text
> Generate 100 catalysts for CO* with a target binding energy of -0.5 eV and summarize the results.
> ```

## Overview

Given an adsorbate and a target binding energy, GACE generates a catalyst bulk cell, its supercell matrix, and the adsorbate placement in a single flow. It is adapted from ZATOM-1, a 170M-parameter non-equivariant transformer, and trained on ~460k OC20 IS2RE configurations. Continuous quantities (positions, lattice, adsorbate geometry) follow a flow-matching path; atom types follow a masked discrete flow. Generated structures can be filtered for validity and relaxed with an OC20 MLIP.

## Installation

GACE runs from one image per architecture (`arm64` for e.g. GH200, `amd64` for x86_64). It has GACE installed with CUDA 12.9, torch 2.8.0+cu129, fairchem-core 2.21.0 (UMA) and Python 3.12.

**Docker.**

```bash
docker pull deanmsweeney/adsflow:gace_release_arm64.0   # or gace_release_amd64.0
```

**Apptainer.**

```bash
apptainer build --disable-cache gace.sif docker://deanmsweeney/adsflow:gace_release_arm64.0   # or gace_release_amd64.0
```

The GACE checkpoint downloads from Hugging Face (`DeanMSweeney/gace`) on the first run. The UMA weights are gated on Hugging Face (`facebook/UMA`), so request access once. Docker needs your Hugging Face cache mounted, which holds the token. Apptainer uses your real home, so it picks up the cache and token without a mount.

**Start the container** from a working folder, which is mounted at `/workspace`:

```bash
# Docker
docker run --gpus all -it -v $(pwd):/workspace \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  deanmsweeney/adsflow:gace_release_arm64.0   # or gace_release_amd64.0

# Apptainer
apptainer exec --nv --bind $(pwd):/workspace --pwd /workspace gace.sif bash
```

## Running GACE (no clone)

**1. Place the inputs** in the working folder: an adsorbate POSCAR (`ads.vasp`), `run.py` and `conf/generate.yaml`.

For adsorbates within OC20, we recommend using the provided POSCARs in [`datasets/oc20_adsorbates/`](https://github.com/DeanMSweeney/gace/tree/main/datasets/oc20_adsorbates) as `inputted_adsorbate`. However, the model is not constrained to OC20 adsorbates.

`run.py`:

```python
import hydra
import time

from gace.helm.config import Config
from gace.helm.cli import main as orchestrate


@hydra.main(config_path=None, config_name=None, version_base=None)
def main(cfg: Config) -> None:
    orchestrate(cfg)

if __name__ == "__main__":
    main()
```

`conf/generate.yaml` (fields left out use the defaults, see Configuration below):

```yaml
sampler_cfg:
  inputted_adsorbate: ads.vasp # inputted adsorbate POSCAR 
  target_binding_energy: -1.0 # desired target binding energy
  num_generated_samples: 100 # number of structures to generate
```

**2. Run:**

```bash
python run.py --config-path conf --config-name generate
```

With the defaults, structures are sanitized, deduplicated and relaxed with UMA, and written to `relaxed_strucs/`.

## Configuration

The examples in [`configs/`](https://github.com/DeanMSweeney/gace/tree/main/configs) cover each mode. Copy the ones you need into `conf/` and pick one with `--config-name`.

- [`generate.yaml`](https://github.com/DeanMSweeney/gace/blob/main/configs/generate.yaml): generation for one adsorbate (POSCAR, target binding energy, number of samples, sampler and filtering options).
- [`train.yaml`](https://github.com/DeanMSweeney/gace/blob/main/configs/train.yaml): training on the OC20 LMDBs (data paths, batch size, optimizer and loss weights, CFG dropout, W&B logging, checkpointing, DDP).
- [`test.yaml`](https://github.com/DeanMSweeney/gace/blob/main/configs/test.yaml): evaluation on a held-out split (`oc20_test`, number of eval samples, sampler options).
- [`model_cfg/tft-large.yaml`](https://github.com/DeanMSweeney/gace/blob/main/configs/model_cfg/tft-large.yaml): the transformer architecture. `train.yaml` and `test.yaml` load it through Hydra `defaults`, so keep it at `conf/model_cfg/`. `generate.yaml` does not need it.

Every option and its default lives in [`src/gace/helm/config.py`](https://github.com/DeanMSweeney/gace/blob/main/src/gace/helm/config.py). Any field left out of a YAML falls back to its default there, and fields can be overridden on the command line. A field in the YAML takes `key=value`, e.g. `sampler_cfg.num_generated_samples=10`. A field not in the YAML needs a leading `+`, e.g. `+sampler_cfg.relax_otf=false`. The options are grouped as:

- `Config`: top level (mode, dataset paths, batch size, devices, precision, logging, checkpoints, seed)
- `sampler_cfg` (`SamplerConfig`): generation and evaluation (integration steps, targets, guidance weights, sanitizing, dedup, UMA relaxation, output folders)
- `path_cfg` (`PathConfig`): the flow-matching path (x-matching, interpolant schedule, CFG dropout)
- `optim_cfg` (`OptimizerConfig`): optimizer, LR schedule, EMA and loss weights
- `model_cfg` (`ModelConfig`): the transformer architecture
