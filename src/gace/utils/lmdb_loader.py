"""
Copyright (c) Meta, Inc. and its affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

# =============================================================================
# Edited by Dean M. Sweeney on 07/25
# =============================================================================
# 1. Added **lazy LMDB opening** (envs opened on first access, not at init).
# 2. Disabled **LMDB readahead** to avoid huge I/O prefetch on HPC filesystems.
# 3. Computed shard lengths using brief open/close instead of persistent envs.
# 4. Simplified global→local index mapping using `bisect_right`.
# 5. Renamed class to `LazyLmdbDataset` for clarity; core data decoding unchanged.
# 6. 12/26: plain torch Dataset with no fairchem dependency (registry, BaseDataset,
#    sharding, transforms and key renaming were unused); pyg2_data_transform copied in.
#
# All OC20 behavior preserved; design now avoids heavy startup cost and reduces memory/I/O.
# =============================================================================

from __future__ import annotations  # enable postponed type annotations

import bisect                       # for binary-search on cumulative lengths
import pickle                       # for deserializing stored entries
from pathlib import Path

import lmdb                         # LMDB environment bindings
import numpy as np                  # numeric operations
import torch_geometric
from torch.utils.data import Dataset
from torch_geometric.data import Data

from gace.utils.factorized_builders.pyg_converter import catflow_dict_to_pyg_data


def pyg2_data_transform(data: Data) -> Data:
    """Convert a Data object stored with PyG < 2.0 to the PyG 2 format.

    Copied from fairchem-core 1.10 (MIT, Meta), fairchem/core/common/utils.py:
    https://github.com/facebookresearch/fairchem/blob/fairchem_core-1.10.0/src/fairchem/core/common/utils.py
    """
    if torch_geometric.__version__ >= "2.0" and "_store" not in data.__dict__:
        return Data(**{k: v for k, v in data.__dict__.items() if v is not None})
    return data


def _open_lmdb(path: Path) -> lmdb.Environment:
    """Open an LMDB environment read-only with readahead disabled to prevent heavy prefetch."""
    return lmdb.open(
        str(path), subdir=False, readonly=True,
        lock=False, readahead=False, meminit=False, max_readers=1
    )


class LazyLmdbDataset(Dataset):
    """Dataset over one .lmdb file or a directory of .lmdb shards (OC20 / CatFlow)."""

    def __init__(self, src: str | Path) -> None:
        self.path = Path(src)
        print(self.path)

        # choose one or multiple LMDB files
        if self.path.is_file():
            db_paths = [self.path]
        else:
            db_paths = sorted(self.path.glob("*.lmdb"))
            assert db_paths, f"No LMDB files in '{self.path}'"

        # store paths; will lazy-open environments
        self.db_paths = db_paths
        self.envs = [None] * len(db_paths)

        # compute number of entries per shard without holding env open
        lengths = []
        for p in db_paths:
            env = _open_lmdb(p)
            # read stored length key or fallback to stat
            length_entry = env.begin().get(b"length")
            num = pickle.loads(length_entry) if length_entry is not None else int(env.stat()["entries"])
            env.close()
            lengths.append(num)

        # build cumulative lengths for binary search
        self._keylen_cumulative = np.cumsum(lengths).tolist()
        self.num_samples = sum(lengths)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Data:
        # map global idx to shard index and local position
        shard_idx = bisect.bisect_right(self._keylen_cumulative, idx)
        prev = self._keylen_cumulative[shard_idx - 1] if shard_idx else 0
        local_idx = idx - prev
        assert local_idx >= 0

        # lazy-open the environment for this shard if needed
        if self.envs[shard_idx] is None:
            self.envs[shard_idx] = _open_lmdb(self.db_paths[shard_idx])

        raw = self.envs[shard_idx].begin().get(f"{local_idx}".encode("ascii"))  # zero-copy retrieval
        loaded_data = pickle.loads(raw)

        # dict (from lmdb_builder) -> PyG Data; older PyG Data -> PyG 2 format
        if isinstance(loaded_data, dict):
            if "primitive_slab" in loaded_data:
                return catflow_dict_to_pyg_data(loaded_data)
            raise RuntimeError("Incompatible dataset")
        return pyg2_data_transform(loaded_data)

    def __del__(self):
        # close any opened environments
        for env in self.envs:
            if env is not None:
                env.close()
