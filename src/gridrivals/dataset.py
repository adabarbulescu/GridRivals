"""Leakage-safe teacher-demonstration dataset generation and canonical loading."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Iterable
import zipfile

import numpy as np
from numpy.typing import NDArray

from .mapgen import MapGenConfig, generate_map
from .observation import (
    NUM_CHANNELS,
    OBSERVATION_CHANNELS,
    OBSERVATION_VERSION,
    encode_observation,
    grids_to_float32,
)
from .pathfinding import distance_map
from .types import Action

FORMAT_VERSION = 2
_FIXED_ZIP_TIME = (2020, 1, 1, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    output: Path
    metadata_path: Path
    split: str
    maps: int
    examples: int
    multi_optimal_examples: int
    width: int
    height: int
    manifest_sha256: str
    dataset_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    """Canonical model-ready dataset returned by ``load_dataset``.

    ``map_seeds`` is exposed strictly as metadata/provenance and must never be
    passed to any contestant model.
    """

    grids: NDArray[np.float32]
    labels: NDArray[np.float32]
    metadata: dict[str, object]
    map_seeds: NDArray[np.int64]


def validate_seeds(seeds: Iterable[int]) -> list[int]:
    """Validate that seeds are non-empty, unique integers (rejecting booleans)."""

    seed_list: list[int] = []
    seen: set[int] = set()
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        value = int(seed)
        if value in seen:
            raise ValueError(f"duplicate map seed detected: {value}")
        seen.add(value)
        seed_list.append(value)
    if not seed_list:
        raise ValueError("at least one map seed is required")
    return seed_list


def manifest_sha256(split: str, seeds: Iterable[int], config: MapGenConfig) -> str:
    """Compute a deterministic SHA-256 hash for a split manifest."""

    payload = {
        "split": split,
        "seeds": sorted(validate_seeds(seeds)),
        "map_config": config.to_dict(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_disjoint_seeds(
    left_seeds: Iterable[int],
    right_seeds: Iterable[int],
    *,
    left_name: str = "left",
    right_name: str = "right",
) -> None:
    """Raise ``ValueError`` if two seed sets share any seed."""

    left_set = set(validate_seeds(left_seeds))
    right_set = set(validate_seeds(right_seeds))
    overlap = sorted(left_set & right_set)
    if overlap:
        preview = ", ".join(str(s) for s in overlap[:10])
        suffix = "..." if len(overlap) > 10 else ""
        raise ValueError(
            f"seed overlap detected between '{left_name}' and '{right_name}' "
            f"({len(overlap)} shared seeds: {preview}{suffix})"
        )


def load_manifest_seeds(metadata_path: str | Path) -> tuple[str, list[int]]:
    """Load split name and validated seed list from a dataset metadata JSON file."""

    path = Path(metadata_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "seeds" not in data:
        raise ValueError(f"manifest {path} is missing 'seeds'")
    split = str(data.get("split", path.stem))
    seeds = validate_seeds(data["seeds"])
    return split, seeds


def _write_deterministic_npz(path: Path, arrays: dict[str, NDArray[np.generic]]) -> None:
    """Write a compressed ``.npz`` with fixed zip timestamps for reproducible hashes."""

    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.save(buffer, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, buffer.getvalue())


def _action_mask(actions: Iterable[Action]) -> NDArray[np.uint8]:
    mask = np.zeros(len(Action), dtype=np.uint8)
    for action in actions:
        mask[int(action)] = 1
    return mask


def _normalize_output_path(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix != ".npz":
        raise ValueError(f"dataset output path must end with '.npz', got {path}")
    return path


def generate_demonstrations(
    seeds: Iterable[int],
    output: str | Path,
    width: int = 15,
    height: int = 15,
    *,
    split: str = "train",
    map_config: MapGenConfig | None = None,
    reject_overlap_with: Iterable[str | Path] = (),
) -> DatasetSummary:
    """Generate optimal multi-hot demonstrations over all valid non-terminal states."""

    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")
    split = split.strip()

    seed_list = validate_seeds(seeds)
    for other_path in reject_overlap_with:
        other_split, other_seeds = load_manifest_seeds(other_path)
        validate_disjoint_seeds(
            seed_list,
            other_seeds,
            left_name=split,
            right_name=other_split,
        )

    config = map_config or MapGenConfig(width=width, height=height)
    output_path = _normalize_output_path(output)

    grids: list[NDArray[np.uint8]] = []
    labels: list[NDArray[np.uint8]] = []
    map_seeds: list[int] = []
    multi_optimal_examples = 0

    for seed in seed_list:
        grid_map = generate_map(seed=seed, config=config)
        dist_to_pickup = distance_map(grid_map, grid_map.pickup)
        dist_to_dropoff = distance_map(grid_map, grid_map.dropoff)
        floor_cells = sorted(grid_map.floor)

        # Phase 1: pre-pickup valid states (carrying=False, position != pickup).
        for pos in floor_cells:
            if pos == grid_map.pickup:
                continue
            current_dist = dist_to_pickup[pos]
            opt_actions = [
                action
                for action, neighbor in grid_map.neighbors(pos)
                if dist_to_pickup[neighbor] == current_dist - 1
            ]
            if not opt_actions:
                raise RuntimeError(
                    f"no optimal pre-pickup action at {pos} on seed {seed}"
                )
            if len(opt_actions) > 1:
                multi_optimal_examples += 1
            obs = encode_observation(grid_map, pos, carrying=False)
            grids.append(obs.astype(np.uint8, copy=False))
            labels.append(_action_mask(opt_actions))
            map_seeds.append(seed)

        # Phase 2: post-pickup recovery & delivery states (carrying=True, position != dropoff).
        for pos in floor_cells:
            if pos == grid_map.dropoff:
                continue
            current_dist = dist_to_dropoff[pos]
            opt_actions = [
                action
                for action, neighbor in grid_map.neighbors(pos)
                if dist_to_dropoff[neighbor] == current_dist - 1
            ]
            if not opt_actions:
                raise RuntimeError(
                    f"no optimal post-pickup action at {pos} on seed {seed}"
                )
            if len(opt_actions) > 1:
                multi_optimal_examples += 1
            obs = encode_observation(grid_map, pos, carrying=True)
            grids.append(obs.astype(np.uint8, copy=False))
            labels.append(_action_mask(opt_actions))
            map_seeds.append(seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_deterministic_npz(
        output_path,
        {
            "grids": np.stack(grids),
            "labels": np.stack(labels),
            "map_seeds": np.asarray(map_seeds, dtype=np.int64),
        },
    )

    m_sha = manifest_sha256(split, seed_list, config)
    d_sha = file_sha256(output_path)

    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "format_version": FORMAT_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "split": split,
        "coverage": "all_valid_non_terminal_states",
        "maps": len(seed_list),
        "examples": len(grids),
        "multi_optimal_examples": multi_optimal_examples,
        "width": config.width,
        "height": config.height,
        "channels": list(OBSERVATION_CHANNELS),
        "num_channels": NUM_CHANNELS,
        "actions": {action.name: int(action) for action in Action},
        "label_type": "multi_hot_optimal_actions",
        "map_config": config.to_dict(),
        "seeds": seed_list,
        "manifest_sha256": m_sha,
        "dataset_sha256": d_sha,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return DatasetSummary(
        output=output_path,
        metadata_path=metadata_path,
        split=split,
        maps=len(seed_list),
        examples=len(grids),
        multi_optimal_examples=multi_optimal_examples,
        width=config.width,
        height=config.height,
        manifest_sha256=m_sha,
        dataset_sha256=d_sha,
    )


def load_dataset(path: str | Path, *, verify_checksum: bool = True) -> LoadedDataset:
    """Load a dataset via the single canonical float32 conversion path."""

    dataset_path = Path(path)
    metadata_path = dataset_path.with_suffix(".json")
    metadata: dict[str, object] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if verify_checksum and "dataset_sha256" in metadata:
            actual = file_sha256(dataset_path)
            if actual != metadata["dataset_sha256"]:
                raise ValueError(
                    f"dataset checksum mismatch for {dataset_path}: "
                    f"expected {metadata['dataset_sha256']}, got {actual}"
                )
        obs_ver = metadata.get("observation_version")
        if obs_ver is not None and obs_ver != OBSERVATION_VERSION:
            raise ValueError(
                f"unsupported observation_version {obs_ver}; expected {OBSERVATION_VERSION}"
            )

    with np.load(dataset_path, allow_pickle=False) as data:
        grids = grids_to_float32(data["grids"])
        labels = np.asarray(data["labels"], dtype=np.float32)
        if labels.ndim != 2 or labels.shape[1] != len(Action):
            raise ValueError(
                f"expected labels shape (N, {len(Action)}), got {labels.shape}"
            )
        if grids.shape[0] != labels.shape[0]:
            raise ValueError("grids and labels have mismatched sample counts")
        map_seeds = np.asarray(data["map_seeds"], dtype=np.int64)

    return LoadedDataset(
        grids=grids,
        labels=labels,
        metadata=metadata,
        map_seeds=map_seeds,
    )
