import h5py
import numpy as np
from numpy.typing import ArrayLike
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
#from sqlalchemy import values
from torch.utils.data import Dataset 
import torch
import time
from numpy.lib.recfunctions import structured_to_unstructured


def _field_names(data: h5py.Dataset | h5py.Group | np.ndarray | np.void | dict) -> list[str]:
    if isinstance(data, h5py.Group):
        non_datasets = [
            name for name, value in data.items()
            if not isinstance(value, h5py.Dataset)
        ]
        if non_datasets:
            raise TypeError(
                f"HDF5 feature group {data.name!r} must contain datasets only; "
                f"found non-dataset entries: {non_datasets}"
            )
        return list(data.keys())
    if isinstance(data, dict):
        return list(data.keys())
    return list(data.dtype.names or ())


def _feature_length(feature: h5py.Dataset | h5py.Group) -> int:
    if isinstance(feature, h5py.Group):
        names = _field_names(feature)
        if not names:
            raise ValueError(f"HDF5 feature group {feature.name!r} contains no fields.")
        lengths = {name: len(feature[name]) for name in names}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Fields in HDF5 feature group {feature.name!r} have different "
                f"row counts: {lengths}"
            )
        return next(iter(lengths.values()))
    return len(feature)


def _field_width(feature: h5py.Dataset | h5py.Group, field: str) -> int:
    if isinstance(feature, h5py.Group):
        return int(np.prod(feature[field].shape[1:] or (1,)))
    row_width = int(np.prod(feature.shape[1:] or (1,)))
    field_shape = feature.dtype.fields[field][0].shape or (1,)
    return row_width * int(np.prod(field_shape))


def _read_feature_rows(
    feature: h5py.Dataset | h5py.Group,
    indices: int | slice | ArrayLike,
) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(feature, h5py.Group):
        return {name: feature[name][indices] for name in _field_names(feature)}
    return feature[indices]


def _take_feature_rows(
    rows: np.ndarray | dict[str, np.ndarray],
    indices: int | ArrayLike,
) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(rows, dict):
        return {name: values[indices] for name, values in rows.items()}
    return rows[indices]


def _concatenate_feature_rows(
    blocks: list[np.ndarray | dict[str, np.ndarray]],
) -> np.ndarray | dict[str, np.ndarray]:
    if blocks and isinstance(blocks[0], dict):
        return {
            name: np.concatenate([block[name] for block in blocks])
            for name in blocks[0]
        }
    return np.concatenate(blocks)


def _flatten_particle_features(
    features: tuple[torch.Tensor, ...],
    batched: bool = True,
) -> torch.Tensor:
    """Flatten node features in the original field-major order and concatenate them."""
    flattened = []
    for feature in features:
        if batched and feature.ndim == 3:
            feature = feature.transpose(1, 2).reshape(feature.shape[0], -1)
        elif batched and feature.ndim != 2:
            raise ValueError(
                "Particle features must have shape (batch, fields) or "
                "(batch, nodes, fields)."
            )
        elif not batched and feature.ndim == 2:
            feature = feature.transpose(0, 1).reshape(-1)
        elif not batched and feature.ndim != 1:
            raise ValueError(
                "Unbatched particle features must have shape (fields,) or "
                "(nodes, fields)."
            )
        flattened.append(feature)
    return torch.cat(flattened, dim=1 if batched else 0)


def _row_count(rows: np.ndarray | dict[str, np.ndarray]) -> int:
    if isinstance(rows, dict):
        if not rows:
            return 0
        first_values = next(iter(rows.values()))
        return len(first_values) if np.ndim(first_values) else 1
    return len(rows)


def _event_count_field(field_names: list[str]) -> str:
    for field in ("nEgammas", "nMuons", "nTaus"):
        if field in field_names:
            return field
    if field_names:
        return field_names[0]
    raise ValueError("The eventwise data contains no fields.")


def _event_start_field(field_names: list[str]) -> str | None:
    for field in ("firstEgammaIndex", "firstMuonIndex", "firstTauIndex"):
        if field in field_names:
            return field
    return None



def _normalize_feature_fields(
    feature_fields: dict[str, list[str]] | None,
    argument_name: str,
) -> dict[str, set[str]] | None:
    """Normalize feature-scoped field selections."""
    if feature_fields is None:
        return None
    if not isinstance(feature_fields, dict):
        raise TypeError(f"{argument_name} must be a dictionary of field lists.")

    normalized: dict[str, set[str]] = {}
    for feature_name, fields in feature_fields.items():
        if not isinstance(feature_name, str):
            raise TypeError(f"{argument_name} feature names must be strings.")
        if isinstance(fields, str) or not isinstance(fields, list):
            raise TypeError(
                f"{argument_name}[{feature_name!r}] must be a list of field names."
            )
        if not all(isinstance(field, str) for field in fields):
            raise TypeError(
                f"{argument_name}[{feature_name!r}] must contain field-name strings."
            )
        normalized[feature_name] = set(fields)
    return normalized


def _resolve_target_source_and_fields(
    h5_file: h5py.File,
    y_source: str,
    y_fields: list[str],
    fallback_source: str | None = None,
    fallback_field: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    if not y_fields:
        return [], []

    source_fields = {
        source: (
            _field_names(h5_file[source])
            if source and source in h5_file
            else ()
        )
        for source in (y_source, fallback_source)
        if source is not None
    }
    fallback_fields = fallback_field or []
    target_sources = []
    target_fields = []
    missing_fields = []
    for index, field in enumerate(y_fields):
        if field in source_fields.get(y_source, ()):
            target_sources.append(y_source)
            target_fields.append(field)
        elif fallback_source and field in source_fields.get(fallback_source, ()):
            target_sources.append(fallback_source)
            target_fields.append(field)
        elif (
            fallback_source
            and index < len(fallback_fields)
            and fallback_fields[index] in source_fields.get(fallback_source, ())
        ):
            target_sources.append(fallback_source)
            target_fields.append(fallback_fields[index])
        else:
            missing_fields.append(field)

    if missing_fields:
        raise KeyError(
            f"Target fields {missing_fields} are unavailable in {y_source} "
            f"and {fallback_source} (fallback fields: {fallback_fields})"
        )
    return target_sources, target_fields


def _resolve_target_fields(
    h5_file: h5py.File,
    y_source: str,
    y_fields: list[str],
    fallback_source: str | None = None,
    fallback_field: list[str] | None = None,
) -> list[str]:
    return _resolve_target_source_and_fields(
        h5_file, y_source, y_fields, fallback_source, fallback_field
    )[1]


def _scan_h5_file_rows(
    path: Path,
    feature_names: list[str],
    y_source: str,
    y_fields: list[str],
    fallback_source: str | None = None,
    fallback_field: list[str] | None = None,
    valid_fields: dict[str, list[str]] | None = None,
) -> np.ndarray:
    """
    Find rows valid for one HDF5 file in a metadata-scanning worker.
    
    Arguments:
    - path (Path): The path to the H5 file.
    - feature_names (list of str): The names of the features to check for alignment.
    - y_source (str): Preferred source of the target fields.
    - y_fields (list of str): Requested target fields; each must resolve in
      ``y_source`` or the configured fallback source and fields.
    - fallback_source (str or None): Optional source used when a target field
      is not present in ``y_source``.
    - fallback_field (list of str or None): Position-matched fallback field
      names, used when a requested field is absent from both sources.
    - valid_fields (dict or None): Feature names mapped to fields whose
      values must be finite. Missing features or fields are not filtered.

    Returns:
    - np.ndarray: An array of valid row indices.
    """
    with h5py.File(path, "r") as h5_file:
        lengths = {name: _feature_length(h5_file[name]) for name in feature_names}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Event data not aligned in {path}")
        _resolve_target_source_and_fields(
            h5_file, y_source, y_fields, fallback_source=fallback_source, fallback_field=fallback_field
        )
        valid_rows = np.ones(next(iter(lengths.values())), dtype=bool)
        for feature_name, fields in (valid_fields or {}).items():
            if feature_name not in h5_file:
                continue
            available_fields = _field_names(h5_file[feature_name])
            for field in fields:
                if field not in available_fields:
                    continue
                try:
                    values = np.asarray(h5_file[feature_name][field][:])
                    if len(values) != len(valid_rows):
                        raise ValueError(
                            f"Feature {feature_name!r} has {len(values)} rows, but "
                            f"aligned features have {len(valid_rows)} rows in {path}"
                        )
                    finite = (
                        np.isfinite(values).reshape(len(values), -1).all(axis=1)
                        if len(values)
                        else np.ones(0, dtype=bool)
                    )
                except TypeError as error:
                    raise TypeError(
                        f"Field {feature_name}.{field} must contain numeric values "
                        "to be checked for finiteness"
                    ) from error
                valid_rows &= finite
        return np.flatnonzero(valid_rows)


def _build_file_pair_indices(
    path: Path,
    valid_rows: np.ndarray,
    feature_name: str,
    exactly_two: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the selected unordered particle pairs and their event indices.
    
    Arguments:
    - path (Path): The path to the H5 file.
    - valid_rows (np.ndarray): An array of valid row indices.
    - feature_name (str): The name of the feature to build indices for.
    - exactly_two (bool): If True, include only events with exactly two
      selected rows; otherwise include all pairs from events with at least two.

    Returns:
    - tuple[np.ndarray, np.ndarray]: Pair row indices with shape ``(n, 2)``
      and the corresponding event indices.
    """
    with h5py.File(path, "r") as h5_file:
        eventwise = h5_file["eventwise"]
        field_names = _field_names(eventwise)
        count_field = _event_count_field(field_names)
        counts = np.asarray(eventwise[count_field][:], dtype=np.int64)
        start_field = _event_start_field(field_names)
        if start_field is None:
            starts = np.concatenate(([0], np.cumsum(counts[:-1], dtype=np.int64)))
        else:
            starts = np.asarray(eventwise[start_field][:], dtype=np.int64)
            row_count = _feature_length(h5_file[feature_name])
            if starts.size and starts[0] != 0:
                shifted = starts - starts[0]
                if shifted[-1] + counts[-1] == row_count and np.all(
                    shifted[1:] == shifted[:-1] + counts[:-1]
                ):
                    starts = shifted
            if not starts.size or starts[0] != 0 or starts[-1] + counts[-1] != row_count:
                starts = np.concatenate(([0], np.cumsum(counts[:-1], dtype=np.int64)))

    ends = starts + counts
    event_row_starts = np.searchsorted(valid_rows, starts, side="left")
    event_row_ends = np.searchsorted(valid_rows, ends, side="left")
    selected_counts = event_row_ends - event_row_starts
    pair_counts = (
        np.where(selected_counts == 2, 1, 0)
        if exactly_two
        else selected_counts * (selected_counts - 1) // 2
    )
    pair_array = np.empty((int(pair_counts.sum()), 2), dtype=np.int64)
    event_array = np.empty(len(pair_array), dtype=np.int64)

    pair_start = 0
    for event_index, (row_start, row_end, pair_count) in enumerate(
        zip(event_row_starts, event_row_ends, pair_counts)
    ):
        if pair_count == 0:
            continue
        event_rows = valid_rows[row_start:row_end]
        first_indices, second_indices = np.triu_indices(len(event_rows), k=1)
        pair_end = pair_start + int(pair_count)
        pair_array[pair_start:pair_end, 0] = event_rows[first_indices]
        pair_array[pair_start:pair_end, 1] = event_rows[second_indices]
        event_array[pair_start:pair_end] = event_index
        pair_start = pair_end
    return pair_array, event_array


class H5EgammaDataset(Dataset):
    """
    PyTorch dataset for aligned particle and event data stored in HDF5 files.

    It supports feature selection, finite-value row filtering, deterministic
    sampling from optional mixed files, and batched reads through
    ``__getitems__``. Cell and track features are returned as
    ``(nodes, fields)`` tensors; other particle and eventwise features remain
    flat. Each item also contains target values and a domain label (0 for a
    main file, 1 for a mixed file).

    Arguments:
    - files (str or list of str or Path): Main HDF5 file path(s).

    Keywords:
    - y_source (str): Preferred source of the target fields. Default is "truth".
    - y_field (str or list of str or None): Target field name(s), or None for
      no target columns. Default is "pt".
    - fallback_source (str or None): The source of the fallback target variable. Default is None.
    - fallback_field (str or list of str or None): Position-matched target
      field alternatives used from ``fallback_source`` when a requested field
      is missing from both the preferred and fallback sources. Default is None.
    - exclude_fields (dict or None): Feature names mapped to field names to
      omit. Mutually exclusive with ``include_fields``.
    - exclude_features (list of str or None): Feature names to omit.
      Mutually exclusive with ``include_features``.
    - include_fields (dict or None): Feature names mapped to fields to keep.
      Features not listed retain all their fields.
    - include_features (list of str or None): Feature names to keep.
    - mix_files (str or list of str or Path or None): Additional HDF5 files
      to sample alongside the main files.
    - mixture_ratio (float or None): Fraction of selected rows drawn from the
      main files; must be between 0 and 1 and is required with ``mix_files``.
    - mixture_seed (int): Random seed for reproducibility when mixing datasets. Default is 0.
    - metadata_workers (int): Number of concurrent workers used to scan files during construction. Default is 8.
    - metadata_backend (str): Scanner backend: "auto", "thread", or "process". Default is "auto".
    - valid_fields (dict or None): Feature names mapped to fields whose values
      must be finite for a row to be included. Default is None.
    """
    def __init__(
        self,
        files : str | list[str] | Path | list[Path],
        y_source : str = "truth",
        y_field : str | list[str] = "pt",
        fallback_source : str | None = None,
        fallback_field : str | list[str] | None = None,
        exclude_fields : dict[str, list[str]] | None = None,
        exclude_features : list[str] | None = None,
        include_fields : dict[str, list[str]] | None = None,
        include_features : list[str] | None = None,
        mix_files : str | list[str] | Path | list[Path] | None = None,
        mixture_ratio : float | None = None,
        mixture_seed : int = 0,
        metadata_workers : int = 8,
        metadata_backend : str = "auto",
        valid_fields : dict[str, list[str]] | None = None,
    ):        
        if include_fields is not None and exclude_fields is not None:
            raise ValueError("Cannot specify both include_fields and exclude_fields.")
        if include_features is not None and exclude_features is not None:
            raise ValueError("Cannot specify both include_features and exclude_features.")
        if not isinstance(metadata_workers, int) or metadata_workers < 1:
            raise ValueError("metadata_workers must be a positive integer.")
        if metadata_backend not in {"auto", "thread", "process"}:
            raise ValueError('metadata_backend must be "auto", "thread", or "process".')
        if valid_fields is not None and not isinstance(valid_fields, dict):
            raise TypeError("valid_fields must be a dictionary of feature names to field lists.")
        normalized_valid_fields = {}
        for feature_name, fields in (valid_fields or {}).items():
            if not isinstance(feature_name, str):
                raise TypeError("valid_fields keys must be feature-name strings.")
            if isinstance(fields, str) or not isinstance(fields, (list, tuple)):
                raise TypeError(
                    f"valid_fields[{feature_name!r}] must be a list of field names."
                )
            if not all(isinstance(field, str) for field in fields):
                raise TypeError(
                    f"valid_fields[{feature_name!r}] must contain field-name strings."
                )
            normalized_valid_fields[feature_name] = list(fields)
        
        def as_paths(paths : str | Path | list[str] | list[Path]) -> list[Path]:
            """
            Convert a single path or a list of paths to a list of Path objects.

            Arguments:
            - paths (str, Path, or list of str/Path): The path(s) to convert.

            Returns:
            - list of Path: The converted path(s).
            """
            if isinstance(paths, (str, Path)):
                return [Path(paths)]
            return [Path(path) for path in paths]

        main_files = as_paths(files)
        mixed_files = as_paths(mix_files) if mix_files is not None else []
        self.files = main_files + mixed_files
        self.mix_files = mixed_files
        if self.mix_files and mixture_ratio is None:
            raise ValueError("mixture_ratio is required when mix_files is provided.")
        if not self.mix_files and mixture_ratio is not None:
            raise ValueError("mix_files is required when mixture_ratio is provided.")
        if mixture_ratio is not None and not 0 < mixture_ratio < 1:
            raise ValueError("mixture_ratio must be between 0 and 1.")
        self.mixture_ratio = mixture_ratio
        self.metadata_workers = metadata_workers
        self.metadata_backend = metadata_backend
        self.valid_fields = normalized_valid_fields
        self.file_labels = [0] * len(main_files) + [1] * len(mixed_files)
        self.y_source = y_source
        self.y_fields = [] if y_field is None else [y_field] if isinstance(y_field, str) else list(y_field)
        self.fallback_source = fallback_source
        self.fallback_field = (
            [] if fallback_field is None
            else [fallback_field] if isinstance(fallback_field, str)
            else list(fallback_field)
        )
        self.exclude_fields = _normalize_feature_fields(exclude_fields, "exclude_fields") or {}
        self.include_fields = _normalize_feature_fields(include_fields, "include_fields")
        self.valid_rows = []
        self.handles = {}
        self.lengths = []
        self.fields = []



        example_file = self.files[0]
        with h5py.File(example_file, "r") as h5_file:
            feature_names = list(h5_file.keys())
            feature_names.remove("eventwise") if "eventwise" in h5_file else None
            if self.y_fields:
                _resolve_target_fields(
                    h5_file,
                    self.y_source,
                    self.y_fields,
                    self.fallback_source,
                    self.fallback_field,
                )
            feature_names.remove("truth") if "truth" in h5_file else None

            if include_features is not None:
                feature_names = [name for name in feature_names if name in include_features]

            self.features = [name for name in feature_names if name not in exclude_features] if exclude_features != None else feature_names
            self.features = (
                [name for name in ("cells", "tracks") if name in self.features]
                + [name for name in self.features if name not in {"cells", "tracks"}]
            )

            self._field_names = {}
            self._field_widths = {}
            for feature in self.features:
                field_names = self._selected_field_names(
                    feature, _field_names(h5_file[feature])
                )
                self._field_names[feature] = list(field_names)
                self._field_widths[feature] = {
                    name: _field_width(h5_file[feature], name)
                    for name in field_names
                }

            self._field_names["eventwise"] = self._selected_field_names(
                "eventwise", _field_names(h5_file["eventwise"])
            )
            self._field_widths["eventwise"] = {
                name: _field_width(h5_file["eventwise"], name)
                for name in self._field_names["eventwise"]
            }

        # Mixed datasets can contain fields that are absent from some files.
        # Keep one stable layout and represent a missing field as NaN.
        for path in self.files[1:]:
            with h5py.File(path, "r") as h5_file:
                for feature in [*self.features, "eventwise"]:
                    if feature not in h5_file:
                        continue
                    for name in _field_names(h5_file[feature]):
                        if name in self._field_names[feature]:
                            continue
                        if name not in self._selected_field_names(feature, [name]):
                            continue
                        self._field_names[feature].append(name)
                        self._field_widths[feature][name] = _field_width(
                            h5_file[feature], name
                        )

        self._node_counts = {}
        for feature in ("cells", "tracks"):
            widths = list(self._field_widths.get(feature, {}).values())
            if len(set(widths)) > 1:
                raise ValueError(
                    f"All {feature} fields must have the same node count; "
                    f"found widths {widths}."
                )
            self._node_counts[feature] = widths[0] if widths else 0

        self.fields = []
        for feature in [*self.features, "eventwise"]:
            for name in self._field_names[feature]:
                width = self._field_widths[feature][name]
                suffix = "" if width == 1 else "_"
                self.fields.extend(
                    f"{feature}_{name}{suffix}{i}" if width > 1 else f"{feature}_{name}"
                    for i in range(width)
                )

        # Processes avoid the HDF5 global lock that can serialize threaded reads.
        backend = self.metadata_backend
        if backend == "auto":
            backend = "process" if os.name != "nt" else "thread"
        executor_class = (
            ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
        )
        scan_args = (
            self.files,
            [feature_names] * len(self.files),
            [self.y_source] * len(self.files),
            [self.y_fields] * len(self.files),
            [self.fallback_source] * len(self.files),
            [self.fallback_field] * len(self.files),
            [self.valid_fields] * len(self.files),
        )
        with executor_class(max_workers=min(self.metadata_workers, len(self.files))) as executor:
            scanned_files = executor.map(
                _scan_h5_file_rows,
                *scan_args,
            )
            for valid_rows in scanned_files:
                self.lengths.append(len(valid_rows))
                self.valid_rows.append(valid_rows)

        if self.mix_files:
            self._apply_mixture(mixture_ratio, mixture_seed)

        self.offsets = np.concatenate(([0], np.cumsum(self.lengths)))

    def _scan_file_rows(self, path : str | Path, feature_names : list[str]) -> np.ndarray:
        """Return the valid row indices for one file during construction."""
        return _scan_h5_file_rows(
            path,
            feature_names,
            self.y_source,
            self.y_fields,
            self.fallback_source,
            self.fallback_field,
            self.valid_fields,
        )

    def __getstate__(self) -> dict[str, object]:
        """
        Get the state of the dataset for pickling. This method is used to prepare the dataset for serialization, ensuring that file handles and caches are not included in the serialized state.

        Returns:
        - dict: A dictionary representing the state of the dataset, excluding file handles and caches.
        """
        state = self.__dict__.copy()
        state["handles"] = {}
        state["eventwise_cache"] = {}
        state["eventwise_features_cache"] = {}
        state["eventwise_first_indices_cache"] = {}
        state["eventwise_metadata_cache"] = {}
        return state

    def _get_handle(self, file_index : int) -> h5py.File:
        """
        Get the HDF5 file handle for a given file index. If the handle does not exist, it opens the file and stores the handle.

        Arguments:
        - file_index (int): The index of the file for which to get the handle.

        Returns:
        - h5py.File: The HDF5 file handle.
        """
        if not 0 <= file_index < len(self.files):
            raise IndexError(
                f"Dataset file index {file_index} is out of range for "
                f"{len(self.files)} files; offsets={self.offsets.tolist()}"
            )
        if file_index not in self.handles:
            self.handles[file_index] = h5py.File(self.files[file_index], "r")
        return self.handles[file_index]

    def _global_file_index(self, index : int, offsets : ArrayLike | None = None) -> int:
        """
        Find the file index corresponding to a given global index across all files. This method uses the offsets of the dataset to determine which file contains the data for the specified index.

        Arguments:
        - index (int): The global index for which to find the corresponding file index.
        - offsets (array_like, optional): The offsets of the dataset. If not provided, the dataset's own offsets will be used.

        Returns:
        - int: The file index corresponding to the given global index.
        """
        offsets = self.offsets if offsets is None else offsets
        index = int(index)
        if index < 0 or index >= int(offsets[-1]):
            raise IndexError(
                f"Dataset index {index} is out of range for length {int(offsets[-1])}"
            )
        return int(np.searchsorted(offsets, index, side="right") - 1)

    def _apply_mixture(self, mixture_ratio : float, mixture_seed : int) -> None:
        """
        Apply a mixture of the main dataset and the mixed dataset based on the specified mixture ratio. This method selects rows from both datasets according to the mixture ratio and updates the valid rows and lengths accordingly.

        Arguments:
        - mixture_ratio (float): The ratio of the main dataset to the mixed dataset.
        - mixture_seed (int): The seed for the random number generator used to select rows.
        """
        source_rows = [
            np.concatenate([
                self.valid_rows[file_index]
                for file_index, label in enumerate(self.file_labels)
                if label == source_label
            ])
            for source_label in (0, 1)
        ]
        source_file_indices = [
            np.concatenate([
                np.full(len(self.valid_rows[file_index]), file_index, dtype=np.int64)
                for file_index, label in enumerate(self.file_labels)
                if label == source_label
            ])
            for source_label in (0, 1)
        ]

        source_counts = [len(rows) for rows in source_rows]
        total_count = int(min(
            source_counts[0] / mixture_ratio,
            source_counts[1] / (1 - mixture_ratio),
        ))
        if total_count == 0:
            raise ValueError("The requested mixture has no valid rows in one of the sources.")

        source_0_count = int(round(total_count * mixture_ratio))
        source_1_count = total_count - source_0_count
        rng = np.random.default_rng(mixture_seed)
        selected = []
        for rows, file_indices, count in zip(source_rows, source_file_indices, (source_0_count, source_1_count)):
            selected_indices = rng.choice(len(rows), size=count, replace=False)
            selected.extend(zip(file_indices[selected_indices], rows[selected_indices]))

        selected_by_file = {file_index: [] for file_index in range(len(self.files))}
        for file_index, local_index in selected:
            selected_by_file[int(file_index)].append(int(local_index))
        self.valid_rows = [
            np.sort(np.asarray(selected_by_file[file_index], dtype=np.int64))
            for file_index in range(len(self.files))
        ]
        self.lengths = [len(rows) for rows in self.valid_rows]

    #Finds the total length of the dataset by summing the lengths of all files. (Cumsum has already been calculated)
    def __len__(self) -> int:
        """
        Get the total length of the dataset by summing the lengths of all files. This method returns the total number of valid rows across all files in the dataset.

        Returns:
        - int: The total length of the dataset.
        """
        return int(self.offsets[-1])

    #Finds the file and row index corresponding to a given global index across all files.
    def _get_file_and_row(self, index : int) -> tuple[int, h5py.File, int]:
        """
        Get the file index and local row index corresponding to a given global index across all files. This method uses the dataset's offsets to determine which file contains the data for the specified global index and calculates the local row index within that file.

        Arguments:
        - index (int): The global index for which to find the corresponding file index.

        Returns:
        - tuple: A tuple containing the file index, the file handle, and the local row index.
        """
        file_index = self._global_file_index(index)
        filtered_index = int(index - self.offsets[file_index])
        local_index = int(self.valid_rows[file_index][filtered_index])
        return file_index, self._get_handle(file_index), local_index

    def _selected_field_names(self, feature_name : str, field_names : list[str]) -> list[str]:
        """
        Get the names of the fields that should be included in the dataset based on the feature name and the list of available field names.

        Arguments:
        - feature_name (str): The name of the feature (e.g., "eventwise", "truth").
        - field_names (list): A list of available field names.

        Returns:
        - list: A list of field names that should be included in the dataset.
        """
        excluded = set(self.exclude_fields.get(feature_name, set()))

        if self.include_fields is not None:
            included = self.include_fields.get(feature_name)
            if included is not None:
                return [name for name in field_names if name in included and name not in excluded]
        return [name for name in field_names if name not in excluded]

    def _read_target(self, h5_file : h5py.File, indices : ArrayLike) -> np.ndarray:
        """
        Read target columns for the requested row indices.

        Fields are resolved independently against the preferred and fallback
        sources. ``indices`` are applied directly to the selected source;
        callers must provide event indices when reading eventwise targets.

        Arguments:
        - h5_file (h5py.File): The HDF5 file from which to read the target variable.
        - indices (array-like): The indices of the rows to read.

        Returns:
        - numpy.ndarray: A two-dimensional float32 array with one column per
          requested target field.
        """
        target_sources, target_fields = _resolve_target_source_and_fields(
            h5_file,
            self.y_source,
            self.y_fields,
            self.fallback_source,
            self.fallback_field,
        )
        values = [
            np.asarray(
                h5_file[source][field][indices],
                dtype=np.float32,
            )
            for source, field in zip(target_sources, target_fields)
        ]
        return np.stack(values, axis=-1)

    #Converts a structured row to a flat array using the same field selection as the header.
    def _structured_to_array(
        self, rows: np.ndarray | np.void | dict[str, np.ndarray], feature_name: str
    ) -> np.ndarray:
        """
        Convert a structured row to a flat array using the same field selection as the header. This method retrieves the values of the specified fields from the structured rows and concatenates them into a single flat array.

        Arguments:
        - rows (ndarray): The structured rows to convert.
        - feature_name (str): The name of the feature (e.g., "eventwise", "truth") for which to retrieve the field names.

        Returns:
        - numpy.ndarray: A flat array containing the values of the specified fields from the structured rows.
        """
        available_names = _field_names(rows)
        names = self._field_names.get(
            feature_name, self._selected_field_names(feature_name, available_names)
        )
        values = []
        for name in names:
            if name in available_names:
                values.append(np.asarray(rows[name], dtype=np.float32).reshape(-1))
            else:
                values.append(np.full(self._field_widths[feature_name][name], np.nan, dtype=np.float32))
        return np.concatenate(values) if values else np.empty(0, dtype=np.float32)

    def _separate_particle_features(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split flattened features and arrange cells/tracks as node sequences."""
        feature_blocks = {}
        offset = 0
        for feature_name in self.features:
            width = sum(self._field_widths[feature_name].values())
            feature_blocks[feature_name] = features[offset:offset + width]
            offset += width

        if offset != features.numel():
            raise ValueError(
                f"Feature layout has width {offset}, but the particle vector "
                f"has width {features.numel()}."
            )

        empty = features.new_empty((0,))
        cell_values = feature_blocks.pop("cells", empty)
        track_values = feature_blocks.pop("tracks", empty)
        other_features = torch.cat(list(feature_blocks.values())) if feature_blocks else empty

        def as_node_sequence(feature_name: str, values: torch.Tensor) -> torch.Tensor:
            field_count = len(self._field_names.get(feature_name, ()))
            node_count = self._node_counts[feature_name]
            if not field_count:
                return values.new_empty((0, 0))
            return values.reshape(field_count, node_count).transpose(0, 1).contiguous()

        cell_features = as_node_sequence("cells", cell_values)
        track_features = as_node_sequence("tracks", track_values)
        return cell_features, track_features, other_features

    def _eventwise_feature_matrix(
        self, eventwise: np.ndarray | dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Create a feature matrix from the eventwise data. This method retrieves the values of the specified eventwise fields and concatenates them into a single feature matrix.

        Arguments:
        - eventwise (numpy.ndarray): The eventwise data from which to create the feature matrix.

        Returns:
        - numpy.ndarray: A feature matrix containing the values of the specified eventwise fields.
        """
        available_names = _field_names(eventwise)
        row_count = _row_count(eventwise)
        names = self._field_names.get(
            "eventwise",
            self._selected_field_names("eventwise", available_names),
        )
        if not names:
            return np.empty((row_count, 0), dtype=np.float32)
        return np.concatenate(
            [
                (
                    np.asarray(eventwise[name], dtype=np.float32).reshape(row_count, -1)
                    if name in available_names
                    else np.full(
                        (row_count, self._field_widths["eventwise"][name]),
                        np.nan,
                        dtype=np.float32,
                    )
                )
                for name in names
            ],
            axis=1,
        )

    def _eventwise_first_indices(
        self,
        eventwise: np.ndarray | np.void | dict[str, np.ndarray],
        row_count: int | None = None,
    ) -> np.ndarray:
        """
        Get the first indices of each event in the eventwise data.

        Arguments:
        - eventwise (numpy.ndarray): The eventwise data from which to get the first indices.
        - row_count (int, optional): The total number of rows in the dataset.

        Returns:
        - numpy.ndarray: An array of the first indices of each event.
        """
        counts = self._eventwise_counts(eventwise)
        field = _event_start_field(_field_names(eventwise))

        if field is not None:
            starts = np.asarray(eventwise[field], dtype=np.int64)
            ends = starts + counts
            if row_count is None:
                return starts
            if starts.size and starts[0] != 0:
                shifted_starts = starts - starts[0]
                shifted_ends = shifted_starts + counts
                if shifted_ends[-1] == row_count and np.all(
                    shifted_starts[1:] == shifted_ends[:-1]
                ):
                    return shifted_starts
            elif starts.size and ends[-1] == row_count and np.all(
                starts[1:] == ends[:-1]
            ):
                return starts

        # Some files store absolute or otherwise non-local first indices. The
        # feature datasets are packed locally, so cumulative counts are the
        # correct row mapping when explicit indices fail validation.
        return np.concatenate(([0], np.cumsum(counts[:-1], dtype=np.int64)))

    def _get_eventwise_first_indices(
        self,
        file_index: int,
        h5_file: h5py.File,
        eventwise: np.ndarray | dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Get the first indices of each event in the eventwise data for a specific file. This method caches the first indices for each file to avoid redundant calculations.

        Arguments:
        - file_index (int): The index of the file for which to get the first indices.
        - h5_file (h5py.File): The HDF5 file from which to read the eventwise data.
        - eventwise (numpy.ndarray): The eventwise data from which to get the first indices.

        Returns:
        - numpy.ndarray: An array of the first indices of each event for the specified file.
        """
        if not hasattr(self, "eventwise_first_indices_cache"):
            self.eventwise_first_indices_cache = {}
        if file_index not in self.eventwise_first_indices_cache:
            row_count = _feature_length(h5_file[self.features[0]])
            self.eventwise_first_indices_cache[file_index] = (
                self._eventwise_first_indices(eventwise, row_count)
            )
        return self.eventwise_first_indices_cache[file_index]

    def _get_eventwise_metadata(self, file_index : int, h5_file : h5py.File) -> tuple[np.ndarray, np.ndarray, str]:
        """
        Get the metadata for the eventwise data for a specific file. This method caches the metadata for each file to avoid redundant calculations.

        Arguments:
        - file_index (int): The index of the file for which to get the metadata.
        - h5_file (h5py.File): The HDF5 file from which to read the eventwise data.

        Returns:
        - tuple: A tuple containing the first indices, counts, and count field for the specified file.
        """
        if not hasattr(self, "eventwise_metadata_cache"):
            self.eventwise_metadata_cache = {}
        if file_index not in self.eventwise_metadata_cache:
            eventwise_dataset = h5_file["eventwise"]
            field_names = _field_names(eventwise_dataset)
            count_field = _event_count_field(field_names)
            counts = np.asarray(eventwise_dataset[count_field][:], dtype=np.int64)
            start_field = _event_start_field(field_names)
            if start_field is not None:
                starts = np.asarray(eventwise_dataset[start_field][:], dtype=np.int64)
            else:
                starts = np.concatenate(([0], np.cumsum(counts[:-1], dtype=np.int64)))
            row_count = _feature_length(h5_file[self.features[0]])
            if starts.size and starts[0] != 0:
                shifted = starts - starts[0]
                if shifted[-1] + counts[-1] == row_count and np.all(
                    shifted[1:] == shifted[:-1] + counts[:-1]
                ):
                    starts = shifted
            if not starts.size or starts[0] != 0 or starts[-1] + counts[-1] != row_count:
                starts = np.concatenate(([0], np.cumsum(counts[:-1], dtype=np.int64)))
            self.eventwise_metadata_cache[file_index] = (
                starts,
                counts,
                count_field,
            )
        return self.eventwise_metadata_cache[file_index]

    def _read_eventwise_rows(
        self, h5_file: h5py.File, event_indices: ArrayLike
    ) -> np.ndarray | dict[str, np.ndarray]:
        """
        Read the eventwise rows from the specified HDF5 file for the given event indices. This method retrieves the rows corresponding to the specified event indices from the eventwise dataset.

        Arguments:
        - h5_file (h5py.File): The HDF5 file from which to read the eventwise rows.
        - event_indices (array-like): The indices of the events for which to read the rows.

        Returns:
        - numpy.ndarray: An array containing the eventwise rows for the specified event indices.
        """
        event_indices = np.asarray(event_indices, dtype=np.int64)
        eventwise_dataset = h5_file["eventwise"]
        return _read_feature_rows(eventwise_dataset, event_indices)

    def _eventwise_counts(
        self, eventwise: np.ndarray | np.void | dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Find the counts of particles for each event in the eventwise data. This method retrieves the counts of particles (e.g., number of electrons, muons, or taus) for each event from the eventwise dataset.

        Arguments:
        - eventwise (numpy.ndarray): The eventwise data from which to get the counts.

        Returns:
        - numpy.ndarray: An array containing the counts of particles for each event.
        """
        count_field = _event_count_field(_field_names(eventwise))
        return np.asarray(eventwise[count_field], dtype=np.int64)

    #Tries to read aligned rows in few contiguous slices if possible, otherwise reads them individually. Returns the rows and the sort order of the indices.
    def _read_aligned_rows(
        self,
        h5_file : h5py.File,
        indices : ArrayLike,
        include_target : bool = True,
        prefer_contiguous_span : bool = True,
        read_features : bool = True,
    ) -> tuple[
        dict[str, np.ndarray | dict[str, np.ndarray]], np.ndarray, np.ndarray
    ]:
        """
        Read feature and target rows in sorted index order.

        Contiguous spans or runs are used when possible. The returned sort
        order lets the caller restore the input order.

        Arguments:
        - h5_file (h5py.File): The HDF5 file from which to read the rows.
        - indices (array-like): The indices of the rows to read.
        - include_target (bool, optional): Whether to include the target values in the returned data.
        - prefer_contiguous_span (bool, optional): Whether to prefer reading contiguous spans of rows.
        - read_features (bool, optional): Whether to read feature rows. Set to False for target-only reads.

        Returns:
        - tuple: ``(rows, targets, sort_order)``. ``rows`` maps each feature
          name to its structured array (or is empty when features are skipped),
          ``targets`` is a float32 array, and ``sort_order`` is the permutation
          used to sort ``indices``. Structured datasets return structured
          arrays; dictionary datasets return field-name-to-array mappings.
        """
        indices = np.asarray(indices, dtype=np.int64)
        target_sources, target_fields = _resolve_target_source_and_fields(
            h5_file,
            self.y_source,
            self.y_fields,
            self.fallback_source,
            self.fallback_field,
        )
        sort_order = np.argsort(indices)
        sorted_indices = indices[sort_order]

        if prefer_contiguous_span and len(sorted_indices):
            first = int(sorted_indices[0])
            last = int(sorted_indices[-1]) + 1
            relative_indices = sorted_indices - first
            span_size = last - first
            if span_size <= max(len(sorted_indices) * 16, len(sorted_indices) + 1024):
                rows = (
                    {
                        name: _take_feature_rows(
                            _read_feature_rows(h5_file[name], slice(first, last)),
                            relative_indices,
                        )
                        for name in self.features
                    }
                    if read_features
                    else {}
                )
                if not include_target or not target_fields:
                    target = np.empty(
                        (len(sorted_indices), 0), dtype=np.float32
                    )
                else:
                    target = np.stack(
                        [
                            np.zeros(len(sorted_indices), dtype=np.float32)
                            if source == "eventwise"
                            else np.asarray(
                                h5_file[source][field][first:last][relative_indices],
                                dtype=np.float32,
                            )
                            for source, field in zip(target_sources, target_fields)
                        ],
                        axis=-1,
                    )
                return rows, target, sort_order
            else:
                print("Warning: Contiguous span of rows is too large, reverting to individual reads. This is excrutiatingly slow and should be avoided. Consider using a smaller batch size or filtering the dataset to reduce the number of rows read at once.")

        runs = np.flatnonzero(np.diff(sorted_indices) > 1) + 1
        run_starts = np.r_[0, runs]
        run_ends = np.r_[runs, len(sorted_indices)]
        use_slices = len(run_starts) <= max(1, len(sorted_indices) // 2)

        if not include_target:
            return (
                (
                    {
                        name: _read_feature_rows(h5_file[name], sorted_indices)
                        for name in self.features
                    }
                    if read_features
                    else {}
                ),
                np.empty((len(sorted_indices), 0), dtype=np.float32),
                sort_order,
            )

        #Reverts to reading individual rows if the number of contiguous slices is too high, otherwise reads them in slices.
        if not use_slices:
            if not include_target or not target_fields:
                target = np.empty((len(sorted_indices), 0), dtype=np.float32)
            else:
                target = np.stack(
                    [
                        np.zeros(len(sorted_indices), dtype=np.float32)
                        if source == "eventwise"
                        else np.asarray(
                            h5_file[source][field][sorted_indices], dtype=np.float32
                        )
                        for source, field in zip(target_sources, target_fields)
                    ],
                    axis=-1,
                )
            return (
                {
                    name: _read_feature_rows(h5_file[name], sorted_indices)
                    for name in self.features
                }
                if read_features
                else {},
                target,
                sort_order,
            )

        #This part takes care of the contigous reads. Reading a batch of 32 rows in one go reduces computation from 8s to 0.2s
        rows = {name: [] for name in self.features} if read_features else {}
        target = []
        for start, end in zip(run_starts, run_ends):
            first = int(sorted_indices[start])
            last = int(sorted_indices[end - 1]) + 1
            relative_indices = sorted_indices[start:end] - first
            contiguous = np.array_equal(
                relative_indices,
                np.arange(len(relative_indices), dtype=np.int64),
            )
            if read_features:
                for name in self.features:
                    if contiguous:
                        rows[name].append(
                            _read_feature_rows(h5_file[name], slice(first, last))
                        )
                    else:
                        rows[name].append(
                            _take_feature_rows(
                                _read_feature_rows(
                                    h5_file[name], slice(first, last)
                                ),
                                relative_indices,
                            )
                        )
            if include_target and target_fields:
                target.append(
                    np.stack(
                        [
                            np.zeros(end - start, dtype=np.float32)
                            if source == "eventwise"
                            else np.asarray(
                                h5_file[source][field][first:last]
                                if contiguous
                                else h5_file[source][field][first:last][relative_indices],
                                dtype=np.float32,
                            )
                            for source, field in zip(target_sources, target_fields)
                        ],
                        axis=-1,
                    )
                )
        if not include_target or not target_fields:
            return (
                {
                    name: _concatenate_feature_rows(rows[name])
                    for name in self.features
                }
                if read_features
                else {},
                np.empty((len(sorted_indices), 0), dtype=np.float32),
                sort_order,
            )
        return (
            {
                name: _concatenate_feature_rows(rows[name])
                for name in self.features
            }
            if read_features
            else {},
            np.concatenate(target),
            sort_order,
        )

    #This function groups a single data row into a torch tensor of features and a torch tensor of the target variable. It can also read the h5 file if no data is set yet.
    def _read_one(
        self, 
        h5_file : h5py.File, 
        local_index : int,
        eventwise : np.ndarray | dict[str, np.ndarray] | None = None, 
        first_indices : ArrayLike | None = None, 
        rows : dict | None = None, 
        target : ArrayLike | None = None, 
        eventwise_features : dict | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Read one particle row and its corresponding eventwise features.

        Arguments:
        - h5_file (h5py.File): The HDF5 file from which to read the data row.
        - local_index (int): The local index of the row to read within the HDF5 file.

        Keywords:        
        - eventwise (ndarray): The eventwise data to use for reading the row. If not provided, it will be read from the HDF5 file.
        - first_indices (array-like): The first indices of each event in the eventwise data. If not provided, it will be calculated from the eventwise data.
        - rows (dict): A dictionary of pre-read rows for the features. If not provided, the rows will be read from the HDF5 file.
        - target (array-like): The target variable values for the row. If not provided, they will be read from the HDF5 file.
        - eventwise_features (dict): A dictionary of pre-read eventwise features for the events. If not provided, they will be read from the HDF5 file.

        Returns:
        - tuple: ``(features, eventwise_features, target)`` as torch tensors.
        """
        if eventwise is None:
            eventwise = _read_feature_rows(h5_file["eventwise"], slice(None))

        if first_indices is None:
            first_indices = self._eventwise_first_indices(
                eventwise, _feature_length(h5_file[self.features[0]])
            )

        event_index = int(np.searchsorted(first_indices, local_index, side="right") - 1)
        if event_index < 0:
            raise IndexError(f"Egamma row {local_index} is not covered by eventwise")
        event_end = first_indices[event_index] + self._eventwise_counts(eventwise)[event_index]
        if local_index >= event_end:
            raise IndexError(f"Egamma row {local_index} is not covered by eventwise")

        if rows is None:
            rows = {
                name: _read_feature_rows(h5_file[name], local_index)
                for name in self.features
            }

        feature_arrays = [
            self._structured_to_array(rows[name], name)
            for name in self.features
        ]

        if eventwise_features is None:
            eventwise_features = self._structured_to_array(
                _take_feature_rows(eventwise, event_index), "eventwise"
            )
        elif isinstance(eventwise_features, dict):
            eventwise_features = eventwise_features.setdefault(
                event_index,
                self._structured_to_array(
                    _take_feature_rows(eventwise, event_index), "eventwise"
                ),
            )
        else:
            eventwise_features = eventwise_features[event_index]

        features = np.concatenate(feature_arrays)
        
               
        target_sources, target_fields = _resolve_target_source_and_fields(
            h5_file,
            self.y_source,
            self.y_fields,
            self.fallback_source,
            self.fallback_field,
        )
        if target is None and target_fields:
            target = np.asarray(
                [
                    h5_file[source][field][
                        event_index if source == "eventwise" else local_index
                    ]
                    for source, field in zip(target_sources, target_fields)
                ],
                dtype=np.float32,
            )
        elif target is None:
            target = np.empty(0, dtype=np.float32)
        return torch.from_numpy(features), torch.from_numpy(eventwise_features), torch.tensor(target)
    
    #Depreciated single row read function. Torch dataloader will call __getitems__ instead of this function.
    def __getitem__(
        self, index: int
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor,
    ]:
        """
        Retrieve one row and return its features, target, and domain label.

        Arguments:
        - index (int): The global index of the data row to retrieve.

        Returns:
        - tuple: ``(cell_features[nodes, fields],
          track_features[nodes, fields], other_particle_features,
          eventwise_features, target, domain_target)``.
        """
        file_index, h5_file, local_index = self._get_file_and_row(index)
        features, eventwise_features, target = self._read_one(h5_file, local_index)
        cell_features, track_features, other_features = (
            self._separate_particle_features(features)
        )
        domain_target = torch.tensor(
            self.file_labels[file_index],
            dtype=torch.float32,
        )
        return (
            cell_features,
            track_features,
            other_features,
            eventwise_features,
            target,
            domain_target,
        )

    #Main read function for the fully batched dataset. It groups the indices by file, reads the aligned rows in batches, and returns a list of feature-target pairs.
    def __getitems__(
        self,
        indices : list[int],
        include_target : bool = True,
        target_only : bool = False,
    ) -> list[tuple[torch.Tensor, ...]] | list[torch.Tensor]:
        """
        Retrieve multiple rows with grouped, batched HDF5 reads.

        Arguments:
        - indices (list): The global indices of the data rows to retrieve.

        Keywords:
        - include_target (bool): Whether to read target values. Targets are
          also skipped when ``skip_target_reads`` is set on the dataset.
        - target_only (bool): Whether to return only target tensors and skip
          feature reads.

        Returns:
        - list: When ``target_only`` is True, a list of target tensors;
          otherwise a list of ``(cell_features[nodes, fields],
          track_features[nodes, fields],
          other_particle_features, eventwise_features, target, domain_target)``
          tuples.
        """
        include_target = include_target and not getattr(
            self, "skip_target_reads", False
        )
        indices = list(indices)
        grouped = {}
        for output_position, index in enumerate(indices):
            file_index = self._global_file_index(index)
            filtered_index = int(index - self.offsets[file_index])
            local_index = int(self.valid_rows[file_index][filtered_index])
            grouped.setdefault(file_index, []).append((output_position, local_index))

        if not hasattr(self, "eventwise_cache"):
            self.eventwise_cache = {}
        if not hasattr(self, "eventwise_features_cache"):
            self.eventwise_features_cache = {}

        batch = [None] * len(indices)
        for file_index, positions in grouped.items():
            h5_file = self._get_handle(file_index)
            local_indices = np.array([local_index for _, local_index in positions])
            target_sources, target_fields = _resolve_target_source_and_fields(
                h5_file,
                self.y_source,
                self.y_fields,
                self.fallback_source,
                self.fallback_field,
            )
            if target_only and "eventwise" not in target_sources:
                _, targets, sort_order = self._read_aligned_rows(
                    h5_file,
                    local_indices,
                    include_target=True,
                    prefer_contiguous_span=True,
                    read_features=False,
                )
                for sorted_position, original_position in enumerate(np.argsort(sort_order)):
                    batch[positions[original_position][0]] = torch.from_numpy(
                        np.asarray(targets[sorted_position], dtype=np.float32)
                    )
                continue

            first_indices, counts, count_field = self._get_eventwise_metadata(
                file_index, h5_file
            )
            start_field = _event_start_field(
                _field_names(h5_file["eventwise"])
            )
            eventwise = {count_field: counts}
            if start_field is not None:
                eventwise[start_field] = first_indices
            rows, target, sort_order = self._read_aligned_rows(
                h5_file,
                local_indices,
                include_target=True if target_only else include_target,
                read_features=not target_only,
            )
            sorted_indices = np.sort(local_indices)
            event_indices = np.searchsorted(first_indices, sorted_indices, side="right") - 1
            if target_only:
                eventwise_columns = [
                    index for index, source in enumerate(target_sources)
                    if source == "eventwise"
                ]
                if eventwise_columns:
                    eventwise_rows = self._read_eventwise_rows(
                        h5_file, np.unique(event_indices)
                    )
                    selected_eventwise_rows = [
                        _take_feature_rows(eventwise_rows, position)
                        for position in range(len(np.unique(event_indices)))
                    ]
                    eventwise_targets = {
                        int(event_index): np.asarray(
                            [
                                selected_eventwise_rows[position][field]
                                for source, field in zip(target_sources, target_fields)
                                if source == "eventwise"
                            ],
                            dtype=np.float32,
                        )
                        for position, event_index in enumerate(np.unique(event_indices))
                    }
                    target[:, eventwise_columns] = np.stack(
                        [
                            eventwise_targets[int(event_index)]
                            for event_index in event_indices
                        ],
                        axis=0,
                    )
                for sorted_position, original_position in enumerate(np.argsort(sort_order)):
                    batch[positions[original_position][0]] = torch.from_numpy(
                        np.asarray(target[sorted_position], dtype=np.float32)
                    )
                continue
            unique_event_indices = np.unique(event_indices)
            eventwise_rows = self._read_eventwise_rows(h5_file, unique_event_indices)
            eventwise_columns = [
                index for index, source in enumerate(target_sources)
                if source == "eventwise"
            ]
            if eventwise_columns:
                selected_eventwise_rows = _take_feature_rows(
                    eventwise_rows,
                    np.searchsorted(unique_event_indices, event_indices),
                )
                target[:, eventwise_columns] = np.stack(
                    [
                        selected_eventwise_rows[field]
                        for source, field in zip(target_sources, target_fields)
                        if source == "eventwise"
                    ],
                    axis=-1,
                )
            cached_eventwise_features = {
                int(event_index): self._structured_to_array(
                    _take_feature_rows(eventwise_rows, position), "eventwise"
                )
                for position, event_index in enumerate(unique_event_indices)
            }

            for sorted_position, original_position in enumerate(np.argsort(sort_order)):
                features, row_eventwise_features, target_value = self._read_one(
                    h5_file,
                    int(sorted_indices[sorted_position]),
                    eventwise,
                    first_indices,
                    {
                        name: _take_feature_rows(rows[name], sorted_position)
                        for name in rows
                    },
                    target[sorted_position],
                    cached_eventwise_features,
                )
                cell_features, track_features, other_features = (
                    self._separate_particle_features(features)
                )
                batch[positions[original_position][0]] = (
                    cell_features,
                    track_features,
                    other_features,
                    row_eventwise_features,
                    target_value,
                    torch.tensor(
                        self.file_labels[file_index],
                        dtype=torch.float32,
                    ),
                )

        return batch
    
    #Closes all open file handles and clears the handles dictionary to free up resources.
    def close(self):
        """
        Close all open file handles and clear the handles dictionary to free up resources. This method should be called when the dataset is no longer needed to ensure that all file handles are properly closed.
        """
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


class H5EgammaDatasetWrapper(Dataset):
    """
    A cheap view over an existing H5EgammaDataset.

    The parent dataset performs all file scanning and HDF5 reads. This wrapper
    only selects feature columns and target columns from the parent's outputs.

    Arguments:
    - dataset (H5EgammaDataset): Parent dataset to wrap.

    Keywords:
    - y_field (str or list of str or None): Subset of the parent's target
      fields to return. Defaults to all parent targets.
    - exclude_fields (dict or None): Feature names mapped to fields to omit.
    - exclude_features (list of str or None): Feature groups to omit.
    """

    def __init__(
        self,
        dataset: H5EgammaDataset,
        y_field: str | list[str] | None = None,
        exclude_fields: dict[str, list[str]] | None = None,
        exclude_features: list[str] | None = None,
    ):
        self.dataset = dataset
        self.y_source = dataset.y_source
        self.fallback_source = dataset.fallback_source
        self.fallback_field = list(dataset.fallback_field)
        self.file_labels = dataset.file_labels
        self.features = list(dataset.features)
        self.exclude_features = set(exclude_features or [])

        normalized_exclude_fields = _normalize_feature_fields(
            exclude_fields, "exclude_fields"
        ) or {}
        unknown_features = self.exclude_features.difference(self.features)
        unknown_features.update(
            feature_name
            for feature_name in normalized_exclude_fields
            if feature_name not in self.features and feature_name != "eventwise"
        )
        if unknown_features:
            raise ValueError(
                f"Wrapper feature filters reference unavailable features: "
                f"{sorted(unknown_features)}"
            )

        parent_y_fields = list(dataset.y_fields)
        requested_y_fields = (
            parent_y_fields
            if y_field is None
            else [y_field] if isinstance(y_field, str) else list(y_field)
        )
        missing_y_fields = [
            field for field in requested_y_fields if field not in parent_y_fields
        ]
        if missing_y_fields:
            raise ValueError(
                f"Wrapper y_field contains fields not present in the parent dataset: "
                f"{missing_y_fields}"
            )
        self.y_fields = requested_y_fields
        self._target_indices = [
            parent_y_fields.index(field) for field in requested_y_fields
        ]

        self._is_pair_dataset = hasattr(dataset, "pair_offsets")
        feature_indices = []
        cell_feature_indices = []
        track_feature_indices = []
        other_feature_indices = []
        feature_group_indices = {"cells": 0, "tracks": 0, "other": 0}
        eventwise_indices = []
        self.fields = []
        for index, field_name in enumerate(dataset.fields):
            prefix, feature_name, field = self._split_field_name(field_name)
            feature_group_index = None
            if feature_name != "eventwise" and not self._is_pair_dataset:
                feature_group = (
                    feature_name if feature_name in {"cells", "tracks"} else "other"
                )
                feature_group_index = feature_group_indices[feature_group]
                feature_group_indices[feature_group] += 1
            if feature_name in self.exclude_features:
                continue
            excluded_fields = normalized_exclude_fields.get(feature_name, set())
            if any(
                field == excluded
                or field.startswith(f"{excluded}_")
                for excluded in excluded_fields
            ):
                continue
            if feature_name == "eventwise":
                eventwise_indices.append(
                    sum(
                        1
                        for parent_field in dataset.fields[:index]
                        if parent_field.startswith("eventwise_")
                    )
                )
            elif self._is_pair_dataset:
                feature_indices.append((
                    prefix,
                    sum(
                        1
                        for parent_field in dataset.fields[:index]
                        if parent_field.startswith(f"{prefix}_")
                    ),
                ))
            else:
                feature_index = sum(
                    1
                    for parent_field in dataset.fields[:index]
                    if not parent_field.startswith("eventwise_")
                )
                feature_indices.append(feature_index)
                feature_index_groups = {
                    "cells": cell_feature_indices,
                    "tracks": track_feature_indices,
                    "other": other_feature_indices,
                }
                feature_index_groups[feature_group].append(feature_group_index)
            self.fields.append(field_name)
        self._eventwise_indices = np.asarray(eventwise_indices, dtype=np.int64)
        if self._is_pair_dataset:
            self._feature_indices = {
                "lepton1": [index for prefix, index in feature_indices if prefix == "lepton1"],
                "lepton2": [index for prefix, index in feature_indices if prefix == "lepton2"],
            }
        else:
            self._feature_indices = np.asarray(feature_indices, dtype=np.int64)

            def node_field_indices(feature: str, indices: list[int]) -> np.ndarray:
                if not indices:
                    return np.empty(0, dtype=np.int64)
                node_count = dataset._node_counts[feature]
                return np.unique(
                    np.asarray(indices, dtype=np.int64) // node_count
                )

            self._cell_feature_indices = np.asarray(
                node_field_indices("cells", cell_feature_indices),
                dtype=np.int64,
            )
            self._track_feature_indices = np.asarray(
                node_field_indices("tracks", track_feature_indices),
                dtype=np.int64,
            )
            self._other_feature_indices = np.asarray(
                other_feature_indices, dtype=np.int64
            )

    @staticmethod
    def _split_field_name(field_name: str) -> tuple[str | None, str, str]:
        prefix, separator, remainder = field_name.partition("_")
        if prefix in {"lepton1", "lepton2"}:
            feature_name, _, field = remainder.partition("_")
            return prefix, feature_name, field
        feature_name, separator, field = field_name.partition("_")
        if not separator:
            return None, field_name, ""
        return None, feature_name, field

    def __len__(self) -> int:
        return len(self.dataset)

    def _select_item(
        self,
        item: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        (
            cell_features,
            track_features,
            other_features,
            eventwise_features,
            target,
            domain_target,
        ) = item
        cell_features = cell_features[:, self._cell_feature_indices.tolist()]
        track_features = track_features[:, self._track_feature_indices.tolist()]
        other_features = other_features[self._other_feature_indices.tolist()]
        eventwise_features = eventwise_features[self._eventwise_indices.tolist()]
        if target.numel():
            target = target[self._target_indices]
        return (
            cell_features,
            track_features,
            other_features,
            eventwise_features,
            target,
            domain_target,
        )

    def _select_pair_item(self, item):
        first, second, eventwise, target, domain_target = item
        first = first[self._feature_indices["lepton1"]]
        second = second[self._feature_indices["lepton2"]]
        eventwise = eventwise[self._eventwise_indices.tolist()]
        if target.numel():
            target = target[:, self._target_indices]
        return first, second, eventwise, target, domain_target

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, ...]:
        item = self.dataset[index]
        return (
            self._select_pair_item(item)
            if self._is_pair_dataset
            else self._select_item(item)
        )

    def __getitems__(
        self,
        indices: list[int],
        include_target: bool = True,
        target_only: bool = False,
    ) -> list[tuple[torch.Tensor, ...]] | list[torch.Tensor]:
        if self._is_pair_dataset:
            items = self.dataset.__getitems__(indices, target_only=target_only)
        else:
            items = self.dataset.__getitems__(
                indices,
                include_target=include_target,
                target_only=target_only,
            )
        if target_only:
            return [
                item[:, self._target_indices] if self._is_pair_dataset
                else item[self._target_indices]
                for item in items
            ]
        return [
            self._select_pair_item(item) if self._is_pair_dataset
            else self._select_item(item)
            for item in items
        ]

    def close(self) -> None:
        self.dataset.close()


class NPYDataset(Dataset):
    """
    Load feature arrays and target CSVs saved by ``save_data_subset``.

    ``dataset_type`` selects all rows or the training/validation portion of
    the saved sample, and ``source`` selects MC, data, or both. Standard
    samples return particle features, eventwise features, targets, and a
    domain label (0 for MC, 1 for data).

    With ``z_pair=True``, each sample is returned as two lepton feature tensors,
    eventwise features, paired targets, and the same domain label.

    Arguments:
    - library_path (str or Path): Directory containing the saved arrays and
      target CSVs.

    Keywords:
    - target_column (list of str or None): Target CSV columns to load; None
      selects all target columns.
    - event_length (int): Number of trailing feature columns treated as
      eventwise features. Default is 6.
    - dataset_type (str): Select ``"all"``, ``"training"``, or
      ``"validation"`` rows. Default is ``"all"``.
    - validation_split (float): Fraction of rows assigned to validation.
      Default is 0.25.
    - source (str): Select ``"all"``, ``"mc"``, or ``"data"`` samples.
      Default is ``"all"``.
    - z_pair (bool): Load saved paired-particle arrays and targets.
      Default is False.
    """
    def __init__(
        self,
        library_path: str | Path,
        target_column: list[str] | None = None,
        event_length: int = 2,
        dataset_type: str = "all",
        validation_split: int = 0.25,
        source: str = "all",
        z_pair: bool = False,
    ) -> None:
        library_path = Path(library_path)
        if not isinstance(z_pair, bool):
            raise TypeError("z_pair must be a boolean.")

        signal_npy_path = library_path / f"sig_input_subset.npy"
        background_npy_path = library_path / f"bkg_input_subset.npy"
        data_npy_path = library_path / f"data_input_subset.npy"
        signal_csv_path = library_path / f"sig_target_subset.csv"
        background_csv_path = library_path / f"bkg_target_subset.csv"
        data_csv_path = library_path / f"data_target_subset.csv"

        signal_targets = np.genfromtxt(signal_csv_path, delimiter=',', names=True, dtype=np.float32, encoding='utf-8')
        background_targets = np.genfromtxt(background_csv_path, delimiter=',', names=True, dtype=np.float32, encoding='utf-8')
        data_targets = np.genfromtxt(data_csv_path, delimiter=',', names=True, dtype=np.float32, encoding='utf-8')

        data_length = signal_targets.shape[0]
        split_index = int(data_length * (1 - validation_split))

        if dataset_type == "all":
            mask = np.ones(data_length, dtype=bool)
        elif dataset_type == "training":
            mask = np.concatenate([np.ones(split_index, dtype=bool), np.zeros(data_length - split_index, dtype=bool)])
        elif dataset_type == "validation":
            mask = np.concatenate([np.zeros(split_index, dtype=bool), np.ones(data_length - split_index, dtype=bool)])
        else:
            raise ValueError(f"Invalid dataset_type: {dataset_type}. Must be 'all', 'training', or 'validation'.")
        new_length = np.sum(mask)


        self.z_pair = z_pair
        if z_pair:
            if target_column is None:
                target_names = list(signal_targets.dtype.names or ())
                lepton1_fields = [
                    name[len("lepton1_"):]
                    for name in target_names
                    if name.startswith("lepton1_")
                ]
                lepton2_fields = [
                    name[len("lepton2_"):]
                    for name in target_names
                    if name.startswith("lepton2_")
                ]
                if not lepton1_fields or lepton1_fields != lepton2_fields:
                    raise ValueError(
                        "ZPair target CSV columns must contain matching "
                        "lepton1_ and lepton2_ fields."
                    )
            else:
                lepton1_fields = []
                for field in target_column:
                    if field.startswith("lepton1_"):
                        field = field[len("lepton1_"):]
                    elif field.startswith("lepton2_"):
                        field = field[len("lepton2_"):]
                    lepton1_fields.append(field)
                if not lepton1_fields:
                    raise ValueError("target_column must select at least one field.")

            self.y_fields = lepton1_fields

            def _paired_targets(targets: np.ndarray) -> np.ndarray:
                available_fields = set(targets.dtype.names or ())
                lepton1_columns = [f"lepton1_{field}" for field in lepton1_fields]
                lepton2_columns = [f"lepton2_{field}" for field in lepton1_fields]
                missing_fields = [
                    field
                    for field in lepton1_columns + lepton2_columns
                    if field not in available_fields
                ]
                if missing_fields:
                    raise ValueError(
                        "ZPair target CSV is missing selected columns: "
                        f"{missing_fields}"
                    )
                selected_targets = targets[mask]
                lepton1_targets = np.column_stack(
                    [selected_targets[field] for field in lepton1_columns]
                )
                lepton2_targets = np.column_stack(
                    [selected_targets[field] for field in lepton2_columns]
                )
                return np.stack((lepton1_targets, lepton2_targets), axis=1)

            signal_targets = _paired_targets(signal_targets)
            background_targets = _paired_targets(background_targets)
            data_targets = _paired_targets(data_targets)
        elif target_column is None:
            self.y_fields = list(signal_targets.dtype.names or ())
            signal_targets = structured_to_unstructured(signal_targets[mask])
            background_targets = structured_to_unstructured(background_targets[mask])
            data_targets = structured_to_unstructured(data_targets[mask])
        else:
            self.y_fields = target_column
            signal_targets = structured_to_unstructured(signal_targets[target_column][mask])
            background_targets = structured_to_unstructured(background_targets[target_column][mask])
            data_targets = structured_to_unstructured(data_targets[target_column][mask])

        signal_features = np.load(signal_npy_path)[mask]
        background_features = np.load(background_npy_path)[mask]
        data_features = np.load(data_npy_path)[mask]

        
        if source == "all":
            self.targets = torch.tensor(np.concatenate([signal_targets, background_targets, data_targets]), dtype=torch.float32)
            self.domain_targets = torch.tensor(np.concatenate([np.zeros(new_length * 2, dtype=bool), np.ones(new_length, dtype=bool)]), dtype=torch.float32)
            features = np.concatenate([signal_features, background_features, data_features])
        elif source == "mc":
            self.targets = torch.tensor(np.concatenate([signal_targets, background_targets]), dtype=torch.float32)
            self.domain_targets = torch.tensor(np.zeros(new_length * 2, dtype=bool), dtype=torch.float32)
            features = np.concatenate([signal_features, background_features])
        elif source == "data":
            self.targets = torch.tensor(data_targets, dtype=torch.float32)
            self.domain_targets = torch.tensor(np.ones(new_length, dtype=bool), dtype=torch.float32)
            features = data_features
        else:
            raise ValueError(f"Invalid source: {source}. Must be 'all', 'mc', or 'data'.")

        if z_pair:
            if event_length < 0 or event_length > features.shape[1]:
                raise ValueError(
                    f"event_length must be between 0 and {features.shape[1]}."
                )
            if event_length == 0:
                particle_features = features
                eventwise_features = features[:, :0]
            else:
                particle_features = features[:, :-event_length]
                eventwise_features = features[:, -event_length:]
            if particle_features.shape[1] % 2:
                raise ValueError(
                    "ZPair feature arrays must contain equally sized lepton "
                    "feature blocks before the eventwise columns."
                )
            lepton_feature_length = particle_features.shape[1] // 2
            self.lepton1_features = torch.tensor(
                particle_features[:, :lepton_feature_length],
                dtype=torch.float32,
            )
            self.lepton2_features = torch.tensor(
                particle_features[:, lepton_feature_length:],
                dtype=torch.float32,
            )
        else:
            particle_features = features[:, :-event_length]
            eventwise_features = features[:, -event_length:]
        self.features = torch.tensor(particle_features, dtype=torch.float32)
        self.eventwise_features = torch.tensor(eventwise_features, dtype=torch.float32)

        self.feature_length = particle_features.shape[1]
        self.eventwise_length = eventwise_features.shape[1]

    def __len__(self):
        """
        Finds the number of samples in the dataset.

        Returns:
        - int: The number of samples in the dataset.
        """
        return self.targets.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        """
        Retrieve one sample from the selected saved-data split.

        Arguments:
        - idx (int): The index of the data row to retrieve.

        Returns:
        - tuple: For standard samples, ``(features, eventwise_features,
          target, domain_target)``; for pairs,
          ``(lepton1, lepton2, eventwise_features, paired_target,
          domain_target)``.
        """
        if self.z_pair:
            return (
                self.lepton1_features[idx],
                self.lepton2_features[idx],
                self.eventwise_features[idx],
                self.targets[idx],
                self.domain_targets[idx],
            )
        features = self.features[idx]
        eventwise_features = self.eventwise_features[idx]
        target = self.targets[idx]
        domain_target = self.domain_targets[idx]
        return (features, eventwise_features, target, domain_target)

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, ...]]:
        """
        Retrieve multiple samples, preserving the per-sample tuple structure.
        
        Arguments:
        - indices (list): A list of indices of the data rows to retrieve.

        Returns:
        - list: A list of per-sample tuples in the same format as
          ``__getitem__``.
        """
        eventwise_features = self.eventwise_features[indices]
        targets = self.targets[indices]
        domain_targets = self.domain_targets[indices]
        if self.z_pair:
            lepton1_features = self.lepton1_features[indices]
            lepton2_features = self.lepton2_features[indices]
            return list(zip(
                lepton1_features,
                lepton2_features,
                eventwise_features,
                targets,
                domain_targets,
            ))
        features = self.features[indices]
        return list(zip(features, eventwise_features, targets, domain_targets))
        

class ZPairDataset(H5EgammaDataset):
    """
    Dataset containing every unordered lepton pair from each event.
    A returned item is (lepton1, lepton2, eventwise, target, domain_target).
    The domain target is 0 for a main file and 1 for a mixed file. Events with
    fewer than two selected leptons are omitted.

    Arguments:
    - files (list): A list of HDF5 file paths containing the dataset.
    - exactly_two (bool): If True, include only events with exactly two selected
      leptons. Default is False, which includes every unordered pair from events
      with at least two selected leptons.
    - **kwargs: Additional keyword arguments to be passed to the parent class (H5EgammaDataset).
    """

    def __init__(self, files, exactly_two: bool = False, **kwargs):
        if not isinstance(exactly_two, bool):
            raise TypeError("exactly_two must be a boolean.")
        super().__init__(files=files, **kwargs)

        self.pair_file_indices = []
        self.pair_rows = []
        self.pair_event_indices = []
        self.pair_offsets = [0]

        pair_args = zip(
            self.files,
            self.valid_rows,
            [self.features[0]] * len(self.files),
            [exactly_two] * len(self.files),
        )
        backend = self.metadata_backend
        if backend == "auto":
            backend = "process" if os.name != "nt" else "thread"
        executor_class = (
            ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
        )
        with executor_class(
            max_workers=min(self.metadata_workers, len(self.files))
        ) as executor:
            pair_results = executor.map(_build_file_pair_indices, *zip(*pair_args))
            for file_index, (pair_array, event_array) in enumerate(pair_results):
                self.pair_file_indices.append(
                    np.full(len(pair_array), file_index, dtype=np.int64)
                )
                self.pair_rows.append(pair_array)
                self.pair_event_indices.append(event_array)
                self.pair_offsets.append(self.pair_offsets[-1] + len(pair_array))

        self.pair_offsets = np.asarray(self.pair_offsets, dtype=np.int64)
        self.fields = (
            [f"lepton1_{field}" for field in self.fields if not field.startswith("eventwise_")]
            + [f"lepton2_{field}" for field in self.fields if not field.startswith("eventwise_")]
            + [field for field in self.fields if field.startswith("eventwise_")]
        )

    def __len__(self) -> int:
        """
        Find the number of pairs in the dataset.

        Returns:
        - int: The number of pairs in the dataset.
        """
        return int(self.pair_offsets[-1])

    def _get_pair(self, index : int) -> tuple[int, int, int, int]:
        """
        Get the file index, first row, second row, and event index for a given pair index.

        Arguments:
        - index (int): The global index of the pair to retrieve.

        Returns:
        - tuple: A tuple containing the file index, first row index, second row index, and event index for the specified pair index.
        """
        pair_index = int(index)
        if pair_index < 0 or pair_index >= len(self):
            raise IndexError(
                f"Pair index {pair_index} is out of range for length {len(self)}"
            )
        file_index = int(np.searchsorted(self.pair_offsets, pair_index, side="right") - 1)
        local_pair_index = pair_index - int(self.pair_offsets[file_index])
        first_row, second_row = self.pair_rows[file_index][local_pair_index]
        event_index = self.pair_event_indices[file_index][local_pair_index]
        return file_index, int(first_row), int(second_row), int(event_index)

    def __getitem__(self, index : int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieve one unordered particle pair and its eventwise features.

        Arguments:
        - index (int): The global index of the pair to retrieve.

        Returns:
        - tuple: ``(lepton1_features, lepton2_features, eventwise_features,
          paired_targets, domain_target)``. The target tensor contains one
          target row for each lepton in the pair.
        """
        file_index, first_row, second_row, event_index = self._get_pair(index)
        h5_file = self._get_handle(file_index)
        if not hasattr(self, "eventwise_cache"):
            self.eventwise_cache = {}
            self.eventwise_features_cache = {}
        if file_index not in self.eventwise_cache:
            self.eventwise_cache[file_index] = _read_feature_rows(
                h5_file["eventwise"], slice(None)
            )
            self.eventwise_features_cache[file_index] = {}
        eventwise = self.eventwise_cache[file_index]
        first_indices = self._get_eventwise_first_indices(
            file_index, h5_file, eventwise
        )
        eventwise_features = self.eventwise_features_cache[file_index]
        first = self._read_one(
            h5_file, first_row, eventwise, first_indices,
            eventwise_features=eventwise_features,
        )
        second = self._read_one(
            h5_file, second_row, eventwise, first_indices,
            eventwise_features=eventwise_features,
        )
        return (
            first[0],
            second[0],
            first[1],
            torch.stack((first[2], second[2])),
            torch.tensor(
                self.file_labels[file_index],
                dtype=torch.float32,
            ),
        )

    def __getitems__(
        self,
        indices : list[int],
        target_only : bool = False,
        include_target : bool = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | list[torch.Tensor]:
        """
        Retrieve multiple pairs with grouped, batched HDF5 reads.

        Arguments:
        - indices (list): The global indices of the pairs to retrieve.

        Keywords:
        - target_only (bool): Whether to return only pair targets and skip feature reads.
        - include_target (bool): Accepted for compatibility with the parent
          dataset; target reads are instead skipped when ``skip_target_reads``
          is set on the dataset.

        Returns:
        - list: A list of ``(lepton1_features, lepton2_features,
          eventwise_features, paired_targets, domain_target)`` tuples, or a
          list of paired target tensors when ``target_only`` is True.
        """
        skip_target_reads = getattr(self, "skip_target_reads", False)
        indices = list(indices)
        global_indices = np.asarray(indices, dtype=np.int64)
        file_indices = np.searchsorted(
            self.pair_offsets, global_indices, side="right"
        ) - 1
        local_pair_indices = global_indices - self.pair_offsets[file_indices]
        grouped = {
            int(file_index): np.flatnonzero(file_indices == file_index)
            for file_index in np.unique(file_indices)
        }

        batch = [None] * len(indices)
        for file_index, output_positions in grouped.items():
            h5_file = self._get_handle(file_index)
            first_indices, _, _ = self._get_eventwise_metadata(file_index, h5_file)

            pair_rows = self.pair_rows[file_index][local_pair_indices[output_positions]]
            pair_event_indices = self.pair_event_indices[file_index][
                local_pair_indices[output_positions]
            ]
            unique_event_indices = np.unique(pair_event_indices)
            eventwise_rows = self._read_eventwise_rows(
                h5_file, unique_event_indices
            )
            eventwise_features = self._eventwise_feature_matrix(eventwise_rows)
            pair_event_positions = np.searchsorted(
                unique_event_indices, pair_event_indices
            )
            unique_rows = np.unique(pair_rows)
            rows, targets, _ = self._read_aligned_rows(
                h5_file,
                unique_rows,
                include_target=not skip_target_reads,
                prefer_contiguous_span=True,
                read_features=not target_only,
            )

            target_sources, target_fields = _resolve_target_source_and_fields(
                h5_file,
                self.y_source,
                self.y_fields,
                self.fallback_source,
                self.fallback_field,
            )
            eventwise_columns = [
                index for index, source in enumerate(target_sources)
                if source == "eventwise"
            ]
            if target_only and eventwise_columns:
                row_event_indices = np.searchsorted(
                    first_indices, unique_rows, side="right"
                ) - 1
                needed_event_indices = np.unique(row_event_indices)
                eventwise_rows = self._read_eventwise_rows(
                    h5_file, needed_event_indices
                )
                eventwise_targets = np.stack(
                    [
                        eventwise_rows[field]
                        for source, field in zip(target_sources, target_fields)
                        if source == "eventwise"
                    ],
                    axis=-1,
                )
                targets[:, eventwise_columns] = eventwise_targets[
                    np.searchsorted(needed_event_indices, row_event_indices)
                ]

            first_positions = np.searchsorted(unique_rows, pair_rows[:, 0])
            second_positions = np.searchsorted(unique_rows, pair_rows[:, 1])
            pair_targets = torch.from_numpy(
                np.stack((targets[first_positions], targets[second_positions]), axis=1)
            )
            if target_only:
                for batch_position, output_position in enumerate(output_positions):
                    batch[output_position] = pair_targets[batch_position]
                continue

            # Flatten all selected structured fields in one vectorized pass.
            # This avoids calling _read_one once per unique electron row.
            lepton_features = np.concatenate(
                [
                    np.concatenate(
                        [
                            np.asarray(rows[name][field], dtype=np.float32).reshape(
                                len(unique_rows), -1
                            )
                            for field in self._selected_field_names(
                                name, _field_names(rows[name])
                            )
                        ],
                        axis=1,
                    )
                    for name in self.features
                ],
                axis=1,
            )
            row_event_indices = np.searchsorted(
                first_indices, unique_rows, side="right"
            ) - 1

            if not skip_target_reads and eventwise_columns:
                selected_eventwise_rows = _take_feature_rows(
                    eventwise_rows,
                    np.searchsorted(unique_event_indices, row_event_indices),
                )
                targets[:, eventwise_columns] = np.stack(
                    [
                        np.asarray(selected_eventwise_rows[field], dtype=np.float32)
                        for source, field in zip(target_sources, target_fields)
                        if source == "eventwise"
                    ],
                    axis=-1,
                )

            first_features = torch.from_numpy(lepton_features[first_positions])
            second_features = torch.from_numpy(lepton_features[second_positions])
            pair_eventwise = torch.from_numpy(
                eventwise_features[pair_event_positions]
            )

            for batch_position, output_position in enumerate(output_positions):
                batch[output_position] = (
                    first_features[batch_position],
                    second_features[batch_position],
                    pair_eventwise[batch_position],
                    pair_targets[batch_position],
                    torch.tensor(
                        self.file_labels[file_index],
                        dtype=torch.float32,
                    ),
                )

        return batch
        