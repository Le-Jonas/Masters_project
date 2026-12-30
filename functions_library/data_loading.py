import numpy as np
from numpy.ma import size
import torch
from torch.utils.data import  Sampler, DataLoader
from pathlib import Path
import time
import numpy.typing as npt
import xgboost as xgb

from . import dataset_classes as _class_
from . import misc_functions as _misc_
from . import neural_models as _neural_
from . import model_training as _train_


def load_means_stds(
    library_path: str | Path,
    type: str,
    exclude_features: list[str] | str | None = None,
    exclude_fields: dict[str, list[str] | str] | None = None,
    include_fields: dict[str, list[str] | str] | None = None,
    dataset: _class_.Dataset | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Load stored feature and eventwise normalization values.

    Arguments:
    - library_path (str or Path): Directory containing the normalization CSVs.
    - type (str): Filename suffix identifying the stored statistics.

    The CSV files do not contain field names, so filtering requires
    ``dataset`` with the same field layout used to create the CSV files.

    ``exclude_features`` removes complete feature groups. ``include_fields``
    and ``exclude_fields`` select fields by feature name, for example
    ``{"egammas": ["pt", "eta"]}``. When ``include_fields`` is non-empty,
    only the listed feature fields are returned and eventwise statistics are
    empty. Otherwise eventwise values are filtered using the same exclusions.
    """
    if not isinstance(type, str) or not type:
        raise ValueError("type must be a non-empty string.")
    if exclude_fields is not None and include_fields is not None:
        raise ValueError("Cannot specify both include_fields and exclude_fields.")
    if (exclude_features is not None or exclude_fields is not None or include_fields is not None) and dataset is None:
        raise ValueError(
            "Filtering stored means and standard deviations requires dataset "
            "because the CSV files do not contain field names."
        )

    def _as_list(value: list[str] | str | None, name: str) -> list[str]:
        if value is None:
            return []
        values = [value] if isinstance(value, str) else value
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise TypeError(f"{name} must be a string, list of strings, or None.")
        return values

    def _as_field_map(
        value: dict[str, list[str] | str] | None,
        name: str,
    ) -> dict[str, set[str]]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError(f"{name} must be a dictionary of feature names to fields.")
        normalized = {}
        for feature, fields in value.items():
            if not isinstance(feature, str):
                raise TypeError(f"{name} feature names must be strings.")
            normalized[feature] = set(_as_list(fields, f"{name}[{feature!r}]"))
        return normalized

    means = (
        torch.from_numpy(
            np.loadtxt(Path(library_path) / f"means_{type}.csv", ndmin=1)
        ).float(),
        torch.from_numpy(
            np.loadtxt(Path(library_path) / f"means_{type}_events.csv", ndmin=1)
        ).float(),
    )
    stds = (
        torch.from_numpy(
            np.loadtxt(Path(library_path) / f"stds_{type}.csv", ndmin=1)
        ).float(),
        torch.from_numpy(
            np.loadtxt(Path(library_path) / f"stds_{type}_events.csv", ndmin=1)
        ).float(),
    )

    if dataset is None:
        return means, stds

    fields = list(dataset.fields)
    feature_fields = [field for field in fields if not field.startswith("eventwise_")]
    event_fields = [field for field in fields if field.startswith("eventwise_")]
    if len(feature_fields) != len(means[0]) or len(event_fields) != len(means[1]):
        raise ValueError(
            "The dataset field layout does not match the stored normalization "
            f"values: found {len(feature_fields)} feature and {len(event_fields)} "
            f"eventwise fields, expected {len(means[0])} and {len(means[1])}."
        )

    excluded_features = set(_as_list(exclude_features, "exclude_features"))
    excluded_fields = _as_field_map(exclude_fields, "exclude_fields")
    included_fields = _as_field_map(include_fields, "include_fields")

    def _select(source_fields: list[str], source_features: list[str]) -> list[int]:
        selected = []
        offset = 0
        for feature in source_features:
            for field_name in dataset._field_names[feature]:
                width = dataset._field_widths[feature][field_name]
                field_indices = range(offset, offset + width)
                offset += width
                if feature in excluded_features:
                    continue
                if field_name in excluded_fields.get(feature, set()):
                    continue
                if included_fields and (
                    feature not in included_fields
                    or field_name not in included_fields[feature]
                ):
                    continue
                selected.extend(field_indices)
        if offset != len(source_fields):
            raise ValueError(
                f"Dataset field metadata for {source_features} does not match "
                f"the stored field layout ({offset} != {len(source_fields)})."
            )
        return selected

    feature_indices = _select(feature_fields, dataset.features)
    event_indices = [] if included_fields else _select(event_fields, ["eventwise"])

    return (
        (means[0][feature_indices], means[1][event_indices]),
        (stds[0][feature_indices], stds[1][event_indices]),
    )


class ShuffledContiguousBatchSampler(Sampler):
    """
    Generate batches from contiguous dataset indices and shuffle batch order.

    For datasets with both main and mixed files, batches are assembled from
    both sources according to the rounded mixture ratio. ``discard_remainder``
    controls whether leftover mixed-source rows are dropped or emitted in
    additional batches.

    Arguments:
    - dataset_size (int): The total number of samples in the dataset.
    - batch_size (int): The number of samples in each batch.
    - dataset (Dataset): The dataset to sample from.

    Keywords:
    - discard_remainder (bool): Whether to drop rows that do not fill a
      complete ratio-balanced batch. With False, remaining rows are emitted
      in batches of at most ``batch_size``. Defaults to False.
    """
    #Initializes the sampler with the dataset size and batch size. It will create batches of contiguous indices and shuffle them for each epoch.
    def __init__(
        self,
        dataset_size : int,
        batch_size : int,
        dataset : _class_.Dataset | None = None,
        *,
        discard_remainder : bool = False,
    ):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.dataset = dataset
        if not isinstance(discard_remainder, bool):
            raise TypeError("discard_remainder must be a boolean.")
        self.discard_remainder = discard_remainder

    def _size(self) -> int:
        """
        Returns the size of the dataset. If a dataset is provided, it returns the length of the dataset; otherwise, it returns the specified dataset size.

        Returns:
        - int: The size of the dataset.
        """
        return len(self.dataset) if self.dataset is not None else self.dataset_size

    def _offsets(self) -> list:
        """
        Finds the offsets for each file in the dataset. If the dataset has a 'pair_offsets' attribute, it returns that; otherwise, it returns the 'offsets' attribute.

        Returns:
        - list: A list of offsets for each file in the dataset.
        """
        if self.dataset is not None and hasattr(self.dataset, "pair_offsets"):
            return self.dataset.pair_offsets
        return self.dataset.offsets

    #This function generates batches of contiguous indices, shuffles the starting indices of the batches, and yields the indices for each batch.
    def __iter__(self):
        """
        Shuffle the order of contiguous batches and yield their indices.

        For mixed datasets, yield ratio-balanced batches and optionally a
        final set of remainder batches.

        Yields:
        - list: A list of indices for each batch.
        """
        if self.dataset is not None and self.dataset.mix_files:
            yield from self._mixed_batches()
            return

        starts = np.arange(0, self._size(), self.batch_size)
        np.random.shuffle(starts)

        for start in starts:
            stop = min(start + self.batch_size, self._size())
            yield list(range(start, stop))

    def _mixed_batches(self):
        """
        Creates mixed batches from two sources based on the specified mixture ratio.

        Yields:
        - list: A list of mixed batches.
        """
        offsets = self._offsets()
        source_indices = [
            np.concatenate([
                np.arange(offsets[file_index], offsets[file_index + 1])
                for file_index, label in enumerate(self.dataset.file_labels)
                if label == source_label
            ])
            for source_label in (0, 1)
        ]
        source_0_batch_size = int(round(self.batch_size * self.dataset.mixture_ratio))
        source_0_batch_size = min(max(source_0_batch_size, 1), self.batch_size - 1)
        source_1_batch_size = self.batch_size - source_0_batch_size

        batches = []
        source_0_position = 0
        source_1_position = 0
        while (
            source_0_position + source_0_batch_size <= len(source_indices[0])
            and source_1_position + source_1_batch_size <= len(source_indices[1])
        ):
            source_0_batch = source_indices[0][source_0_position:source_0_position + source_0_batch_size]
            source_1_batch = source_indices[1][source_1_position:source_1_position + source_1_batch_size]
            batches.append(np.concatenate((source_0_batch, source_1_batch)).tolist())
            source_0_position += len(source_0_batch)
            source_1_position += len(source_1_batch)

        if not self.discard_remainder:
            remaining_indices = [
                source_indices[0][source_0_position:],
                source_indices[1][source_1_position:],
            ]
            non_empty_remaining = [
                indices for indices in remaining_indices if len(indices)
            ]
            if non_empty_remaining:
                remaining = np.concatenate(non_empty_remaining)
                batches.extend(
                    remaining[start:start + self.batch_size].tolist()
                    for start in range(0, len(remaining), self.batch_size)
                )
        np.random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        """
        Returns the number of batches in the dataset.
        For mixed datasets, calculate the number of balanced batches and,
        unless ``discard_remainder`` is True, additional batches for leftovers.

        Returns:
        - int: The number of batches in the dataset.
        """
        if self.dataset is not None and self.dataset.mix_files:
            offsets = self._offsets()
            source_counts = [
                sum(
                    int(offsets[file_index + 1] - offsets[file_index])
                    for file_index, label in enumerate(self.dataset.file_labels)
                    if label == source_label
                )
                for source_label in (0, 1)
            ]
            source_0_batch_size = int(round(self.batch_size * self.dataset.mixture_ratio))
            source_0_batch_size = min(max(source_0_batch_size, 1), self.batch_size - 1)
            source_1_batch_size = self.batch_size - source_0_batch_size
            balanced_batches = min(
                source_counts[0] // source_0_batch_size,
                source_counts[1] // source_1_batch_size,
            )
            if self.discard_remainder:
                return balanced_batches
            remaining_count = (
                source_counts[0] - balanced_batches * source_0_batch_size
                + source_counts[1] - balanced_batches * source_1_batch_size
            )
            return balanced_batches + (
                remaining_count + self.batch_size - 1
            ) // self.batch_size
        size = self._size()
        return (size + self.batch_size - 1) // self.batch_size


class BatchIterator(xgb.DataIter):
    """Adapt a PyTorch loader of particle/event batches for XGBoost."""

    def __init__(self, loader, binary_target=False):
        super().__init__()
        self.loader = loader
        self.binary_target = binary_target
        self.iterator = None
        self.batch_index = 0
        self.n_features = None

    def reset(self):
        """Reset the loader iterator and per-iteration feature-width check."""
        self.iterator = iter(self.loader)
        self.batch_index = 0
        self.n_features = None

    def next(self, input_data):
        """Pass the next loader batch to XGBoost, returning False at exhaustion."""
        try:
            batch = next(self.iterator)
        except StopIteration:
            return False

        particle, eventwise, target, domain = batch

        X = torch.cat((particle, eventwise), dim=1)

        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if self.binary_target:
            target = _train_._prepare_binary_targets(
                target,
                domain,
                13,
                domain="bool",
            )

        X_np = np.ascontiguousarray(
            X.detach().cpu().numpy(),
            dtype=np.float32,
        )
        target_np = np.ascontiguousarray(
            target.detach().cpu().numpy(),
            dtype=np.float32,
        ).reshape(-1)

        if X_np.ndim != 2:
            raise ValueError(
                f"Batch {self.batch_index}: X has shape {X_np.shape}"
            )

        if target_np.ndim != 1:
            raise ValueError(
                f"Batch {self.batch_index}: target has shape {target_np.shape}"
            )

        if X_np.shape[0] != target_np.shape[0]:
            raise ValueError(
                f"Batch {self.batch_index}: "
                f"{X_np.shape[0]} rows but {target_np.shape[0]} targets"
            )

        if self.n_features is None:
            self.n_features = X_np.shape[1]
        elif X_np.shape[1] != self.n_features:
            raise ValueError(
                f"Batch {self.batch_index}: expected {self.n_features} "
                f"features, got {X_np.shape[1]}"
            )

        #if not np.isfinite(X_np).all():
        #    bad = np.argwhere(~np.isfinite(X_np))[0]
        #    raise ValueError(
        #        f"Batch {self.batch_index}: non-finite feature at "
        #        f"row={bad[0]}, column={bad[1]}"
        #    )

        if not np.isfinite(target_np).all():
            raise ValueError(
                f"Batch {self.batch_index}: non-finite target"
            )

        input_data(data=X_np, label=target_np)

        self.batch_index += 1
        return True

def h5_to_csv(
    h5_file_path : str | Path, 
    csv_file_path : str | Path, 
    y_source : str, 
    y_field : str, 
    exclude_features : list[str] | None = None, 
    exclude_fields : dict[str, list[str]] | None = None,
    include_features : list[str] | None = None, 
    include_fields : dict[str, list[str]] | None = None,
    batch_size : int = 256, 
    sample_size : int = 100_000, 
    mix_h5_file_path : str | Path | None = None, 
    mixture_ratio : float | None = None, 
    mixture_seed : int = 0,
) -> int:
    """
    Convert HDF5 samples to CSV with normalized features and target values.

    Arguments:
    - h5_file_path (str or Path): Path to the input H5 file or directory containing H5 files.
    - csv_file_path (str or Path): Path to the output CSV file.
    - y_source (str): The source of the target variable in the H5 files.
    - y_field (str): Target field name in the HDF5 source.

    Keywords:
    - exclude_features (list of str): List of feature names to exclude from the output. Default is None, which means no features are excluded.
    - exclude_fields (dict): Feature names mapped to field names to exclude. Default is None, which means no fields are excluded.
    - include_features (list of str): List of feature names to include in the output. If specified, only these features will be included. Default is None, which means all features are included.
    - include_fields (dict): Feature names mapped to field names to include. Features not listed retain all fields. Default is None, which means all fields are included.
    - batch_size (int): The number of samples to process in each batch. Default is 256.
    - sample_size (int): The number of samples to use for calculating mean and standard deviation for normalization. Default is 100,000.
    - mix_h5_file_path (str or Path): Path to a second set of H5 files to mix with the primary dataset. Default is None, which means no mixing is performed.
    - mixture_ratio (float or None): Fraction of selected rows from the main
      files when mixing; must be between 0 and 1. Default is None.
    - mixture_seed (int): Random seed for shuffling the mixed dataset. Default is 0.

    Returns:
    - int: Returns 1 upon successful completion.
    """
    print(f"Converting H5 files in {h5_file_path} to CSV at {csv_file_path}")
    h5_file_path = Path(h5_file_path)
    csv_file_path = Path(csv_file_path)

    h5_files = _misc_._h5_files_from_path(h5_file_path)
    mix_h5_files = _misc_._h5_files_from_path(mix_h5_file_path) if mix_h5_file_path is not None else None
    if not h5_files:
        raise FileNotFoundError(f"No H5 files found in {h5_file_path}")
    if mix_h5_file_path is not None and not mix_h5_files:
        raise FileNotFoundError(f"No H5 files found in {mix_h5_file_path}")
    print(f"Creating dataset from {len(h5_files)} H5 files", end='\r')
    if mix_h5_files is not None:
        print(f"Mixing with {len(mix_h5_files)} H5 files at ratio {mixture_ratio}", end='\r')

    dataset = _class_.H5EgammaDataset(
        files=h5_files,
        mix_files=mix_h5_files,
        mixture_ratio=mixture_ratio,
        mixture_seed=mixture_seed,
        y_source=y_source,
        y_field=y_field,
        exclude_features=exclude_features,
        exclude_fields=exclude_fields,
        include_features=include_features,
        include_fields=include_fields
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(f"Calculating mean and std for normalization using sample size {sample_size}", end='\r')
    means, stds = _misc_.compute_mean_std(dataset, sample_size=sample_size, batch_size=batch_size)

    with open(csv_file_path, 'w', newline='') as csv_file:
        # Write header
        target_name = "source" if mix_h5_files is not None else f"{y_source}_{y_field}"
        csv_file.write(','.join(dataset.fields + [target_name]) + '\n')

        # Write data rows
        writing_time_start = time.perf_counter()
        for batch, (cell_features, track_features, other_features, _, target, _) in enumerate(loader):
            features = _class_._flatten_particle_features(
                (cell_features, track_features, other_features)
            )
            for feature_row, target_value in zip(features.numpy(), target.numpy()):
                if np.isnan(target_value):  # Check for NaN values in target
                    continue  # Skip rows with NaN target values
                feature_row = np.nan_to_num((feature_row-means)/stds, nan=0.0)  # Replace NaN values in features with 0.0
                row = np.concatenate((feature_row, [target_value]))
                csv_file.write(','.join(map(str, row)) + '\n')
            elapsed_time = time.perf_counter() - writing_time_start
            completion_percentage = (batch + 1) / len(loader)
            estimated_total_time = elapsed_time / completion_percentage
            estimated_time_remaining = estimated_total_time - elapsed_time
            print(f'Writing batch {batch+1}/{len(loader)}, estimated time to completion: {estimated_time_remaining:.0f} seconds', end='\r')

    dataset.close()
    return 1

def h5_to_npy(h5_file_path : str | Path, 
    npy_file_path : str | Path, 
    y_source : str, 
    y_field : str, 
    exclude_features : list[str] | None = None, 
    exclude_fields : dict[str, list[str]] | None = None,
    include_features : list[str] | None = None, 
    include_fields : dict[str, list[str]] | None = None,
    batch_size : int = 256, 
    sample_size : int = 100_000, 
    mix_h5_file_path : str | Path | None = None, 
    mixture_ratio : float | None = None, 
    mixture_seed : int = 0
) -> int:
    """
    Convert HDF5 samples to a memory-mapped NumPy array.

    The output has one row per selected sample, with normalized feature
    columns followed by the unnormalized target value.

    Arguments:
    - h5_file_path (str or Path): Path to an HDF5 file or a directory of files.
    - npy_file_path (str or Path): Path to the output ``.npy`` file.
    - y_source (str): The source of the target variable.
    - y_field (str): The field of the target variable.

    Keywords:
    - exclude_features (list of str): List of feature names to exclude from the output. Default is None.
    - exclude_fields (dict): Feature names mapped to field names to exclude. Default is None.
    - include_features (list of str): List of feature names to include in the output. If specified, only these features will be included. Default is None.
    - include_fields (dict): Feature names mapped to field names to include. Features not listed retain all fields. Default is None.
    - batch_size (int): The number of samples to process in each batch. Default is 256.
    - sample_size (int): The number of samples to use for calculating mean and standard deviation for normalization. Default is 100,000.
    - mix_h5_file_path (str or Path): Path to a second set of H5 files to mix with the primary dataset. Default is None.
    - mixture_ratio (float or None): Fraction of selected rows from the main
      files when mixing; must be between 0 and 1. Default is None.
    - mixture_seed (int): Random seed for shuffling the mixed dataset. Default is 0.

    Returns:
    - int: Returns 1 upon successful completion.
    """
    print(f"Converting H5 files in {h5_file_path} to binary NumPy data at {npy_file_path}")
    npy_file_path = Path(npy_file_path)

    h5_files = _misc_._h5_files_from_path(h5_file_path)
    mix_h5_files = _misc_._h5_files_from_path(mix_h5_file_path) if mix_h5_file_path is not None else None
    if not h5_files:
        raise FileNotFoundError(f"No H5 files found in {h5_file_path}")
    if mix_h5_file_path is not None and not mix_h5_files:
        raise FileNotFoundError(f"No H5 files found in {mix_h5_file_path}")
    print(f"Creating dataset from {len(h5_files)} H5 files", end='\r')
    if mix_h5_files is not None:
        print(f"Mixing with {len(mix_h5_files)} H5 files at ratio {mixture_ratio}", end='\r')

    dataset = _class_.H5EgammaDataset(
        files=h5_files,
        mix_files=mix_h5_files,
        mixture_ratio=mixture_ratio,
        mixture_seed=mixture_seed,
        y_source=y_source,
        y_field=y_field,
        exclude_features=exclude_features,
        exclude_fields=exclude_fields,
        include_features=include_features,
        include_fields=include_fields,
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    print(f"Calculating mean and std for normalization using sample size {sample_size}", end='\r')
    means, stds = _misc_.compute_mean_std(
        dataset,
        sample_size=sample_size,
        batch_size=batch_size,
    )

    output = np.lib.format.open_memmap(
        npy_file_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(dataset), len(dataset.fields) + 1),
    )

    row_start = 0
    writing_time_start = time.perf_counter()
    for batching, (cell_features, track_features, other_features, _, target, _) in enumerate(loader):
        features = _class_._flatten_particle_features(
            (cell_features, track_features, other_features)
        )
        features = torch.nan_to_num((features - means) / stds, nan=0.0)
        batch = torch.cat((features, target.unsqueeze(1)), dim=1).numpy()
        row_end = row_start + len(batch)
        output[row_start:row_end] = batch
        row_start = row_end

        elapsed_time = time.perf_counter() - writing_time_start
        completion_percentage = (batching + 1) / len(loader)
        estimated_total_time = elapsed_time / completion_percentage
        estimated_time_remaining = estimated_total_time - elapsed_time
        print(f'Writing batch {batching+1}/{len(loader)}, estimated time to completion: {estimated_time_remaining:.0f} seconds', end='\r')

    output.flush()
    del output
    dataset.close()
    return 1

def create_path_lists(paths : list[str], outputs : list[str] | None = None, seed : int = 0, mixing_list : list[tuple[int, int]] | None = None, mixing_lengths : list[tuple[int, int]] | None = None) -> tuple[list[Path], list[Path]]:
    """
    Resolve input paths and optionally create shuffled mixed path groups.

    Arguments:
    - paths (list of str): File or directory paths to resolve.

    Keywords:
    - outputs (list of str or None): Names used as keys for resolved paths.
      Defaults to the input paths.
    - seed (int): Seed for shuffling combined path groups. Default is 0.
    - mixing_list (list of tuple or None): Pairs of path-list indices to
      combine.
    - mixing_lengths (list of tuple or None): Optional per-source limits for
      each combined list.

    Returns:
    - dict: Names mapped to lists of resolved ``Path`` objects, including any
      requested mixed groups.
    """
    rng = np.random.default_rng(seed=seed)

    path_num = len(paths)

    path_dir = {}
    for i, path in enumerate(paths):
        if outputs is None:
            name = path
        else:
            name = outputs[i]
        path_dir[name] = _misc_._h5_files_from_path(path)

    if mixing_list:
        for i, mix_tuple in enumerate(mixing_list):
            idx1, idx2 = mix_tuple[0], mix_tuple[1]
            if outputs is None:
                name1, name2 = paths[idx1], paths[idx2]
                comb_name = f"{name1}_{name2}"
            else:
                name1, name2 = outputs[idx1], outputs[idx2]
                comb_name = outputs[path_num + i]
            if mixing_lengths:
                temp_list = path_dir[name1][:mixing_lengths[i][0]] + path_dir[name2][:mixing_lengths[i][1]]
            else:
                temp_list = path_dir[name1] + path_dir[name2]
            rng.shuffle(temp_list)
            path_dir[comb_name] = temp_list

    return path_dir

import numpy as np
from numpy.typing import ArrayLike


def electron_predictions_to_pair_predictions(
    electron_predictions: ArrayLike,
    electron_dataset: _class_.H5EgammaDataset,
    pair_dataset: _class_.ZPairDataset,
) -> np.ndarray:
    """
    Map electron predictions onto the two rows in each pair-dataset sample.

    One-dimensional inputs produce columns for the first and second particle.
    Two-column inputs produce first-particle columns followed by second-particle
    columns.
    """

    predictions = np.asarray(electron_predictions)

    if predictions.ndim != 1 and predictions.ndim != 2:
        raise ValueError(
            f"electron_predictions must have shape [e_num] or [e_num, 2], got {predictions.shape}"
        )

    if len(predictions) != len(electron_dataset):
        raise ValueError(
            f"Expected {len(electron_dataset)} electron predictions, "
            f"got {len(predictions)}"
        )

    if list(electron_dataset.files) != list(pair_dataset.files):
        raise ValueError(
            "electron_dataset and pair_dataset must use the same files in the same order"
        )

    if predictions.ndim == 1:
        pair_predictions = np.empty((len(pair_dataset), 2), dtype=predictions.dtype)
    else:
        pair_predictions = np.empty((len(pair_dataset), 4), dtype=predictions.dtype)

    output_start = 0

    for file_index, pair_rows in enumerate(pair_dataset.pair_rows):
        pair_count = len(pair_rows)
        output_end = output_start + pair_count

        if pair_count == 0:
            continue

        # Raw HDF5 row indices for the two electrons in each pair.
        first_rows = pair_rows[:, 0]
        second_rows = pair_rows[:, 1]

        # Convert raw HDF5 rows to filtered local dataset positions.
        electron_rows = electron_dataset.valid_rows[file_index]

        first_local = np.searchsorted(electron_rows, first_rows)
        second_local = np.searchsorted(electron_rows, second_rows)

        if not np.all(electron_rows[first_local] == first_rows):
            raise ValueError("A pair contains an electron absent from electron_dataset")
        if not np.all(electron_rows[second_local] == second_rows):
            raise ValueError("A pair contains an electron absent from electron_dataset")

        # Convert local positions to global H5EgammaDataset positions.
        offset = electron_dataset.offsets[file_index]
        first_global = offset + first_local
        second_global = offset + second_local
        if predictions.ndim == 1:
            pair_predictions[output_start:output_end, 0] = predictions[first_global]
            pair_predictions[output_start:output_end, 1] = predictions[second_global]
        else:
            pair_predictions[output_start:output_end, 0] = predictions[first_global, 0]
            pair_predictions[output_start:output_end, 1] = predictions[first_global, 1]
            pair_predictions[output_start:output_end, 2] = predictions[second_global, 0]
            pair_predictions[output_start:output_end, 3] = predictions[second_global, 1]

        output_start = output_end

    return pair_predictions


def models_to_csv_files(models_path : Path | str, 
                        csv_path : Path | str, 
                        model_kwargs_dict : dict[str, dict[str, list[int]]],
                        h5_egam_files : list[Path] | list[str], 
                        h5_data_files : list[Path] | list[str], 
                        batch_size : int = 4096, 
                        means : tuple | None = None, 
                        stds : tuple | None = None, 
                        exclude_fields : dict[str, list[str]] | None = None,
                        valid_fields : dict[str, bool] | None = None, 
                        mixture_ratio : float | None = 0.66, 
                        mix_seed : int = 42, 
                        model_type : str = "egamma", 
                        model_configs : dict[str, tuple] = {},
                        max_rows : int | None = None,
                        num_workers : int = 4,
                        pin_memory : bool = False,
                        domain_input : bool = False,
                        npy_training : bool | str = False,
                        means_path : Path | str = "./means_library",
                        prediction_list : list[str] | list[None] = [None],
                        synthetic_background : bool = False,
                        particle_type : str = "electron"
                        ) -> None:
    """
    Run saved models on MC and data datasets and save predictions as CSVs.

    Arguments:
    - models_path (Path or str): Path to the directory containing the model files.
    - csv_path (Path or str): Directory for the generated prediction CSVs.
    - h5_egam_files (list of Path or str): List of paths to the H5 Egamma files.
    - h5_data_files (list of Path or str): List of paths to the H5 data files.

    Keywords:
    - model_kwargs_dict (dict): Model constructor keyword arguments keyed by
      prediction name.
    - batch_size (int): Samples per inference batch. Default is 4096.
    - means, stds (tuple or None): Input normalization values; loaded from
      ``means_path`` when absent.
    - exclude_fields (dict or None): Feature fields used for filtering and
      exclusion.
    - valid_fields (dict or None): Feature fields used for filtering and
      exclusion.
    - mixture_ratio (float or None): Main-file fraction for mixed sampling.
      Default is 0.66.
    - mix_seed (int): Mixture sampling seed. Default is 42.
    - model_type (str): Select ``"egamma"`` or ``"pair"`` models/datasets.
      Default is ``"egamma"``.
    - model_configs (dict): Prediction names mapped to target normalization
      and GeV-conversion flags.
    - max_rows (int or None): Maximum number of predictions written per file.
    - num_workers (int): DataLoader worker count. Default is 4.
    - pin_memory (bool): Whether DataLoader pins memory. Default is False.
    - domain_input (bool): Append the domain label to eventwise inputs.
    - npy_training (bool or str): Use saved NumPy datasets when truthy.
    - means_path (Path or str): Directory containing normalization files.
    - prediction_list (list): Prediction names to process. Default is
      ``[None]``.

    Returns:
    - None: Writes prediction CSV files under ``csv_path``.
    """
    models_path = Path(models_path)
    csv_path = Path(csv_path)
    means_path = Path(means_path)
    data_type = _misc_._particle_feature_name(particle_type)

    if (not means or not stds):
        means_dataset = _class_.H5EgammaDataset(
                        files=h5_egam_files[0],
                        #mix_files=h5_data_files,
                        #mixture_ratio=0.66,
                        exclude_features=["truth"],
                        #exclude_fields = valid_fields,
                        y_source = "tracks",
                        y_field = None,
                    )
        means, stds = load_means_stds(means_path, data_type, exclude_features=["truth"], exclude_fields=exclude_fields, dataset=means_dataset)
        #means, stds = _misc_.compute_mean_std(means_dataset, sample_size = 300_000, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
        means_dataset.close()

    if npy_training:
        mc_dataset = _class_.NPYDataset(
            npy_training,
            target_column = None,
            dataset_type = "validation",
            source = "mc"
        )
        data_dataset = _class_.NPYDataset(
            npy_training,
            target_column = None,
            dataset_type = "validation",
            source = "data"
        )
        particle_size = mc_dataset.feature_length
        event_size = mc_dataset.eventwise_length

    elif model_type == "egamma":
        mc_dataset = _class_.H5EgammaDataset(
            files=h5_egam_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = "truth",
            y_field = ["eta", "phi"],
        )
        data_dataset = _class_.H5EgammaDataset(
            files=h5_data_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = data_type,
            y_field = ["eta", "phi"],
        )

        pair_mc_dataset = _class_.ZPairDataset(
            files=h5_egam_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = data_type,
            y_field = None
        )
        pair_data_dataset = _class_.ZPairDataset(
            files=h5_data_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = data_type,
            y_field = None
        )

        particle_size = len([field for field in mc_dataset.fields if not field.startswith("eventwise_")])
        event_size = len([field for field in mc_dataset.fields if field.startswith("eventwise_")])

    elif model_type == "pair":
        mc_dataset = _class_.ZPairDataset(
            files=h5_egam_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = data_type,
            y_field = ["z0", "sig_z0"],
        )
        
        data_dataset = _class_.ZPairDataset(
            files=h5_data_files,
            exclude_features=["truth"],
            exclude_fields = exclude_fields,
            valid_fields = valid_fields,
            y_source = data_type,
            y_field = ["z0", "sig_z0"],
        )

        particle_size = len([field for field in mc_dataset.fields if not field.startswith("eventwise_")]) // 2
        event_size = len([field for field in mc_dataset.fields if field.startswith("eventwise_")])
        target_size = len([field for field in mc_dataset.y_fields])

    else:
        raise ValueError(f"Invalid model_type: {model_type}. Must be 'egamma' or 'pair'.")

    if domain_input:
        event_size += 1

    for model_str in models_path.glob("*.pth"):
        name = model_str.stem
        name_parts = name.split("_")
        prediction_name = (
            f"{name_parts[-2]}_{name_parts[-1]}"
            if name_parts[-1] == "logvar"
            else name_parts[-1]
        )

        if prediction_name not in prediction_list and name_parts[-1] not in prediction_list:
            continue

        if (name_parts[1] == "pair" and model_type == "egamma"):
            print(f"Skipping model {name} because it is a pair model and model_type is 'egamma'.")
            continue
        if (name_parts[1] != "pair" and model_type == "pair"):
            print(f"Skipping model {name} because it is an egammas model and model_type is 'pair'.")
            continue
        if (name_parts[-1] == "new" or name_parts[-1] == "old"):
            print(f"Skipping model {name} because it is a non-normal model.")
            continue

        csv_mc_file = csv_path / f"{prediction_name}_{model_type}_predictions_mc.csv"
        csv_data_file = csv_path / f"{prediction_name}_{model_type}_predictions_data.csv"
        model_kwargs = model_kwargs_dict[prediction_name]

        print(f"Processing model: {model_str.name}")
        if model_type == "egamma":
            model = _neural_.ParticleOriginNetwork(
                particle_size,
                event_size,
                **model_kwargs,
            )
        elif model_type == "pair" and name_parts[-1] != "origin":
            model = _neural_.ParticlePairNetwork(
                particle_size,
                event_size,
                **model_kwargs,
            )
        else:
            model = _neural_.ParticlePairNetwork(
                target_size + 2,
                event_size,
                **model_kwargs,
            )
        model.load_state_dict(torch.load(model_str, map_location=torch.device("cpu")))
        model.eval()

        try:
            config_tuple = model_configs[prediction_name]
            norm_target, gev_target = config_tuple
        except KeyError:
            norm_target, gev_target = False, False

        variance_target = False

        if name_parts[-1] == "logvar":
            variance_target = True
            csv_mc_file = csv_path / f"{name_parts[-2]}_{name_parts[-1]}_{model_type}_predictions_mc.csv"
            csv_data_file = csv_path / f"{name_parts[-2]}_{name_parts[-1]}_{model_type}_predictions_data.csv"

        if (norm_target and prediction_name not in ["z", "origin"]):
            means_dataset = _class_.H5EgammaDataset(
                            files=h5_egam_files[0],
                            exclude_features=["truth"],
                            y_source = "tracks",
                            y_field = None,
                        )
            means_t, stds_t = load_means_stds(means_path, data_type, include_fields={data_type: [prediction_name]}, dataset=means_dataset)
            norm_target = (means_t[0], stds_t[0])
        elif norm_target and name_parts[-1] == "z":
            norm_target = (55_000, 40_000) #Temporary z_target solution

        if name_parts[-1] != "origin":
            mc_loader = DataLoader(mc_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
            data_loader = DataLoader(data_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

            if domain_input:
                mc_predictions = _train_.predict(model, mc_loader, means=means, stds=stds, norm_target=norm_target, variance_target=variance_target, gev_target=gev_target, domain_input=0)
                data_predictions = _train_.predict(model, data_loader, means=means, stds=stds, norm_target=norm_target, variance_target=variance_target, gev_target=gev_target, domain_input=1)
            else:
                mc_predictions = _train_.predict(model, mc_loader, means=means, stds=stds, norm_target=norm_target, variance_target=variance_target, gev_target=gev_target)
                data_predictions = _train_.predict(model, data_loader, means=means, stds=stds, norm_target=norm_target, variance_target=variance_target, gev_target=gev_target)
            np.savetxt(csv_mc_file, mc_predictions[:max_rows], delimiter=",")
            np.savetxt(csv_data_file, data_predictions[:max_rows], delimiter=",")

        else:
            means_dataset = _class_.H5EgammaDataset(
                            files=h5_egam_files[0],
                            exclude_features=["truth"],
                            y_source = "tracks",
                            y_field = None,
                        )
            means_t, stds_t = load_means_stds(means_path, data_type, include_fields={data_type: ["z0", "sig_z0"]}, dataset=means_dataset)
            means_t, stds_t = means_t[0], stds_t[0]

            mc_loader = DataLoader(mc_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
            data_loader = DataLoader(data_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
            mc_targets = []
            data_targets = []
            eventwise_mc = []
            eventwise_data = []

            mc_length = len(mc_loader)
            data_length = len(data_loader)
            for batch, data in enumerate(mc_loader):
                _, _, eventwise, target, domain = data
                mc_targets.append(target.numpy())
                if domain_input:
                    eventwise_mc.append(torch.column_stack((eventwise, domain.to(dtype=eventwise.dtype))).numpy())
                else:
                    eventwise_mc.append(eventwise.numpy())
                print(200*" ", end='\r')  # Clear the line
                print(f"MC loading batch {batch+1}/{mc_length}", end='\r')
            for batch, data in enumerate(data_loader):
                _, _, eventwise, target, domain = data
                data_targets.append(target.numpy())
                if domain_input:
                    eventwise_data.append(torch.column_stack((eventwise, domain.to(dtype=eventwise.dtype))).numpy())
                else:
                    eventwise_data.append(eventwise.numpy())
                print(200*" ", end='\r')  # Clear the line
                print(f"Data loading batch {batch+1}/{data_length}", end='\r')
            print(200*" ", end='\r')

            means_e = means[1].detach().numpy()
            stds_e = stds[1].detach().numpy()

            if domain_input:
                means_e = np.append(means_e, 0)
                stds_e = np.append(stds_e, 1)

            mc_targets = (np.concatenate(mc_targets) - means_t.detach().numpy()) / stds_t.detach().numpy()
            data_targets = (np.concatenate(data_targets) - means_t.detach().numpy()) / stds_t.detach().numpy()
            eventwise_mc = (np.concatenate(eventwise_mc) - means_e) / stds_e
            eventwise_data = (np.concatenate(eventwise_data) - means_e) / stds_e

            type_paired_predictions_mc = np.loadtxt(csv_path / "type_paired_predictions_mc.csv", delimiter=",") / 5.0
            isolation_paired_predictions_mc = np.loadtxt(csv_path / "isolation_paired_predictions_mc.csv", delimiter=",") / 5.0
            type_paired_predictions_data = np.loadtxt(csv_path / "type_paired_predictions_data.csv", delimiter=",") / 5.0
            isolation_paired_predictions_data = np.loadtxt(csv_path / "isolation_paired_predictions_data.csv", delimiter=",") / 5.0

            if mc_targets.shape[0] != type_paired_predictions_mc.shape[0]:
                mc_targets = mc_targets[:type_paired_predictions_mc.shape[0]]
                eventwise_mc = eventwise_mc[:type_paired_predictions_mc.shape[0]]
            if data_targets.shape[0] != type_paired_predictions_mc.shape[0]:
                data_targets = data_targets[:type_paired_predictions_mc.shape[0]]
                eventwise_data = eventwise_data[:type_paired_predictions_mc.shape[0]]

            mc_inputs_1 = np.column_stack((mc_targets[:, 0, :], type_paired_predictions_mc[:, 0], isolation_paired_predictions_mc[:, 0]))
            mc_inputs_2 = np.column_stack((mc_targets[:, 1, :], type_paired_predictions_mc[:, 1], isolation_paired_predictions_mc[:, 1]))
            data_inputs_1 = np.column_stack((data_targets[:, 0, :], type_paired_predictions_data[:, 0], isolation_paired_predictions_data[:, 0]))
            data_inputs_2 = np.column_stack((data_targets[:, 1, :], type_paired_predictions_data[:, 1], isolation_paired_predictions_data[:, 1]))
            
            mc_inputs = (torch.from_numpy(mc_inputs_1).float(), torch.from_numpy(mc_inputs_2).float())
            data_inputs = (torch.from_numpy(data_inputs_1).float(), torch.from_numpy(data_inputs_2).float())
            eventwise_mc = torch.from_numpy(eventwise_mc).float()
            eventwise_data = torch.from_numpy(eventwise_data).float()

            if synthetic_background:
                mc_synth_input = _train_._create_synthetic_background(mc_inputs)
                data_synth_input = _train_._create_synthetic_background(data_inputs)
                mc_inputs = torch.cat((mc_inputs[0], mc_synth_input[0]), dim=0), torch.cat((mc_inputs[1], mc_synth_input[1]), dim=0)
                data_inputs = torch.cat((data_inputs[0], data_synth_input[0]), dim=0), torch.cat((data_inputs[1], data_synth_input[1]), dim=0)
                eventwise_mc = torch.row_stack((eventwise_mc, eventwise_mc))
                eventwise_data = torch.row_stack((eventwise_data, eventwise_data))

            num_batches = int(np.ceil(mc_inputs[0].shape[0] / batch_size))

            origin_predictions_mc = []
            origin_predictions_data = []
            for batch in range(num_batches):
                start_idx = batch * batch_size
                end_idx = min((batch + 1) * batch_size, mc_inputs[0].shape[0])
                mc_batch_inputs = (mc_inputs[0][start_idx:end_idx], mc_inputs[1][start_idx:end_idx])
                data_batch_inputs = (data_inputs[0][start_idx:end_idx], data_inputs[1][start_idx:end_idx])
                eventwise_mc_batch = eventwise_mc[start_idx:end_idx]
                eventwise_data_batch = eventwise_data[start_idx:end_idx]

                origin_predictions_mc_batch = model(*mc_batch_inputs, eventwise_mc_batch)
                origin_predictions_data_batch = model(*data_batch_inputs, eventwise_data_batch)
                origin_predictions_mc.append(origin_predictions_mc_batch.detach().numpy())
                origin_predictions_data.append(origin_predictions_data_batch.detach().numpy())
                print(200*" ", end='\r')  # Clear the line
                print(f"Origin model predictions batch {batch+1}/{num_batches}", end='\r')
            print(200*" ", end='\r')

            origin_predictions_mc = np.concatenate(origin_predictions_mc, axis=0)
            origin_predictions_data = np.concatenate(origin_predictions_data, axis=0)

            np.savetxt(csv_mc_file, origin_predictions_mc[:max_rows], delimiter=",")
            np.savetxt(csv_data_file, origin_predictions_data[:max_rows], delimiter=",")



        if model_type == "egamma" and not npy_training:
            mc_pair_predictions = electron_predictions_to_pair_predictions(mc_predictions, mc_dataset, pair_mc_dataset)
            data_pair_predictions = electron_predictions_to_pair_predictions(data_predictions, data_dataset, pair_data_dataset)

            csv_mc_pair_file = csv_path / f"{name_parts[-1]}_paired_predictions_mc.csv"
            csv_data_pair_file = csv_path / f"{name_parts[-1]}_paired_predictions_data.csv"
            if name_parts[-1] == "logvar":
                csv_mc_pair_file = csv_path / f"{name_parts[-2]}_{name_parts[-1]}_paired_predictions_mc.csv"
                csv_data_pair_file = csv_path / f"{name_parts[-2]}_{name_parts[-1]}_paired_predictions_data.csv"

            np.savetxt(csv_mc_pair_file, mc_pair_predictions[:max_rows], delimiter=",")
            np.savetxt(csv_data_pair_file, data_pair_predictions[:max_rows], delimiter=",")

            pair_mc_dataset.close()
            pair_data_dataset.close()
    if model_type == "pair":
        try:
            eta_truth_mc = np.loadtxt(csv_path / "eta_pair_truth_mc.csv", delimiter=",")
            phi_truth_mc = np.loadtxt(csv_path / "phi_pair_truth_mc.csv", delimiter=",")
            eta_atlas_data = np.loadtxt(csv_path / "eta_pair_atlas_data.csv", delimiter=",")
            phi_atlas_data = np.loadtxt(csv_path / "phi_pair_atlas_data.csv", delimiter=",")

            pt_predictions_mc = np.loadtxt(csv_path / "pt_paired_predictions_mc.csv", delimiter=",")
            pt_predictions_data = np.loadtxt(csv_path / "pt_paired_predictions_data.csv", delimiter=",")
            pt_logvar_predictions_mc = np.loadtxt(csv_path / "pt_logvar_paired_predictions_mc.csv", delimiter=",")
            pt_logvar_predictions_data = np.loadtxt(csv_path / "pt_logvar_paired_predictions_data.csv", delimiter=",")
        except FileNotFoundError:
            print("Required CSV files for z mass calculation not found. Skipping z mass calculation.")
            return 1

        if synthetic_background:
            pt_predictions_mc = append_synthetic_background(pt_predictions_mc.T)
            pt_predictions_data = append_synthetic_background(pt_predictions_data.T)
            pt_logvar_predictions_mc = append_synthetic_background(pt_logvar_predictions_mc.T)
            pt_logvar_predictions_data = append_synthetic_background(pt_logvar_predictions_data.T)
            eta_truth_mc = append_synthetic_background(eta_truth_mc.T)
            eta_atlas_data = append_synthetic_background(eta_atlas_data.T)
            phi_truth_mc = append_synthetic_background(phi_truth_mc.T)
            phi_atlas_data = append_synthetic_background(phi_atlas_data.T)

        else:
            pt_predictions_mc = pt_predictions_mc.T
            pt_predictions_data = pt_predictions_data.T
            pt_logvar_predictions_mc = pt_logvar_predictions_mc.T
            pt_logvar_predictions_data = pt_logvar_predictions_data.T
            eta_truth_mc = eta_truth_mc.T
            phi_truth_mc = phi_truth_mc.T
            eta_atlas_data = eta_atlas_data.T
            phi_atlas_data = phi_atlas_data.T

        p1_mc = (pt_predictions_mc[0], eta_truth_mc[0], phi_truth_mc[0])
        p1_mc_err = (pt_logvar_predictions_mc[0], np.zeros_like(eta_truth_mc[0]), np.zeros_like(phi_truth_mc[0])) #Assumes 0 error for eta and phi, as error is dominated by pt error
        p2_mc = (pt_predictions_mc[1], eta_truth_mc[1], phi_truth_mc[1])
        p2_mc_err = (pt_logvar_predictions_mc[1], np.zeros_like(eta_truth_mc[1]), np.zeros_like(phi_truth_mc[1]))

        p1_data = (pt_predictions_data[0], eta_atlas_data[0], phi_atlas_data[0])
        p1_data_err = (pt_logvar_predictions_data[0], np.zeros_like(eta_atlas_data[0]), np.zeros_like(phi_atlas_data[0]))
        p2_data = (pt_predictions_data[1], eta_atlas_data[1], phi_atlas_data[1])
        p2_data_err = (pt_logvar_predictions_data[1], np.zeros_like(eta_atlas_data[1]), np.zeros_like(phi_atlas_data[1]))

        z_pair_mc = _misc_.compute_z_mass_with_error(p1_mc, p1_mc_err, p2_mc, p2_mc_err)
        z_pair_data = _misc_.compute_z_mass_with_error(p1_data, p1_data_err, p2_data, p2_data_err)

        np.savetxt(csv_path / "z_pair_predictions_mc.csv", z_pair_mc[0][:max_rows], delimiter=",")
        np.savetxt(csv_path / "z_logvar_pair_predictions_mc.csv", z_pair_mc[1][:max_rows], delimiter=",")
        np.savetxt(csv_path / "z_pair_predictions_data.csv", z_pair_data[0][:max_rows], delimiter=",")
        np.savetxt(csv_path / "z_logvar_pair_predictions_data.csv", z_pair_data[1][:max_rows], delimiter=",")

    return 1

def append_synthetic_background(variable_pair : np.ndarray) -> np.ndarray:
    """
    Append synthetic background samples to a variable pair array.

    Arguments:
    - variable_pair (np.ndarray): Array of shape (N, 2) representing the
      variable pairs.

    Returns:
    - np.ndarray: Array of shape (2N, 2) with synthetic background samples
      appended.
    """
    if variable_pair.ndim != 2 or variable_pair.shape[0] != 2:
        raise ValueError("Input array must have shape (2, N)")
    variable_pair_tuple = torch.from_numpy(variable_pair[0]).float(), torch.from_numpy(variable_pair[1]).float()
    synthetic_background = _train_._create_synthetic_background(variable_pair_tuple)
    nympy_background = np.array((synthetic_background[0].detach().numpy(), synthetic_background[1].detach().numpy()))
    combined_array = np.concatenate((variable_pair, nympy_background), axis=1)

    return combined_array
    
def datasets_to_csv_files(
    h5_mc_files: list[Path] | list[str],
    h5_data_files: list[Path] | list[str],
    csv_path: Path | str,
    exclude_fields: dict[str, bool] | None = None,
    valid_fields: dict[str, bool] | None = None,
    batch_size: int = 4096,
    max_rows: int | None = None,
    num_workers: int = 4,
    pin_memory: bool = False,
    synthetic_background: bool = False,
    particle_type: str = "electron",
) -> None:
    """
    Export MC and data kinematic, identification, isolation, origin, and
    invariant-mass values to CSV files.

    Arguments:
    - h5_mc_files (list of Path or str): HDF5 Monte Carlo files.
    - h5_data_files (list of Path or str): HDF5 data files.
    - csv_path (Path or str): Directory for the generated CSV files.

    Keywords:
    - valid_fields (dict or None): Fields required to be finite and excluded
      from feature inputs. Default is None.
    - exclude_fields (dict or None): Fields to be excluded from the dataset.
      Default is None.
    - batch_size (int): Base batch size; target-only loaders use four times
      this size. Default is 4096.
    - max_rows (int or None): Maximum rows written to each output file.
    - num_workers (int): DataLoader worker count. Default is 4.
    - pin_memory (bool): Whether DataLoader pins memory. Default is False.

    Returns:
    - None: Writes the derived truth, atlas, and pair quantities to
      ``csv_path``.
    """
    csv_path = Path(csv_path)
    mc_y_fields = ["pt", "eta", "phi", "truthType", "passid_Loose", "passiso_Loose_VarRad"]
    data_y_fields = ["pt", "eta", "phi", "passid_Loose", "passiso_Loose_VarRad", "charge"]
    data_type = _misc_._particle_feature_name(particle_type)
    mc_dataset = _class_.H5EgammaDataset(
        files=h5_mc_files,
        exclude_features=["truth", "cells", "tracks"],
        exclude_fields=exclude_fields,
        valid_fields=valid_fields,
        y_source="truth",
        y_field=mc_y_fields,
        fallback_source=data_type,
    )
    mc_atlas_dataset = _class_.H5EgammaDataset(
        files=h5_mc_files,
        exclude_features=["truth", "cells", "tracks"],
        exclude_fields=exclude_fields,
        valid_fields=valid_fields,
        y_source=data_type,
        y_field=["pt", "eta", "phi", "charge"],
    )    
    data_dataset = _class_.H5EgammaDataset(
        files=h5_data_files,
        exclude_features=["truth", "cells", "tracks"],
        exclude_fields=exclude_fields,
        valid_fields=valid_fields,
        y_source=data_type,
        y_field=data_y_fields,
    )
    mc_loader = DataLoader(_misc_._TargetOnlyDataset(mc_dataset), batch_size=batch_size*4, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    data_loader = DataLoader(_misc_._TargetOnlyDataset(data_dataset), batch_size=batch_size*4, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    mc_atlas_loader = DataLoader(_misc_._TargetOnlyDataset(mc_atlas_dataset), batch_size=batch_size*4, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    mc_length = len(mc_loader)
    data_length = len(data_loader)
    mc_atlas_length = len(mc_atlas_loader)
    mc_varnum = len(mc_y_fields) + 4
    data_varnum = len(data_y_fields)

    mc_variables = [[]] * mc_varnum
    data_variables = [[]] * data_varnum

    for i in range(mc_varnum):
        mc_variables[i] = []
    for i in range(data_varnum):
        data_variables[i] = []
    
    for batch, target in enumerate(mc_loader):
        for i in range(mc_varnum - 4):
            mc_variables[i].append(target[:, i].numpy())
        print(200*" ", end='\r')  # Clear the line
        print(f"MC loading batch {batch+1}/{mc_length}", end='\r')

    for batch, target in enumerate(mc_atlas_loader):
        for i in range(4):
            mc_variables[i + mc_varnum - 4].append(target[:, i].numpy())
        print(200*" ", end='\r')  # Clear the line
        print(f"MC Atlas loading batch {batch+1}/{mc_atlas_length}", end='\r')

    for i in range(mc_varnum):
        mc_variables[i] = np.concatenate(mc_variables[i])

    for batch, target in enumerate(data_loader):
        for i in range(data_varnum):
            data_variables[i].append(target[:, i].numpy())
        print(200*" ", end='\r')  # Clear the line
        print(f"Data loading batch {batch+1}/{data_length}", end='\r')
    print(200*" ", end='\r') 

    for i in range(data_varnum):
        data_variables[i] = np.concatenate(data_variables[i])

    name_list = ["pt", "eta", "phi", "type", "isolation"]

    for i in range(3):
        np.savetxt(csv_path / f"{name_list[i]}_egamma_truth_mc.csv", mc_variables[i][:max_rows], delimiter=",")
        np.savetxt(csv_path / f"{name_list[i]}_egamma_atlas_mc.csv", mc_variables[i+6][:max_rows], delimiter=",")
        np.savetxt(csv_path / f"{name_list[i]}_egamma_atlas_data.csv", data_variables[i][:max_rows], delimiter=",")

    np.savetxt(csv_path / f"{name_list[3]}_egamma_truth_mc.csv", mc_variables[3][:max_rows], delimiter=",")
    np.savetxt(csv_path / f"{name_list[3]}_egamma_atlas_mc.csv", mc_variables[4][:max_rows], delimiter=",")
    np.savetxt(csv_path / f"{name_list[4]}_egamma_atlas_mc.csv", mc_variables[5][:max_rows], delimiter=",")

    for i in range(2):
        np.savetxt(csv_path / f"{name_list[i+3]}_egamma_atlas_data.csv", data_variables[i+3][:max_rows], delimiter=",")

    mc_pair_dataset = _class_.ZPairDataset(
        files=h5_mc_files,
        exclude_features=["truth", "cells", "tracks"],
        exclude_fields=exclude_fields,
        valid_fields=valid_fields,
        y_source=data_type,
        y_field=["truthOrigin"],
    )
    data_pair_dataset = _class_.ZPairDataset(
        files=h5_data_files,
        exclude_features=["truth", "cells", "tracks"],
        exclude_fields=exclude_fields,
        valid_fields=valid_fields,
        y_source=data_type,
        y_field=["passid_Loose"],
    )

    mc_pair_loader = DataLoader(_misc_._TargetOnlyDataset(mc_pair_dataset), batch_size=batch_size*4, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    origin_truth_mc = []
    for target in mc_pair_loader:
        e1_origin = target[:, 0] == 13
        e2_origin = target[:, 1] == 13
        origin_truth_mc.append(e1_origin * e2_origin) 
        print(200*" ", end='\r')  # Clear the line
        print(f"Pair loading batch {batch+1}/{data_length}", end='\r')
    origin_truth_mc = np.concatenate(origin_truth_mc)
    print(200*" ", end='\r')

    mc_variables_pair = [[]] * mc_varnum
    data_variables_pair = [[]] * data_varnum

    for i in range(len(mc_variables_pair)):
        mc_variables_pair[i] = electron_predictions_to_pair_predictions(mc_variables[i], mc_dataset, mc_pair_dataset)
    for i in range(len(data_variables_pair)):
        data_variables_pair[i] = electron_predictions_to_pair_predictions(data_variables[i], data_dataset, data_pair_dataset)

    if synthetic_background:
        mc_pt_truth = append_synthetic_background(np.array(mc_variables_pair[0]).T)
        mc_eta_truth = append_synthetic_background(np.array(mc_variables_pair[1]).T)
        mc_phi_truth = append_synthetic_background(np.array(mc_variables_pair[2]).T)

        mc_pt_atlas = append_synthetic_background(np.array(mc_variables_pair[6]).T)
        mc_eta_atlas = append_synthetic_background(np.array(mc_variables_pair[7]).T)
        mc_phi_atlas = append_synthetic_background(np.array(mc_variables_pair[8]).T)

        data_pt_atlas = append_synthetic_background(np.array(data_variables_pair[0]).T)
        data_eta_atlas = append_synthetic_background(np.array(data_variables_pair[1]).T)
        data_phi_atlas = append_synthetic_background(np.array(data_variables_pair[2]).T)

        mc_type_atlas = append_synthetic_background(np.array(mc_variables_pair[4]).T)
        mc_charge_atlas = append_synthetic_background(np.array(mc_variables_pair[9]).T)
        data_type_atlas = append_synthetic_background(np.array(data_variables_pair[3]).T)
        data_charge_atlas = append_synthetic_background(np.array(data_variables_pair[5]).T)

    else:
        mc_pt_truth = mc_variables_pair[0].T
        mc_eta_truth = mc_variables_pair[1].T
        mc_phi_truth = mc_variables_pair[2].T

        mc_pt_atlas = mc_variables_pair[6].T
        mc_eta_atlas = mc_variables_pair[7].T
        mc_phi_atlas = mc_variables_pair[8].T
        
        data_pt_atlas = data_variables_pair[0].T
        data_eta_atlas = data_variables_pair[1].T
        data_phi_atlas = data_variables_pair[2].T

        mc_type_atlas = mc_variables_pair[4].T
        mc_charge_atlas = mc_variables_pair[9].T
        data_type_atlas = data_variables_pair[3].T
        data_charge_atlas = data_variables_pair[5].T
    
    z_mass_truth_mc = _misc_.compute_z_mass(mc_pt_truth[0], mc_eta_truth[0], mc_phi_truth[0], mc_pt_truth[1], mc_eta_truth[1], mc_phi_truth[1])
    z_mass_atlas_mc = _misc_.compute_z_mass(mc_pt_atlas[0], mc_eta_atlas[0], mc_phi_atlas[0], mc_pt_atlas[1], mc_eta_atlas[1], mc_phi_atlas[1])
    z_mass_atlas_data = _misc_.compute_z_mass(data_pt_atlas[0], data_eta_atlas[0], data_phi_atlas[0], data_pt_atlas[1], data_eta_atlas[1], data_phi_atlas[1])

    origin_atlas_mc = ((mc_type_atlas[0] == 1) & (mc_pt_atlas[0]/1000.0 > 10.0) & (mc_type_atlas[1] == 1) & (mc_pt_atlas[1]/1000.0 > 10.0) & (mc_charge_atlas[0] * mc_charge_atlas[1] == -1))
    origin_atlas_data = ((data_type_atlas[0] == 1) & (data_pt_atlas[0]/1000.0 > 10.0) & (data_type_atlas[1] == 1) & (data_pt_atlas[1]/1000.0 > 10.0) & (data_charge_atlas[0] * data_charge_atlas[1] == -1))

    if synthetic_background:
        origin_truth_mc = np.concatenate((origin_truth_mc, np.zeros_like(origin_truth_mc)))

    np.savetxt(csv_path / "origin_pair_truth_mc.csv", origin_truth_mc[:max_rows], delimiter=",")
    np.savetxt(csv_path / "origin_pair_atlas_mc.csv", origin_atlas_mc[:max_rows], delimiter=",")
    np.savetxt(csv_path / "origin_pair_atlas_data.csv", origin_atlas_data[:max_rows], delimiter=",")

    np.savetxt(csv_path / "z_pair_truth_mc.csv", z_mass_truth_mc[:max_rows] / 1000.0, delimiter=",")
    np.savetxt(csv_path / "z_pair_atlas_mc.csv", z_mass_atlas_mc[:max_rows] / 1000.0, delimiter=",")
    np.savetxt(csv_path / "z_pair_atlas_data.csv", z_mass_atlas_data[:max_rows] / 1000.0, delimiter=",")

    for i in range(3):
        np.savetxt(csv_path / f"{name_list[i]}_pair_truth_mc.csv", mc_variables_pair[i][:max_rows], delimiter=",")
        np.savetxt(csv_path / f"{name_list[i]}_pair_atlas_mc.csv", mc_variables_pair[i+6][:max_rows], delimiter=",")
        np.savetxt(csv_path / f"{name_list[i]}_pair_atlas_data.csv", data_variables_pair[i][:max_rows], delimiter=",")

    np.savetxt(csv_path / f"{name_list[3]}_pair_truth_mc.csv", mc_variables_pair[3][:max_rows], delimiter=",")
    np.savetxt(csv_path / f"{name_list[3]}_pair_atlas_mc.csv", mc_variables_pair[4][:max_rows], delimiter=",")
    np.savetxt(csv_path / f"{name_list[4]}_pair_atlas_mc.csv", mc_variables_pair[5][:max_rows], delimiter=",")

    for i in range(2):
        np.savetxt(csv_path / f"{name_list[i+3]}_pair_atlas_data.csv", data_variables_pair[i+3][:max_rows], delimiter=",")


def save_data_subset(
    h5_files: list[Path] | list[str],
    npy_file_path: Path | str,
    data_name: str,
    batch_size: int = 1024,
    sample_size: int = 20_000,
    y_source: str = "truth",
    y_field: str | None = None,
    fallback_source: str | None = None,
    fallback_field: str | None = None,
    exclude_features: list[str] | None = None,
    exclude_fields: dict[str, bool] | None = None,
    include_features: list[str] | None = None,
    include_fields: dict[str, bool] | None = None,
    valid_fields: dict[str, bool] | None = None,
    verbosity : int = 1,
    *,
    z_pair: bool = False,
    particle_type: str = "electron",
) -> int:
    """
    Save up to ``sample_size`` selected HDF5 samples as feature and target
    subset files.

    Arguments:
    - h5_files (list of Path or str): List of paths to the HDF5 files.
    - npy_file_path (Path or str): Output directory for the ``.npy`` feature
      array and target CSV.
    - data_name (str): Prefix identifying the subset (for example ``"sig"``).

    Keywords:
    - batch_size (int): Samples per batch. Default is 1024.
    - sample_size (int): Maximum number of samples to save. Default is 20,000.
    - y_source (str): Preferred target source. Default is ``"truth"``.
    - y_field (str, list of str, or None): Target field(s), or None for no
      target columns. Default is None.
    - fallback_source (str or None): Optional fallback target source.
      Defaults to the feature group selected by ``particle_type``.
    - fallback_field (str, list of str, or None): Position-matched fallback
      target field(s).
    - exclude_features (list of str or None): Feature groups to omit.
    - exclude_fields (dict or None): Feature names mapped to field names to
      omit.
    - include_features (list of str or None): Feature groups to keep.
    - include_fields (dict or None): Feature names mapped to field names to
      keep.
    - valid_fields (dict or None): Fields required to be finite for a row to
      be selected.
    - verbosity (int): Controls progress output. Default is 1.
    - z_pair (bool): Save lepton pairs from a ZPairDataset instead of individual
      particles.
    - particle_type (str): Particle type used to choose the default fallback
      source. Default is ``"electron"``.

    Returns:
    - int: Returns 1 upon successful completion.
    """
    npy_file_path = Path(npy_file_path)

    if not isinstance(z_pair, bool):
        raise TypeError("z_pair must be a boolean.")
    if fallback_source is None:
        fallback_source = _misc_._particle_feature_name(particle_type)

    data_path = npy_file_path / f"{data_name}_input_subset.npy"
    target_path = npy_file_path / f"{data_name}_target_subset.csv"

    if not npy_file_path.exists():
        npy_file_path.mkdir(parents=True, exist_ok=True)

    dataset_class = _class_.ZPairDataset if z_pair else _class_.H5EgammaDataset
    dataset = dataset_class(
        files=h5_files,
        exclude_features=exclude_features,
        exclude_fields=exclude_fields,
        include_features=include_features,
        include_fields=include_fields,
        valid_fields=valid_fields,
        y_source=y_source,
        y_field=y_field,
        fallback_source=fallback_source,
        fallback_field=fallback_field
    )

    sampler = ShuffledContiguousBatchSampler(len(dataset), batch_size=batch_size, dataset = dataset)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=4, pin_memory=False)

    data_list = []
    target_list = []
    for batch in loader:
        if z_pair:
            lepton1, lepton2, eventwise, target, _ = batch
            data_list.append(torch.cat((lepton1, lepton2, eventwise), dim=1).numpy())
            target = target.reshape(target.shape[0], -1)
        else:
            particle, eventwise, target, _ = batch
            data_list.append(torch.cat((particle, eventwise), dim=1).numpy())
        target_list.append(target.numpy())
        if len(data_list) * batch_size >= sample_size:
            break
        if verbosity > 0:
            print(200*" ", end='\r')
            print(f"Processed {len(data_list) * batch_size} samples out of {sample_size} for {data_name} subset.", end='\r')
    print(200*" ", end='\r')

    data_array = np.concatenate(data_list, axis=0)[:sample_size]
    target_array = np.concatenate(target_list, axis=0)[:sample_size]
    np.save(data_path, data_array)
    target_fields = dataset.y_fields
    if z_pair:
        target_fields = (
            [f"lepton1_{field}" for field in target_fields]
            + [f"lepton2_{field}" for field in target_fields]
        )
    np.savetxt(target_path, target_array, delimiter=',', header=','.join(target_fields), comments='')
    dataset.close()
    return 1