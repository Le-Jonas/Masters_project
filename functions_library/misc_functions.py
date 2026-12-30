from __future__ import annotations
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt
from datetime import date

from .model_training import predict
from .dataset_classes import (
    H5EgammaDataset,
    ZPairDataset,
    H5EgammaDatasetWrapper,
    _flatten_particle_features,
)


def _particle_feature_name(particle_type: str) -> str:
    feature_names = {
        "electron": "egammas",
        "muon": "muons",
        "tau": "taus",
    }
    try:
        return feature_names[particle_type]
    except KeyError as error:
        raise ValueError(
            f"Invalid particle_type: {particle_type!r}. "
            "Choose from 'electron', 'muon', or 'tau'."
        ) from error


class _FeatureOnlyDataset(Dataset):
    """Expose feature-only batched reads to DataLoader workers."""

    def __init__(self, dataset : Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index : int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dataset[index]

    def __getitems__(self, indices : list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.dataset.__getitems__(indices, include_target=False)

class _TargetOnlyDataset(Dataset):
    """Expose target-only batched reads to DataLoader workers."""

    def __init__(self, dataset : Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index : int) -> torch.Tensor:
        return self.dataset[index][-2]

    def __getitems__(self, indices : list[int]) -> list[torch.Tensor]:
        return self.dataset.__getitems__(indices, target_only=True)

def _h5_files_from_path(path : str | Path) -> list[Path]:
    """
    Given a path, return a list of H5 files. If the path is a file, return a list containing that file.
    If the path is a directory, return a sorted list of all H5 files in that directory.

    Arguments:
    - path (str or Path): The path to a file or directory.

    Returns:
    - list: A list of Path objects representing the H5 files.
    """
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(file for file in path.iterdir() if file.is_file() and file.suffix == ".h5")
    raise FileNotFoundError(f"H5 path does not exist: {path}")

def compute_z_mass(pt1 : float | np.ndarray[np.float64], eta1 : float | np.ndarray[np.float64], phi1 : float | np.ndarray[np.float64], pt2 : float | np.ndarray[np.float64], eta2 : float | np.ndarray[np.float64], phi2 : float | np.ndarray[np.float64], e1 : float | np.ndarray[np.float64] | None = None, e2 : float | np.ndarray[np.float64] | None = None) -> float | np.ndarray[np.float64]:
    """
    Compute the invariant mass of a particle pair from its kinematics.

    Arguments:
    - pt1, eta1, phi1: Transverse momentum, pseudorapidity, and azimuthal
      angle for the first particle; each may be a scalar or array.
    - pt2, eta2, phi2: Corresponding values for the second particle.
    - e1, e2: Optional particle energies. If either is None, both energies are
      estimated as ``pt * cosh(eta)``.

    Returns:
    - float or numpy.ndarray: Invariant mass value(s) for the particle pair(s).
    """
    if e1 is None or e2 is None:
        e1 = pt1 * np.cosh(eta1)
        e2 = pt2 * np.cosh(eta2)

    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)
    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)
    z_mass = np.sqrt(np.abs((e1 + e2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2))
    return z_mass

def compute_z_mass_on_device(pt1 : float | torch.Tensor, eta1 : float | torch.Tensor, phi1 : float | torch.Tensor, pt2 : float | torch.Tensor, eta2 : float | torch.Tensor, phi2 : float | torch.Tensor, e1 : float | torch.Tensor | None = None, e2 : float | torch.Tensor | None = None) -> float | torch.Tensor:
    """
    Compute the invariant mass of a particle pair from its kinematics.

    Arguments:
    - pt1, eta1, phi1: Transverse momentum, pseudorapidity, and azimuthal
      angle for the first particle; each may be a scalar or array.
    - pt2, eta2, phi2: Corresponding values for the second particle.
    - e1, e2: Optional particle energies. If either is None, both energies are
      estimated as ``pt * cosh(eta)``.

    Returns:
    - float or torch.Tensor: Invariant mass value(s) for the particle pair(s).
    """
    if e1 is None or e2 is None:
        e1 = pt1 * torch.cosh(eta1)
        e2 = pt2 * torch.cosh(eta2)

    px1 = pt1 * torch.cos(phi1)
    py1 = pt1 * torch.sin(phi1)
    pz1 = pt1 * torch.sinh(eta1)
    px2 = pt2 * torch.cos(phi2)
    py2 = pt2 * torch.sin(phi2)
    pz2 = pt2 * torch.sinh(eta2)
    z_mass = torch.sqrt(torch.abs((e1 + e2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2))
    return z_mass

def compute_z_mass_with_error(p1_data : tuple[np.ndarray, ...], p1_error : tuple[np.ndarray, ...], p2_data : tuple[np.ndarray, ...], p2_error : tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pair invariant masses and propagate their input uncertainties.

    Arguments:
    - p1_data, p2_data: Tuples containing ``(pt, eta, phi)`` or
      ``(pt, eta, phi, energy)`` arrays for each particle.
    - p1_error, p2_error: Tuples of corresponding standard errors. For
      three-field inputs, energy and its uncertainty are derived from ``pt``
      and ``eta``.

    Returns:
    - tuple: ``(z_mass, z_mass_error)`` arrays containing the invariant masses
      and propagated uncertainties.
    """
    if len(p1_data) not in (3, 4) or len(p2_data) != len(p1_data):
        raise ValueError("Particle data must both contain (pt, eta, phi) or (pt, eta, phi, energy).")
    if len(p1_error) != len(p1_data) or len(p2_error) != len(p2_data):
        raise ValueError("Each particle's errors must match the number of its data fields.")

    pt1, eta1, phi1 = p1_data[:3]
    pt2, eta2, phi2 = p2_data[:3]
    pt1_err, eta1_err, phi1_err = p1_error[:3]
    pt2_err, eta2_err, phi2_err = p2_error[:3]

    has_supplied_energies = (
        len(p1_data) == 4 and p1_data[3] is not None and p2_data[3] is not None
    )
    if has_supplied_energies:
        e1, e2 = p1_data[3], p2_data[3]
        e1_err, e2_err = p1_error[3], p2_error[3]
        de1_dpt1 = de2_dpt2 = 0
        de1_deta1 = de2_deta2 = 0
    else:
        e1 = pt1 * np.cosh(eta1)
        e2 = pt2 * np.cosh(eta2)
        e1_err = e2_err = 0
        de1_dpt1 = np.cosh(eta1)
        de2_dpt2 = np.cosh(eta2)
        de1_deta1 = pt1 * np.sinh(eta1)
        de2_deta2 = pt2 * np.sinh(eta2)

    x1 = pt1 * np.cos(phi1)
    y1 = pt1 * np.sin(phi1)
    z1 = pt1 * np.sinh(eta1)
    x2 = pt2 * np.cos(phi2)
    y2 = pt2 * np.sin(phi2)
    z2 = pt2 * np.sinh(eta2)

    z_mass = np.sqrt(np.abs((e1 + e2)**2 - (x1 + x2)**2 - (y1 + y2)**2 - (z1 + z2)**2))
    z_mass = np.maximum(z_mass, 1e-2)  # Avoid division by zero in error propagation

    px_sum = x1 + x2
    py_sum = y1 + y2
    pz_sum = z1 + z2
    e_sum = e1 + e2

    def mass_derivative(denergy, dpx, dpy, dpz):
        return (e_sum * denergy - px_sum * dpx - py_sum * dpy - pz_sum * dpz) / z_mass

    dmass_dpt1 = mass_derivative(de1_dpt1, np.cos(phi1), np.sin(phi1), np.sinh(eta1))
    dmass_dpt2 = mass_derivative(de2_dpt2, np.cos(phi2), np.sin(phi2), np.sinh(eta2))
    dmass_deta1 = mass_derivative(de1_deta1, 0, 0, pt1 * np.cosh(eta1))
    dmass_deta2 = mass_derivative(de2_deta2, 0, 0, pt2 * np.cosh(eta2))
    dmass_dphi1 = mass_derivative(0, -pt1 * np.sin(phi1), pt1 * np.cos(phi1), 0)
    dmass_dphi2 = mass_derivative(0, -pt2 * np.sin(phi2), pt2 * np.cos(phi2), 0)
    dmass_de1 = e_sum / z_mass
    dmass_de2 = e_sum / z_mass

    z_mass_error_squared = (
        (dmass_dpt1 * pt1_err)**2 +
        (dmass_deta1 * eta1_err)**2 +
        (dmass_dphi1 * phi1_err)**2 +
        (dmass_dpt2 * pt2_err)**2 +
        (dmass_deta2 * eta2_err)**2 +
        (dmass_dphi2 * phi2_err)**2
    )
    if has_supplied_energies:
        z_mass_error_squared += (dmass_de1 * e1_err)**2 + (dmass_de2 * e2_err)**2
    z_mass_error = np.sqrt(z_mass_error_squared)

    return z_mass, z_mass_error

def _selected_rows_for_files(h5_files : list[Path], mix_files : str | Path | list[Path] | None, mixture_ratio : float, mixture_seed : int) -> tuple[list[Path], list[np.ndarray]]:
    """Return the row selections used by H5EgammaDataset for each file."""
    if mix_files is None:
        dataset_mix_files = None
    elif isinstance(mix_files, (str, Path)):
        mix_path = Path(mix_files)
        dataset_mix_files = (
            sorted(
                file for file in mix_path.iterdir()
                if file.is_file() and file.suffix == ".h5"
            )
            if mix_path.is_dir()
            else [mix_path]
        )
    else:
        dataset_mix_files = list(mix_files)

    dataset = H5EgammaDataset(
        files=h5_files,
        mix_files=dataset_mix_files,
        mixture_ratio=mixture_ratio,
        mixture_seed=mixture_seed,
        y_field=None,
    )
    files = dataset.files
    valid_rows = dataset.valid_rows
    dataset.close()
    return files, valid_rows


def _find_predicted_Z_masses(files : list[str], models : dict[str, torch.nn.Module], device : torch.device, dataloader_kwargs : dict, valid_fields : dict, sample_size : int = 100_000, particle_type: str = "electron") -> np.ndarray:
    """
    Predict particle kinematics with separate models and calculate pair masses.

    Arguments:
    - files (list of str): HDF5 files containing the particle data.
    - models (dict): Models keyed by the kinematic variable names ``pt``,
      ``eta``, ``phi``, and ``e``.
    - device (torch.device): Device used for model inference.
    - dataloader_kwargs (dict): Keyword arguments used to construct prediction
      data loaders.
    - valid_fields (dict): Feature fields that must be finite in the pair
      dataset.

    Keywords:
    - sample_size (int): Sample size used to estimate input normalization
      values. Default is 100,000.
    - particle_type (str): Particle type to use. Default is ``"electron"``.

    Returns:
    - numpy.ndarray: Predicted invariant masses for the selected pairs.
    """

    feature_name = _particle_feature_name(particle_type)

    variables = ["pt", "eta", "phi", "e"]
    prediction_dict = {}

    dataset_mean = H5EgammaDataset(files, exclude_features=["truth"], exclude_fields={feature_name: ["truthOrigin", "truthType"]}, y_field=None)
    means, stds = compute_mean_std(dataset_mean, sample_size=sample_size, batch_size=dataloader_kwargs["batch_size"], num_workers=dataloader_kwargs["num_workers"], pin_memory=dataloader_kwargs["pin_memory"], persistent_workers=dataloader_kwargs["persistent_workers"])
    feature_means, event_means = means
    feature_stds, event_stds = stds
    dataset_mean.close()

    parent_dataset = ZPairDataset(files, exclude_features=["truth"], exclude_fields={feature_name: ["truthOrigin", "truthType"]}, y_source="truth", fallback_source=feature_name, y_field=["pt", "eta", "phi", "e"], valid_fields=valid_fields)

    for var in variables:
        print(f"Predicting {var} for Z mass calculation...")
        if var not in models.keys():
            raise ValueError(f"Model for variable '{var}' is missing in the provided models dictionary.")

        loc = dataset_mean.fields.index(f"{feature_name}_{var}")
        needed_means = torch.cat((feature_means[:loc], feature_means[loc + 1:]))
        needed_stds = torch.cat((feature_stds[:loc], feature_stds[loc + 1:]))
        dataset = H5EgammaDatasetWrapper(parent_dataset, exclude_fields={feature_name: [var]}, y_field=var, y_source="truth", fallback_source=feature_name, valid_fields=valid_fields)
        loader = DataLoader(dataset, **dataloader_kwargs)
        prediction_dict[var] = predict(
            models[var],
            loader,
            device,
            means=(needed_means, event_means),
            stds=(needed_stds, event_stds),
        )

    parent_dataset.close()

    pt1 = prediction_dict["pt"][:, 0]
    eta1 = prediction_dict["eta"][:, 0]
    phi1 = prediction_dict["phi"][:, 0]
    e1 = prediction_dict["e"][:, 0]
    pt2 = prediction_dict["pt"][:, 2]
    eta2 = prediction_dict["eta"][:, 2]
    phi2 = prediction_dict["phi"][:, 2]
    e2 = prediction_dict["e"][:, 2]

    z_masses = compute_z_mass(pt1, eta1, phi1, pt2, eta2, phi2, e1 = e1, e2 = e2)
    return z_masses



def _load_z_masses_from_files(z_masses_path : list[Path], dataloader_kwargs : dict, valid_fields : dict, particle_type: str = "electron") -> tuple[np.ndarray]:

    target_only_dataloader_kwargs = dataloader_kwargs.copy() #I do not want to change the parent dict.
    target_only_dataloader_kwargs["batch_size"] = target_only_dataloader_kwargs["batch_size"] * 2
    feature_name = _particle_feature_name(particle_type)
    dataset = ZPairDataset(z_masses_path, exclude_features=["truth", "cells", "tracks"], y_source=feature_name, y_field=["pt", "eta", "phi", "e"], valid_fields=valid_fields)
    dataloader = DataLoader(_TargetOnlyDataset(dataset), **target_only_dataloader_kwargs)

    z_masses = []
    expected_batches = len(dataloader)
    for batch, target in enumerate(dataloader):
        z_masses.append(compute_z_mass(target[:, 0, 0], target[:, 0, 1], target[:, 0, 2], target[:, 1, 0], target[:, 1, 1], target[:, 1, 2], e1 = target[:, 0, 3], e2 = target[:, 1, 3]))
        print(200*" ", end='\r')  # Clear the line
        print(f"Getting Z masses with batch {batch + 1}/{expected_batches}", end='\r')
    print(200*" ", end='\r')  # Clear the line

    return np.concatenate(z_masses)



def compute_mean_std(dataset : Dataset, sample_size : int = 100_000, batch_size : int = 2048, num_workers : int = 4, pin_memory : bool = False, persistent_workers : bool = True, verbosity : int = 1) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """
    Estimate particle and eventwise feature means and standard deviations.

    Complete contiguous batches are sampled without replacement; non-finite
    values are excluded independently for each feature column. Invalid or
    zero standard deviations are replaced with 1.

    Arguments:
    - dataset (Dataset): A dataset with batched ``__getitems__`` support that
      returns particle and eventwise feature tensors.

    Keywords:
    - sample_size (int): The number of samples to use for computing the mean and standard deviation. Default is 100,000.
    - batch_size (int): The number of samples to process in each batch. Default is 2048.
    - num_workers (int): Number of DataLoader worker processes used for reads. Default is 4.
    - pin_memory (bool): Whether to pin DataLoader memory. Default is False.
    - persistent_workers (bool): Whether to keep DataLoader workers alive.
      Used when ``num_workers`` is nonzero. Default is True.
    - verbosity (int): Controls progress output. Default is 1.

    Returns:
    - tuple: ``((particle_mean, eventwise_mean), (particle_std,
      eventwise_std))`` as float32 tensors.
    """
    num_batches = sample_size // batch_size
    num_avaliable_batches = len(dataset) // batch_size
    if num_batches > num_avaliable_batches:
        raise ValueError(f"Sample size {sample_size} is too large for the dataset size {len(dataset)}. "
                         f"Maximum sample size is {num_avaliable_batches * batch_size}.")
    
    batch_indices = np.random.choice(num_avaliable_batches, num_batches, replace=False)
    indices = np.concatenate([np.arange(batch * batch_size, (batch + 1) * batch_size) for batch in batch_indices])
    indices.sort()

    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")

    loader = None
    if num_workers:
        loader = DataLoader(
            _FeatureOnlyDataset(dataset),
            batch_size=batch_size,
            sampler=indices.tolist(),
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            pin_memory=pin_memory,
        )

    feature_sum = None
    feature_squared_sum = None

    feature_sum_event = None
    feature_squared_sum_event = None


    batches = loader if loader is not None else (
        dataset.__getitems__(indices[start:start + batch_size], include_target=False)
        for start in range(0, len(indices), batch_size)
    )
    for batch_number, sampled_data in enumerate(batches):
        if loader is None:
            if len(sampled_data[0]) == 6:
                features = torch.stack([
                    _flatten_particle_features(tuple(sample[:3]), batched=False)
                    for sample in sampled_data
                ]).double()
                event_features = torch.stack([
                    sample[3] for sample in sampled_data
                ]).double()
            else:
                features = torch.stack([
                    feature_row for feature_row, _, _, _ in sampled_data
                ]).double()
                event_features = torch.stack([
                    event_row for _, event_row, _, _ in sampled_data
                ]).double()
        else:
            if len(sampled_data) == 6:
                features = _flatten_particle_features(tuple(sampled_data[:3]))
                event_features = sampled_data[3]
            else:
                features, event_features, _, _ = sampled_data
            features = features.double()
            event_features = event_features.double()

        start = batch_number * batch_size

        finite = torch.isfinite(features)
        safe_features = torch.where(finite, features, torch.zeros_like(features))

        if feature_sum is None:
            feature_sum = torch.zeros(features.shape[1], dtype=torch.float64)
            feature_squared_sum = torch.zeros(features.shape[1], dtype=torch.float64)
            count = torch.zeros(features.shape[1], dtype=torch.float64)

        feature_sum += safe_features.sum(dim=0)
        feature_squared_sum += (safe_features ** 2).sum(dim=0)
        count += finite.sum(dim=0)

        finite_event = torch.isfinite(event_features)
        safe_event_features = torch.where(finite_event, event_features, torch.zeros_like(event_features))


        if feature_sum_event is None:
            feature_sum_event = torch.zeros(event_features.shape[1], dtype=torch.float64)
            feature_squared_sum_event = torch.zeros(event_features.shape[1], dtype=torch.float64)
            count_event = torch.zeros(event_features.shape[1], dtype=torch.float64)

        feature_sum_event += safe_event_features.sum(dim=0)
        feature_squared_sum_event += (safe_event_features ** 2).sum(dim=0)
        count_event += finite_event.sum(dim=0)
        if verbosity > 0:
            print(200*" ", end='\r')  # Clear the line
            print(f"Calculating mean and std for normalization using sample size {sample_size}, {start + batch_size} samples processed", end='\r')

    if verbosity > 0:
        print(200*" ", end='\r')  # Clear the line
    means = feature_sum / count
    variances = feature_squared_sum / count - means ** 2
    stds = torch.sqrt(torch.clamp(variances, min=0))

    stds = torch.where(
        torch.isfinite(stds) & (stds > 0),
        stds,
        torch.ones_like(stds),
    )

    means_event = feature_sum_event / count_event
    variances_event = feature_squared_sum_event / count_event - means_event ** 2
    stds_event = torch.sqrt(torch.clamp(variances_event, min=0))

    stds_event = torch.where(
        torch.isfinite(stds_event) & (stds_event > 0),
        stds_event,
        torch.ones_like(stds_event),
    )

    return (means.float(), means_event.float()), (stds.float(), stds_event.float())

def compute_target_mean_std(dataset : Dataset, sample_size : int = 100_000, batch_size : int = 2048, num_workers : int = 4, pin_memory : bool = False, persistent_workers : bool = True, z_target : bool = False, verbosity : int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate target means and standard deviations from sampled batches.

    Non-finite target values are excluded independently by column, and
    non-finite or zero standard deviations are replaced with 1. With
    ``z_target=True``, pair kinematics are converted to invariant masses before
    calculating the statistics.

    Arguments:
    - dataset (Dataset): A dataset with batched ``__getitems__`` support and
      target-only reads.

    Keywords:
    - sample_size (int): The number of samples to use for computing the mean and standard deviation. Default is 100,000.
    - batch_size (int): The number of samples to process in each batch. Default is 2048.
    - num_workers (int): Number of DataLoader worker processes used for reads. Default is 4.
    - pin_memory (bool): Whether to pin DataLoader memory. Default is False.
    - persistent_workers (bool): Whether to keep DataLoader workers alive.
      Used when ``num_workers`` is nonzero. Default is True.
    - z_target (bool): Compute statistics for invariant masses from pair
      targets instead of target columns.
    - verbosity (int): Controls progress output. Default is 1.

    Returns:
    - tuple: ``(target_mean, target_std)`` as float32 tensors.
    """
    batch_size = batch_size * 16 #Increased batch size for target calculations because of the low column amount.
    num_batches = sample_size // batch_size
    num_avaliable_batches = len(dataset) // batch_size
    if num_batches > num_avaliable_batches:
        raise ValueError(f"Sample size {sample_size} is too large for the dataset size {len(dataset)}. "
                         f"Maximum sample size is {num_avaliable_batches * batch_size}.")
    
    batch_indices = np.random.choice(num_avaliable_batches, num_batches, replace=False)
    indices = np.concatenate([np.arange(batch * batch_size, (batch + 1) * batch_size) for batch in batch_indices])
    indices.sort()

    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")

    loader = None
    if num_workers:
        loader = DataLoader(
            _TargetOnlyDataset(dataset),
            batch_size=batch_size,
            sampler=indices.tolist(),
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            pin_memory=pin_memory,
        )
    
    target_sum = None
    target_squared_sum = None


    batches = loader if loader is not None else (
        dataset.__getitems__(indices[start:start + batch_size], target_only=True)
        for start in range(0, len(indices), batch_size)
    )
    for batch_number, sampled_data in enumerate(batches):
        if loader is None:
            targets = torch.stack([
                target_row for target_row in sampled_data
            ]).double()
        else:
            targets = sampled_data
            targets = targets.double()

        if z_target:

            if targets.ndim != 3:
                raise ValueError(
                    "z_target requires pair targets with shape "
                    f"[batch, 2, 3|4], got {tuple(targets.shape)}"
                )           
            else:     
                if targets.shape[1:] == (2, 4):
                    e1 = targets[:, 0, 3]
                    e2 = targets[:, 1, 3]
                elif targets.shape[1:] == (2, 3):
                    e1 = None
                    e2 = None
                else:
                    raise ValueError(
                        "z_target requires pair targets with shape "
                        f"[batch, 2, 3|4], got {tuple(targets.shape)}"
                    )
            targets = compute_z_mass(
                targets[:, 0, 0],
                targets[:, 0, 1],
                targets[:, 0, 2],
                targets[:, 1, 0],
                targets[:, 1, 1],
                targets[:, 1, 2],
                e1 = e1,
                e2 = e2,
            ).unsqueeze(1)
        elif targets.ndim != 2:
            raise ValueError(
                "compute_target_mean_std expects targets with shape "
                f"[batch, target_fields], got {tuple(targets.shape)}. "
                "For ZPairDataset targets with shape [batch, 2, 4], "
                "call it with z_target=True."
            )

        start = batch_number * batch_size

        finite = torch.isfinite(targets)
        safe_targets = torch.where(finite, targets, torch.zeros_like(targets))

        if target_sum is None:
            target_sum = torch.zeros(targets.shape[1], dtype=torch.float64)
            target_squared_sum = torch.zeros(targets.shape[1], dtype=torch.float64)
            count = torch.zeros(targets.shape[1], dtype=torch.float64)

        target_sum += safe_targets.sum(dim=0)
        target_squared_sum += (safe_targets ** 2).sum(dim=0)
        count += finite.sum(dim=0)

        if verbosity > 0:
            print(200*" ", end='\r')  # Clear the line
            print(f"Calculating mean and std for target normalization using sample size {sample_size}, {start + batch_size} samples processed", end='\r')

    if verbosity > 0:
        print(200*" ", end='\r')  # Clear the line
    means = target_sum / count
    variances = target_squared_sum / count - means ** 2
    stds = torch.sqrt(torch.clamp(variances, min=0))

    stds = torch.where(
        torch.isfinite(stds) & (stds > 0),
        stds,
        torch.ones_like(stds),
    )

    return (means.float(), stds.float())



def find_Z_peak(
    h5_files_path : str | Path,
    csv_output_path : str | Path = "z_masses.csv",
    namespace : str = "electron",
    global_mask : bool | np.ndarray = False,
    mix_files_path : str | Path | list[Path] | None =None,
    mixture_ratio : float | None = None,
    mixture_seed : int = 0,
    verbosity : int = 1,
) -> int:
    """
    Compute and save masses for events with exactly two selected particles.

    Arguments:
    - h5_files_path (str or Path): The path to a file or directory containing H5 files.

    Keywords:
    - csv_output_path (str): The path to the output CSV file where the Z masses will be saved. Default is "z_masses.csv".
    - namespace (str): The type of particles to consider for Z boson formation. Must be one of "electron", "muon", or "tau". Default is "electron".
    - global_mask (array-like or bool): Optional boolean mask over the selected
      particle rows across all main and mixed files. False disables masking.
    - mix_files_path (str, Path, or list of Path): Optional mixed HDF5 files.
    - mixture_ratio (float or None): Fraction of selected rows from the main
      files when mixing.
    - mixture_seed (int): Seed used for deterministic mixture row selection.
    - verbosity (int): Level of verbosity for logging. Default is 1.

    Returns:
    - int: Returns 1 after saving the mass values.
    """
    print(f"Finding Z peak in H5 files at {h5_files_path}")
    h5_files = _h5_files_from_path(h5_files_path)
    mix_files = _h5_files_from_path(mix_files_path) if mix_files_path is not None else None
    h5_files, selected_rows = _selected_rows_for_files(
        h5_files, mix_files, mixture_ratio, mixture_seed
    )
    print(f"Found {len(h5_files)} H5 files for Z peak calculation", end='\r')

    if namespace == "electron":
        name_feature = "egammas"
        name_n = "nEgammas"
        name_index = "firstEgammaIndex"
    elif namespace == "muon":
        name_feature = "muons"
        name_n = "nMuons"
        name_index = "firstMuonIndex"
    elif namespace == "tau":
        name_feature = "taus"
        name_n = "nTaus"
        name_index = "firstTauIndex"
    else:
        raise ValueError(f"Invalid namespace: {namespace}. Must be one of 'electron', 'muon', or 'tau'.")

    z_masses = []
    global_mask_index = 0
    for j, file in enumerate(h5_files):
        with h5py.File(file, 'r') as f:
            n_egammas = f["eventwise"][name_n]
            indexes = np.asarray(f["eventwise"][name_index], dtype=np.uint64)

            index_s = np.where(indexes[1:] < indexes[:-1])[0]
            if len(index_s) > 0:
                if verbosity > 0:
                    print(f"Warning: Indexes are not strictly increasing in file {file}. Found {len(index_s)} decreasing indexes at positions {index_s}.")
                for i in index_s:
                    indexes[i + 1:] += (indexes[i] - indexes[i + 1] + n_egammas[i])

            file_rows = selected_rows[j]
            if global_mask is not False:
                local_mask = np.asarray(
                    global_mask[global_mask_index:global_mask_index + len(file_rows)],
                    dtype=bool,
                )
                if len(local_mask) != len(file_rows):
                    raise ValueError(
                        f"Global mask length {len(global_mask)} does not match "
                        f"the expected selected-row length for file {file}."
                    )
                global_mask_index += len(file_rows)
            else:
                local_mask = None

            pt = f[name_feature]["pt"]
            eta = f[name_feature]["eta"]
            phi = f[name_feature]["phi"]
            e = f[name_feature]["e"]

            data = {"pt": pt, "eta": eta, "phi": phi, "e": e}

            two_particle_events = np.asarray(n_egammas) == 2
            two_particle_starts = indexes[two_particle_events].astype(np.int64)
            if mix_files_path is None:
                first_rows = two_particle_starts
                second_rows = first_rows + 1
                selected_positions = first_rows
            else:
                event_positions = np.searchsorted(
                    file_rows, two_particle_starts, side="left"
                )
                event_ends = np.searchsorted(
                    file_rows, two_particle_starts + 2, side="left"
                )
                complete_events = (event_ends - event_positions) == 2
                event_positions = event_positions[complete_events]
                first_rows = file_rows[event_positions]
                second_rows = file_rows[event_positions + 1]
                selected_positions = event_positions

            if local_mask is not None:
                keep = (
                    local_mask[selected_positions]
                    & local_mask[selected_positions + 1]
                )
                first_rows = first_rows[keep]
                second_rows = second_rows[keep]

            values = [
                data[field][rows]
                for rows in (first_rows, second_rows)
                for field in ("pt", "eta", "phi", "e")
            ]
            z_masses.extend(compute_z_mass(
                values[0], values[1], values[2], 
                values[4], values[5], values[6], 
                e1 = values[3], e2 = values[7]
            ))
            z_count = len(first_rows)
        print(200*" ", end='\r')  # Clear the line
        print(f"Processed file {j+1}/{len(h5_files)}: Found {z_count} Z masses", end='\r')

    if global_mask is not False and global_mask_index != len(global_mask):
        raise ValueError(
            f"Global mask length {len(global_mask)} does not match "
            f"the expected selected-row length {global_mask_index}."
        )
    print(200*" ", end='\r')  # Clear the line
    print(f"Saving Z masses to {csv_output_path}")
    np.savetxt(csv_output_path, z_masses)
    return 1

def find_Z_peak_pairs(
    h5_files_path : str | Path,
    csv_output_path : str | Path = "z_masses.csv",
    namespace : str = "electron",
    global_mask : bool | np.ndarray = False,
    mix_files_path : str | Path | list[Path] | None = None,
    mixture_ratio : float | None = None,
    mixture_seed : int = 0,
    verbosity : int = 1,
) -> int:
    """
    Compute and save masses for every unordered pair of selected particles.

    Arguments:
    - h5_files_path (str or Path): The path to a file or directory containing H5 files.

    Keywords:
    - csv_output_path (str): The path to the output CSV file where the Z masses will be saved. Default is "z_masses.csv".
    - namespace (str): The type of particles to consider for Z boson formation. Must be one of "electron", "muon", or "tau". Default is "electron".
    - global_mask (array-like or bool): Optional boolean mask over the
      candidate-pair sequence across all files. False disables masking.
    - mix_files_path (str, Path, or list of Path): Optional mixed HDF5 files.
    - mixture_ratio (float or None): Fraction of selected rows from the main
      files when mixing.
    - mixture_seed (int): Seed used for deterministic mixture row selection.
    - verbosity (int): Level of verbosity for logging. Default is 1.
    
    Returns:
    - int: Returns 1 after saving the mass values.
    """
    print(f"Finding Z peak in H5 files at {h5_files_path}")
    h5_files = _h5_files_from_path(h5_files_path)
    mix_files = _h5_files_from_path(mix_files_path) if mix_files_path is not None else None

    h5_files, selected_rows = _selected_rows_for_files(
        h5_files, mix_files, mixture_ratio, mixture_seed
    )
    print(f"Found {len(h5_files)} H5 files for Z peak calculation", end='\r')

    if namespace == "electron":
        name_feature = "egammas"
        name_n = "nEgammas"
        name_index = "firstEgammaIndex"
    elif namespace == "muon":
        name_feature = "muons"
        name_n = "nMuons"
        name_index = "firstMuonIndex"
    elif namespace == "tau":
        name_feature = "taus"
        name_n = "nTaus"
        name_index = "firstTauIndex"
    else:
        raise ValueError(f"Invalid namespace: {namespace}. Must be one of 'electron', 'muon', or 'tau'.")

    
    z_masses = []
    n_pairs = 0
    mask_array = None if global_mask is False else np.asarray(global_mask, dtype=bool).reshape(-1)

    for file_index, file in enumerate(h5_files):
        with h5py.File(file, 'r') as f:
            n_egammas = f["eventwise"][name_n]
            indexes = np.asarray(f["eventwise"][name_index], dtype=np.uint64)

            index_s = np.where(indexes[1:] < indexes[:-1])[0]
            if len(index_s) > 0:
                if verbosity > 0:
                    print(f"Warning: Indexes are not strictly increasing in file {file}. Found {len(index_s)} decreasing indexes at positions {index_s}.")
                for i in index_s:
                    indexes[i + 1:] += (indexes[i] - indexes[i + 1] + n_egammas[i])
            
            try:
                pt = f["truth"]["pt"]
                eta = f["truth"]["eta"]
                phi = f["truth"]["phi"]
                e = f["truth"]["e"]
                
            except KeyError:                
                pt = f[name_feature]["pt"]
                eta = f[name_feature]["eta"]
                phi = f[name_feature]["phi"]
                e = f[name_feature]["e"]

            data = {"pt": pt, "eta": eta, "phi": phi, "e": e}

            file_rows = selected_rows[file_index]
            event_starts = np.asarray(indexes, dtype=np.int64)
            event_counts = np.asarray(n_egammas, dtype=np.int64)
            event_positions = np.searchsorted(
                file_rows, event_starts, side="left"
            )
            event_ends = np.searchsorted(
                file_rows, event_starts + event_counts, side="left"
            )

            selected_counts = event_ends - event_positions
            pairable_events = np.flatnonzero(selected_counts >= 2)
            pair_counts = selected_counts[pairable_events] * (
                selected_counts[pairable_events] - 1
            ) // 2
            pair_count = int(pair_counts.sum())

            first_row_chunks = []
            second_row_chunks = []
            pair_event_chunks = []

            two_particle_events = pairable_events[
                selected_counts[pairable_events] == 2
            ]
            if len(two_particle_events):
                first_row_chunks.append(file_rows[event_positions[two_particle_events]])
                second_row_chunks.append(
                    file_rows[event_positions[two_particle_events] + 1]
                )
                pair_event_chunks.append(two_particle_events)

            for event_index in pairable_events[
                selected_counts[pairable_events] > 2
            ]:
                event_rows = file_rows[
                    event_positions[event_index]:event_ends[event_index]
                ]
                first_positions, second_positions = np.triu_indices(
                    len(event_rows), k=1
                )
                first_row_chunks.append(event_rows[first_positions])
                second_row_chunks.append(event_rows[second_positions])
                pair_event_chunks.append(
                    np.full(len(first_positions), event_index, dtype=np.int64)
                )

            if first_row_chunks:
                first_rows = np.concatenate(first_row_chunks)
                second_rows = np.concatenate(second_row_chunks)
                pair_event_ids = np.concatenate(pair_event_chunks)
                order = np.argsort(pair_event_ids, kind="stable")
                first_rows = first_rows[order]
                second_rows = second_rows[order]

                pair_slice = slice(n_pairs, n_pairs + pair_count)
                if mask_array is not None:
                    if n_pairs + pair_count > len(mask_array):
                        raise ValueError(
                            "Global mask is shorter than the expected pair sequence."
                        )
                    selected_pairs = mask_array[pair_slice]
                    first_rows = first_rows[selected_pairs]
                    second_rows = second_rows[selected_pairs]
                z_count = len(first_rows)
            else:
                first_rows = second_rows = np.empty(0, dtype=np.int64)
                z_count = 0
            n_pairs += pair_count

            if len(first_rows):
                values = [
                    data[field][rows]
                    for rows in (first_rows, second_rows)
                    for field in ("pt", "eta", "phi", "e")
                ]
                z_masses.extend(compute_z_mass(
                    values[0], values[1], values[2], 
                    values[4], values[5], values[6], 
                    e1 = values[3], e2 = values[7],
                ))

        print(
            f"Processed file {file_index + 1}/{len(h5_files)}: "
            f"Found {z_count} selected Z masses ({n_pairs} candidate pairs processed)",
            end='\r',
            flush=True,
        )
    if mask_array is not None and n_pairs != len(mask_array):
        raise ValueError(
            f"Global mask length {len(mask_array)} does not match "
            f"the expected pair count {n_pairs}."
        )
    print(f"Saving Z masses to {csv_output_path}")
    np.savetxt(csv_output_path, z_masses)
    return 1


def get_data_length(h5_files_path : str | Path) -> int:
    """
    Given a path to H5 files, compute the total number of events across all files. If the path is a file, return the number of events in that file. If the path is a directory, return the sum of events across all H5 files in that directory.

    Arguments:
    - h5_files_path (str or Path): The path to a file or directory containing H5 files.

    Returns:
    - int: The total number of events across all H5 files.
    """
    h5_files = _h5_files_from_path(h5_files_path)
    total_length = 0
    for i, file in enumerate(h5_files):
        with h5py.File(file, 'r') as f:
            total_length += len(f["eventwise"]["eventNumber"])
        print(f"Processed file {i+1}/{len(h5_files)}: Current total length is {total_length}", end='\r')
    return total_length

def angular_difference(predicted : torch.Tensor, target : torch.Tensor) -> torch.Tensor:
    """
    Compute the angular difference between predicted and target angles, taking into account the periodicity of angles.
    Needed for computing the loss for angular quantities like phi with correct variance.

    Arguments:
        predicted: A tensor of predicted angles (in radians).
        target: A tensor of target angles (in radians).
    
    Returns:
        A tensor of angular differences, wrapped to the range [-pi, pi].
    """
    return torch.atan2(
        torch.sin(predicted - target),
        torch.cos(predicted - target),
    )

def trycont(func, *args, **kwargs):
    """
    Attempt to call a function with the provided arguments. If an exception occurs, print the error message and return None.

    Arguments:
        func: The function to be called.
        *args: Positional arguments to be passed to the function.
        **kwargs: Keyword arguments to be passed to the function.

    Returns:
        The result of the function call if successful; otherwise, None.
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        return None