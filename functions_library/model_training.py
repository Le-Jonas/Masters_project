import torch
import copy
import numpy as np
from typing import Callable
from . import dataset_classes, neural_models, misc_functions, data_loading
from torch.utils.data import DataLoader, Dataset
from pathlib import Path

gev_multiplier = 100/3

def _create_optimizer(
    optimizer_class: type[torch.optim.Optimizer],
    named_parameters: list[tuple[str, torch.nn.Parameter]],
    optimizer_kwargs: dict,
    muon_skip_particle_input_projection: bool = True,
) -> torch.optim.Optimizer | list[torch.optim.Optimizer]:
    parameters = [parameter for _, parameter in named_parameters]
    if optimizer_class is not torch.optim.Muon:
        return optimizer_class(parameters, **optimizer_kwargs)

    adamw_parameter_names = (
        {
            "particle_branch.0.weight",
            "particle1_branch.0.weight",
            "particle2_branch.0.weight",
        }
        if muon_skip_particle_input_projection
        else set()
    )
    muon_parameters = [
        parameter
        for name, parameter in named_parameters
        if parameter.ndim == 2 and name not in adamw_parameter_names
    ]
    adamw_parameters = [
        parameter
        for name, parameter in named_parameters
        if parameter.ndim != 2 or name in adamw_parameter_names
    ]
    if not muon_parameters:
        raise ValueError("Muon requires at least one 2D parameter.")

    optimizers = [torch.optim.Muon(muon_parameters, **optimizer_kwargs)]
    if adamw_parameters:
        adamw_kwargs = {
            key: optimizer_kwargs[key]
            for key in ("lr", "weight_decay", "eps")
            if key in optimizer_kwargs
        }
        optimizers.append(torch.optim.AdamW(adamw_parameters, **adamw_kwargs))
    return optimizers

def _move_to_device(values : tuple, device : torch.device) -> tuple:
    """
    Move a tuple of values to the specified device.

    Arguments:
    - values (tuple): A tuple of values to be moved.
    - device (torch.device): The device to move the values to.

    Returns:
    - tuple: If ``values`` is a tuple, its elements moved to ``device``;
      if ``values`` is None, returns ``(None, None)``.
    """
    return (
        tuple(value.to(device) for value in values)
        if values is not None
        else (None, None)
    )

def _function_on_inputs(function : callable, inputs : torch.Tensor | tuple, args : tuple, kwargs : dict = {}) -> torch.Tensor | tuple:
    """
    Apply a function to inputs, which can be a single tensor or a tuple of tensors.

    Arguments:
    - function (callable): The function to apply.
    - inputs (torch.Tensor or tuple): The input tensor(s) to apply the function to.
    - args (tuple): The arguments to pass to the function.
    - kwargs (dict): The keyword arguments to pass to the function.

    Returns:
    - torch.Tensor or tuple: The result of applying the function to the inputs.
    """
    if isinstance(inputs, tuple):
        return tuple(function(value, *args, **kwargs) for value in inputs)
    return function(inputs, *args, **kwargs)

def _call_with_inputs(function : callable, inputs : torch.Tensor | tuple, eventwise_features : torch.Tensor) -> torch.Tensor:
    """Call a model or encoder with either single-particle or pair inputs."""
    if isinstance(inputs, tuple):
        if len(inputs) == 5:
            cell_features, track_features, flat_features, cell_mask, cell_positions = inputs
            return function(
                cell_features,
                track_features,
                flat_features,
                eventwise_features,
                cell_padding_mask=cell_mask,
                cell_positions=cell_positions,
            )
        return function(*inputs, eventwise_features)
    return function(inputs, eventwise_features)

def _validate_transformer_mode(
    model: torch.nn.Module,
    use_transformer: bool,
) -> None:
    if not isinstance(use_transformer, bool):
        raise TypeError("use_transformer must be a boolean.")
    if use_transformer and not isinstance(
        model, neural_models.DetectorGraphTransformer
    ):
        raise TypeError(
            "use_transformer=True requires a DetectorGraphTransformer model."
        )
    if not use_transformer and isinstance(
        model, neural_models.DetectorGraphTransformer
    ):
        raise ValueError(
            "Set use_transformer=True when training or predicting with "
            "DetectorGraphTransformer."
        )

def _predict_mask(
    mask_model: torch.nn.Module,
    inputs: torch.Tensor | tuple,
    eventwise_features: torch.Tensor,
) -> torch.Tensor:
    """Keep inputs whose mask-model output is greater than ``-2``."""
    with torch.inference_mode():
        mask_output = _call_with_inputs(mask_model, inputs, eventwise_features)
    if mask_output.numel() != eventwise_features.shape[0]:
        raise ValueError(
            "mask_model must return exactly one logit per input pair; "
            f"got shape {tuple(mask_output.shape)} for batch size "
            f"{eventwise_features.shape[0]}."
        )
    return mask_output.reshape(-1) > -2

def _normalize_inputs(inputs : torch.Tensor | tuple, means : torch.Tensor, stds : torch.Tensor) -> torch.Tensor | tuple:
    """
    Normalize inputs using provided means and standard deviations.

    Arguments:
    - inputs (torch.Tensor or tuple): The input tensor(s) to normalize.
    - means torch.Tensor: The means to use for normalization.
    - stds torch.Tensor: The standard deviations to use for normalization.

    Returns:
    - torch.Tensor or tuple: The normalized input tensor(s).
    """
    if means is not None and stds is not None:
        return _function_on_inputs(lambda x, m, s: (x - m) / s, inputs, (means, stds))
    elif means is not None or stds is not None:
        raise ValueError("Both means and stds must be provided for normalization.")
    else:
        return inputs

def _normalize_transformer_inputs(
    inputs: tuple[torch.Tensor, ...],
    means: torch.Tensor | None,
    stds: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    if means is None and stds is None:
        return inputs
    if means is None or stds is None:
        raise ValueError("Both means and stds must be provided for normalization.")

    if len(inputs) not in (3, 5):
        raise ValueError(
            "Transformer inputs must contain three feature tensors and "
            "optionally a cell mask and raw positions."
        )
    feature_inputs = inputs[:3]
    widths = [
        features.shape[1] * features.shape[2]
        if features.ndim == 3
        else features.shape[-1]
        for features in feature_inputs
    ]
    if means.shape[-1] != sum(widths) or stds.shape[-1] != sum(widths):
        raise ValueError(
            "Transformer particle means and standard deviations must match "
            "the flattened cell, track, and flat feature widths."
        )
    means_by_modality = torch.split(means, widths, dim=-1)
    stds_by_modality = torch.split(stds, widths, dim=-1)
    normalized = []
    for features, mean, std in zip(feature_inputs, means_by_modality, stds_by_modality):
        if features.ndim == 3:
            mean = mean.reshape(features.shape[-1], features.shape[1]).transpose(0, 1)
            std = std.reshape(features.shape[-1], features.shape[1]).transpose(0, 1)
        normalized.append((features - mean) / std)
    return (*normalized, *inputs[3:])


def _cell_graph_inputs(
    cell_features: torch.Tensor,
    cell_position_indices: tuple[int, ...],
    cell_valid_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract raw positions and a True-for-padding mask from batched cells."""
    if cell_features.ndim != 3:
        raise ValueError("Cell features must have shape (batch, nodes, fields).")
    feature_count = cell_features.shape[-1]
    indices = (*cell_position_indices, cell_valid_index)
    if min(indices) < 0 or max(indices) >= feature_count:
        raise ValueError(
            "Cell coordinate and validity indices must refer to cell fields."
        )

    positions = cell_features[..., list(cell_position_indices)]
    valid = cell_features[..., cell_valid_index]
    valid_nodes = torch.isfinite(valid) & (valid > 0.5)
    padding_mask = ~valid_nodes | ~torch.isfinite(positions).all(dim=-1)
    positions = torch.nan_to_num(
        positions, nan=0.0, posinf=0.0, neginf=0.0
    )
    return padding_mask, positions


def _sanitize_transformer_inputs(
    inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    nan_to_num_kwargs = {"nan": 0.0, "posinf": 0.0, "neginf": 0.0}
    if len(inputs) == 5:
        return (
            *(
                torch.nan_to_num(feature, **nan_to_num_kwargs)
                for feature in inputs[:3]
            ),
            inputs[3],
            torch.nan_to_num(inputs[4], **nan_to_num_kwargs),
        )
    return tuple(
        torch.nan_to_num(feature, **nan_to_num_kwargs) for feature in inputs
    )

def _tuple_unpack_to_device(
    data: tuple,
    device: torch.device,
    use_transformer: bool = False,
    cell_position_indices: tuple[int, ...] | None = None,
    cell_valid_index: int | None = None,
) -> tuple:
    """
    Unpack a collated dataset batch and move its tensors to ``device``.

    Standard batches contain ``(features, eventwise_features, targets)`` or
    the same values followed by a domain target. HDF5 batches also provide
    separate cell, track, and remaining particle tensors. Pair batches contain
    separate tensors for both particles before the eventwise features.

    Arguments:
    - data (tuple): A tuple containing the data to unpack and move.
    - device (torch.device): The device to move the data to.

    Returns:
    - tuple: ``(inputs, eventwise_features, targets, domain_targets)``.
      With ``use_transformer=True``, inputs is a tuple of cell and track
      node sequences plus flat features. Otherwise inputs is a tensor for standard samples or a
      pair of tensors for pair samples; ``domain_targets`` is None when the
      batch has no domain labels.
    """
    domain_targets = None

    if (cell_position_indices is None) != (cell_valid_index is None):
        raise ValueError(
            "Cell position indices and a cell validity index must be provided together."
        )
    if use_transformer and len(data) != 6:
        raise ValueError(
            "Transformer batches must contain cell, track, flat, event, "
            "target, and domain tensors."
        )
    
    if len(data) == 3:
        eventwise_features, targets = data[-2], data[-1]
    elif len(data) in (4, 5):
        # HDF5 datasets append a domain target after the physics target.
        eventwise_features, targets, domain_targets = data[-3], data[-2], data[-1]
    elif len(data) == 6:
        eventwise_features, targets, domain_targets = data[3], data[4], data[5]
    else:
        raise ValueError(f"Unexpected batch structure with {len(data)} elements.")
    eventwise_features, targets = eventwise_features.to(device, non_blocking=True), targets.to(device, non_blocking=True)
    if domain_targets is not None:
        domain_targets = domain_targets.to(device, non_blocking=True)
    if use_transformer:
        inputs = tuple(
            feature.to(device, non_blocking=True) for feature in data[:3]
        )
        if cell_position_indices is not None and cell_valid_index is not None:
            cell_mask, cell_positions = _cell_graph_inputs(
                inputs[0], cell_position_indices, cell_valid_index
            )
            inputs = (*inputs, cell_mask, cell_positions)
    elif len(data) in (3, 4):
        inputs = data[0]
        inputs = inputs.to(device, non_blocking=True)
    elif len(data) == 5:
        inputs_1, inputs_2 = data[0], data[1]
        inputs_1, inputs_2 = inputs_1.to(device, non_blocking=True), inputs_2.to(device, non_blocking=True)
        inputs = (inputs_1, inputs_2)
    elif len(data) == 6:
        inputs = dataset_classes._flatten_particle_features(
            tuple(feature.to(device, non_blocking=True) for feature in data[:3])
        )
    return inputs, eventwise_features, targets, domain_targets

def _prepare_binary_targets(targets : torch.Tensor, domain_targets : torch.Tensor, binary_value : float, domain : str = "bool") -> torch.Tensor:
    """
    Prepare binary targets for training by converting them to a binary format based on the specified binary value.

    Arguments:
    - targets (torch.Tensor): The target tensor to prepare.
    - domain_targets (torch.Tensor): The domain target tensor, used to determine which samples are considered for binary conversion.
    - binary_value (float): The value to consider as the positive class (1.0) in the binary target representation.

    Keywords:
    - domain (str): The target of the secondary domain, either "bool" or "int". Default is "bool".

    Returns:
    - torch.Tensor: The prepared binary target tensor.

    Mixed-domain targets retain the original batch order so they remain
    aligned with the corresponding inputs.
    """
    if (domain_targets is None or domain == "int"):
        targets = torch.eq(targets, binary_value).float()
    elif domain == "bool":
        binary_targets = torch.eq(targets, binary_value).float()
        domain_mask = domain_targets.reshape(
            domain_targets.shape[0],
            *([1] * (targets.ndim - 1)),
        )
        targets = torch.where(domain_mask == 0, binary_targets, targets)
    else:
        raise ValueError(f"Invalid domain value: {domain}. Must be 'bool' or 'int'.")
    if (targets.ndim >= 3 and targets.shape[-2] == 2):
        # Pair datasets store targets as (batch, two_particles, target_fields).
        targets = targets.all(dim=(-2, -1))
    elif (targets.shape[-1] == 2 and targets.ndim == 2):
        targets = targets[:, 0] * targets[:, 1]
    return targets.reshape(-1)

def _domain_loss(
    loss_function: Callable,
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Calculate the mean, unreduced domain-classification loss."""
    unreduced_loss = _unreduced_loss(loss_function)
    if logits.ndim == 1 or logits.shape[-1] == 1:
        logits = logits.reshape(-1)
        targets = targets.to(dtype=logits.dtype).reshape(-1)
    else:
        targets = targets.to(dtype=torch.long).reshape(-1)
    return unreduced_loss(logits, targets).mean()

def _unreduced_loss(loss_function: Callable) -> Callable:
    if not hasattr(loss_function, "reduction"):
        raise TypeError(
            "The loss function must be a torch loss module with a "
            "'reduction' attribute."
        )
    unreduced_loss = copy.deepcopy(loss_function)
    unreduced_loss.reduction = "none"
    return unreduced_loss

def _weighted_task_loss(
    loss_function: Callable,
    outputs: torch.Tensor,
    targets: torch.Tensor,
    domain_targets: torch.Tensor | None,
    mixed_target_loss_weight: float,
    variance_target_base_value: torch.Tensor | None = None
) -> torch.Tensor:
    """Calculate the task loss with reduced weight for weak mixed targets."""
    if domain_targets is None:
        return loss_function(outputs, targets)
    unreduced_loss = _unreduced_loss(loss_function)
    if variance_target_base_value is not None:
        losses = unreduced_loss(outputs, targets, variance_target_base_value)
    else:
        losses = unreduced_loss(outputs, targets)
    losses = losses.reshape(losses.shape[0], -1).mean(dim=1)
    weights = torch.where(
        domain_targets.reshape(-1) == 1,
        torch.as_tensor(
            mixed_target_loss_weight,
            device=losses.device,
            dtype=losses.dtype,
        ),
        torch.ones_like(losses),
    )
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)

def _domain_logits(
    model: torch.nn.Module,
    domain_adversary: torch.nn.Module,
    inputs: torch.Tensor | tuple,
    eventwise_features: torch.Tensor,
    gradient_reversal: torch.nn.Module | None,
) -> torch.Tensor:
    if not hasattr(model, "encode"):
        raise TypeError(
            "Adversarial training requires the main model to provide "
            "an encode(...) method."
        )
    embedding = _call_with_inputs(model.encode, inputs, eventwise_features)
    if gradient_reversal is not None:
        embedding = gradient_reversal(embedding)
    return domain_adversary(embedding)

def _prepare_z_targets(targets : torch.Tensor) -> torch.Tensor:
    """
    Compute invariant masses from pair targets.

    Arguments:
    - targets (torch.Tensor): Pair targets with shape ``(batch, 2, 3)`` or
      ``(batch, 2, 4)``. The first three fields are ``pt``, ``eta``, and
      ``phi``; the optional fourth field is energy.

    Returns:
    - torch.Tensor: One invariant mass per pair, with shape ``(batch,)``.
    """
    if targets.shape[-1] < 3 or targets.shape[1] != 2:
        raise ValueError(
            "z_target requires the last dimensions of targets to be (2, 3) or (2, 4)."
        )
    
    pt1 = targets[:, 0, 0]
    pt2 = targets[:, 1, 0]
    eta1 = targets[:, 0, 1]
    eta2 = targets[:, 1, 1]
    phi1 = targets[:, 0, 2]
    phi2 = targets[:, 1, 2] 

    if targets.shape[-1] < 4:
        e1 = pt1 * torch.cosh(eta1)
        e2 = pt2 * torch.cosh(eta2)
    
    x1 = pt1 * torch.cos(phi1)
    y1 = pt1 * torch.sin(phi1)
    z1 = pt1 * torch.sinh(eta1)
    x2 = pt2 * torch.cos(phi2)
    y2 = pt2 * torch.sin(phi2)
    z2 = pt2 * torch.sinh(eta2)
    z_mass = torch.sqrt(torch.abs((e1 + e2)**2 - (x1 + x2)**2 - (y1 + y2)**2 - (z1 + z2)**2))
    return z_mass

def _prepare_predict_outputs(outputs: torch.Tensor, device: torch.device, norm_target: tuple | None, variance_target: bool, gev_target: bool = False) -> torch.Tensor:
    """
    Convert model outputs back to the requested prediction scale.

    Arguments:
    - outputs (torch.Tensor): The output tensor from the model.
    - device (torch.device): The device to move the outputs to.
    - norm_target (tuple or None): A tuple containing the mean and standard deviation for target normalization. If provided, the outputs will be denormalized.
    - variance_target (bool): Interpret outputs as log variances and exponentiate
      half of each value to return standard deviations.
    - gev_target (bool): Apply the configured GeV conversion when target
      normalization is not supplied.

    Returns:
    - torch.Tensor: Denormalized or converted outputs.
    """
    if variance_target:
        outputs = torch.exp(0.5 * outputs)

    if norm_target:
        mean_t, std_t = _move_to_device(norm_target, device)
        outputs *= std_t
        if not variance_target:
            outputs += mean_t

    elif gev_target:
        outputs *= gev_multiplier

    return outputs

def _prepare_training_inputs(data: tuple[torch.Tensor, ...], 
                             device: torch.device, 
                             means : tuple | None,
                             stds : tuple | None,
                             norm_target: tuple | None = None, 
                             gev_target: bool = False,
                             z_pid: tuple[bool, torch.nn.Module, torch.nn.Module] = (False, None, None),
                             binary_value: int | None = None, 
                             use_mask: bool | None = None,
                             z_target: bool = False, 
                             domain_input: bool = False,
                             verbosity: int = 1,
                             domain: str = "bool",
                             batch_numbers : tuple[int, int] = (0, 0),
                             particle_type : str = "electron",
                             use_transformer: bool = False,
                             cell_position_indices: tuple[int, ...] | None = None,
                             cell_valid_index: int | None = None,
                             ) -> tuple:
    inputs, eventwise_features, targets, domain_targets = _tuple_unpack_to_device(
        data,
        device,
        use_transformer=use_transformer,
        cell_position_indices=cell_position_indices,
        cell_valid_index=cell_valid_index,
    )
    means_i, means_e = means
    stds_i, stds_e = stds
    skip_batch = False

    if use_transformer and z_pid[0]:
        raise ValueError("z_pid preprocessing does not support transformer inputs.")

    if z_pid[0]:
        #print("using z_pid", end='\r')
        origin_inputs = targets[:, :, 4:]
        pt_eta_phi = targets[:, :, 1:4]
        targets = targets[:, :, 0]

        z_masses = misc_functions.compute_z_mass_on_device(pt_eta_phi[:, 0, 0], pt_eta_phi[:, 0, 1], pt_eta_phi[:, 0, 2], pt_eta_phi[:, 1, 0], pt_eta_phi[:, 1, 1], pt_eta_phi[:, 1, 2])
        z_mass_mask = abs(z_masses/1000.0 - 91.2) < 10.0
        z_mass_mask = z_mass_mask.to(dtype=torch.float32)
        targets[domain_targets == 1, 0], targets[domain_targets == 1, 1] = z_mass_mask[domain_targets == 1], z_mass_mask[domain_targets == 1]

        mean_t, std_t = _move_to_device(norm_target, device)
        mean_t, std_t = mean_t[4:], std_t[4:]

    if use_mask:
        if targets.ndim != 2 or targets.shape[-1] < 2:
            raise ValueError(
                "mask_model requires at least two target columns: "
                "[physics_target, mask_target]."
            )
        mask_targets = targets[:, -1]
        targets = targets[:, :-1]
        if targets.shape[-1] == 1:
            targets = targets.reshape(-1)

    if not torch.isfinite(targets).all():
        raise ValueError(f"Warning: Non-finite values detected in targets")
    if z_target:
        print("using z_target", end='\r')
        targets = _prepare_z_targets(targets)

    if (binary_value == 13) & (domain_targets is not None) & (not z_pid[0]):
        pt_eta_phi = targets[:, :, 1:4]
        targets = targets[:, :, 0]
        targets = _prepare_binary_targets(targets, domain_targets, binary_value, domain = domain)

        z_masses = misc_functions.compute_z_mass_on_device(pt_eta_phi[:, 0, 0], pt_eta_phi[:, 0, 1], pt_eta_phi[:, 0, 2], pt_eta_phi[:, 1, 0], pt_eta_phi[:, 1, 1], pt_eta_phi[:, 1, 2])
        z_mass_mask = (abs(z_masses/1000.0 - 91.2) < 50.0) | (abs(z_masses/1000.0 - 91.2) > 10.0) | (domain_targets == 0)

        inputs = tuple(feature[z_mass_mask] for feature in inputs)
        targets = targets[z_mass_mask]
        domain_targets = domain_targets[z_mass_mask]
        eventwise_features = eventwise_features[z_mass_mask]
        z_masses = z_masses[z_mass_mask]
    
        z_mask_1 = (abs(z_masses/1000.0 - 91.2) < 10.0) & (domain_targets == 1)
        z_mask_0 = (abs(z_masses/1000.0 - 91.2) > 50.0) & (domain_targets == 1)

        targets[z_mask_1] = targets[z_mask_1] * 1.0
        targets[z_mask_0] = targets[z_mask_0] * 0.0
    elif (binary_value in [2, 6]) & (domain_targets is not None):
        passid_loose = targets[:, 1]
        targets = targets[:, 0]
        targets = _prepare_binary_targets(targets, domain_targets, binary_value, domain = domain)

        id_mask = (targets > 0.5) | (passid_loose < 0.5) | (domain_targets == 0)

        inputs = _function_on_inputs(
            lambda feature: feature[id_mask], inputs, ()
        )
        targets = targets[id_mask]
        domain_targets = domain_targets[id_mask]
        eventwise_features = eventwise_features[id_mask]
        passid_loose = passid_loose[id_mask]
    
        id_mask_1 = (targets > 0.5) & (domain_targets == 1)
        id_mask_0 = (passid_loose < 0.5) & (domain_targets == 1)

        targets[id_mask_1] = targets[id_mask_1] * 1.0
        targets[id_mask_0] = targets[id_mask_0] * 0.0

    elif binary_value:
        targets = _prepare_binary_targets(targets, domain_targets, binary_value, domain = domain)
    if norm_target and not z_pid[0]:
        print("using norm_target", end='\r')
        mean_t, std_t = _move_to_device(norm_target, device)
        if use_mask is not None:
            mean_t, std_t = mean_t[:-1], std_t[:-1]
            if mean_t.shape[-1] == 1:
                mean_t, std_t = mean_t.reshape(-1), std_t.reshape(-1)
        targets = (targets - mean_t) / std_t
    if gev_target:
        targets /= 1000.0 
        targets /= gev_multiplier #Scaling by constant to make training stable - May change to energy in cells later.
    if targets.shape[-1] == 1:
        targets = targets.reshape(-1)

    inputs = (
        _normalize_transformer_inputs(inputs, means_i, stds_i)
        if use_transformer
        else _normalize_inputs(inputs, means_i, stds_i)
    )
    eventwise_features = _normalize_inputs(eventwise_features, means_e, stds_e)
    inputs = (
        _sanitize_transformer_inputs(inputs)
        if use_transformer
        else _function_on_inputs(
            torch.nan_to_num,
            inputs,
            (),
            {"nan": 0.0, "posinf": 0.0, "neginf": 0.0},
        )
    )
    eventwise_features = torch.nan_to_num(eventwise_features, nan=0.0, posinf=0.0, neginf=0.0)  # Replace NaN values with 0.0

    if domain_input:
        eventwise_features = torch.column_stack((eventwise_features, domain_targets.to(dtype=eventwise_features.dtype)))

    if z_pid[0]:
        origin_inputs = _normalize_inputs(origin_inputs, mean_t, std_t)
        origin_inputs = _function_on_inputs(torch.nan_to_num, origin_inputs, (), {'nan': 0.0, 'posinf': 0.0, 'neginf': 0.0})

        type_inputs = (_call_with_inputs(z_pid[1], inputs[0], eventwise_features) / 5.0, _call_with_inputs(z_pid[1], inputs[1], eventwise_features) / 5.0)
        isolation_inputs = (_call_with_inputs(z_pid[2], inputs[0], eventwise_features) / 5.0, _call_with_inputs(z_pid[2], inputs[1], eventwise_features) / 5.0)
        inputs = (
            torch.column_stack((origin_inputs[:, 0], type_inputs[0], isolation_inputs[0])),
            torch.column_stack((origin_inputs[:, 1], type_inputs[1], isolation_inputs[1])),
        )

    if use_mask:
        if particle_type == "electron":
            target_mask = _prepare_binary_targets(mask_targets, domain_targets, 2, domain = domain)
        elif particle_type == "muon":
            target_mask = _prepare_binary_targets(mask_targets, domain_targets, 6, domain = domain)
        elif particle_type == "tau":
            raise NotImplementedError("Masking tau samples by type is not implemented yet.")
        else:
            raise ValueError(f"Invalid particle_type: {particle_type!r}.")
        target_mask = target_mask.to(dtype=torch.bool)
        if target_mask.sum() == 0:
            if verbosity > 0 and batch_numbers[1] > 0:
                print(200*" ", end='\r')  # Clear the line
                print(f"Validation batch {batch_numbers[0]+1}/{batch_numbers[1]}: No valid samples from truth", end='\r')
            skip_batch = True

        targets = targets[target_mask]

        if domain_targets is not None:
            domain_targets = domain_targets[target_mask]

        if isinstance(inputs, tuple):
            inputs = tuple(feature[target_mask] for feature in inputs)
        else:
            inputs = inputs[target_mask]
        eventwise_features = eventwise_features[target_mask]

    return inputs, eventwise_features, targets, domain_targets, skip_batch

def _create_synthetic_background(
    inputs: tuple[torch.Tensor, torch.Tensor],
    seed : int = 42,
) -> tuple[torch.Tensor | tuple, torch.Tensor]:
    """
    Create synthetic background samples by shuffling the lepton 2 particle features across the batch.


    Returns:
    - tuple: A tuple containing the original inputs and the shuffled eventwise features.
    """
    if not isinstance(inputs, tuple) or len(inputs) != 2:
        raise ValueError("Inputs must be a tuple of two tensors for lepton 1 and lepton 2 features. Synthetic background creation is only applicable for pair datasets with classification targets.")

    lepton1_features, lepton2_features = inputs
    batch_size = lepton1_features.shape[0]
    lepton2_indices = torch.randperm(batch_size, device=lepton2_features.device, generator=torch.Generator().manual_seed(seed))
    shuffled_lepton2_features = lepton2_features[lepton2_indices]
    return (lepton1_features, shuffled_lepton2_features)


def train_model(
        model : torch.nn.Module, 
        optimizer : torch.optim.Optimizer | list[torch.optim.Optimizer],
        loss_function : callable, 
        train_loader : torch.utils.data.DataLoader, 
        val_loader : torch.utils.data.DataLoader, 
        num_epochs : int = 10, 
        device : str | torch.device = 'cpu', 
        means : tuple | None = None,
        stds : tuple | None = None, 
        binary_target : bool | float = False,
        z_target : bool = False,
        norm_target : tuple | None = None,
        gev_target : bool = False,
        domain : str = "bool",
        domain_adversary : torch.nn.Module | None = None,
        domain_loss_function : Callable | None = None,
        gradient_reversal : torch.nn.Module | None = None,
        domain_loss_weight : float = 1.0,
        mixed_target_loss_weight : float = 0.25,
        domain_input : bool = False,
        discard_remainder : bool = True,
        periodic_save_interval : int | None = None,
        periodic_save_path : str | None = None,
        use_mask : bool | None = None,
        variance_target : torch.nn.Module | None = None,
        z_pid : tuple[bool, torch.nn.Module, torch.nn.Module] = (False, None, None),
        verbosity : int = 1,
        epoch_callback : Callable[[int, float], None] | None = None,
        early_stopping : int | None = None,
        synthetic_background : bool = False,
        particle_type : str = "electron",
        use_transformer: bool = False,

    ) -> tuple[torch.nn.Module, list, list]:
    """
    Train a PyTorch model and retain the weights with the lowest validation
    loss.

    Arguments:
    - model (torch.nn.Module): The PyTorch model to train.
    - optimizer: An optimizer, or a list of optimizers for split parameter groups.
    - loss_function (callable): The loss function to use for training.
    - train_loader (torch.utils.data.DataLoader): The data loader for the training dataset.
    - val_loader (torch.utils.data.DataLoader): The data loader for the validation dataset.

    Keywords:
    - num_epochs (int): The number of epochs to train the model. Default is 10.
    - device (str or torch.device): The device to use for training (e.g., 'cpu' or 'cuda'). Default is 'cpu'.
    - means (tuple): A tuple containing the means for input normalization. Default is None.
    - stds (tuple): A tuple containing the standard deviations for input normalization. Default is None.
    - binary_target (bool or float): If truthy, convert targets equal to this
      value into positive binary labels. ``True`` selects value 1. Default is
      False.
    - z_target (bool): Compute invariant-mass targets from pair kinematics.
    - norm_target (tuple or None): Target mean and standard deviation used to
      normalize targets during training and reverse normalization for
      predictions. Default is None.
    - gev_target (bool): Scale targets to the configured GeV training units.
    - domain (str): How mixed-domain binary targets are handled: ``"bool"``
      preserves weak labels for mixed samples; ``"int"`` converts all samples.
      Default is ``"bool"``.
    - domain_adversary (torch.nn.Module, optional): Domain classifier applied
      to the model embedding. Default is None.
    - domain_loss_function (callable, optional): Unreduced-capable domain
      loss, such as ``BCEWithLogitsLoss``. Default is None.
    - gradient_reversal (torch.nn.Module, optional): Gradient-reversal module
      applied before the domain classifier. Required for adversarial training.
    - domain_loss_weight (float): Weight of the adversarial domain loss.
      Default is 1.0.
    - mixed_target_loss_weight (float): Relative weight for the physics loss
      for samples with domain target 1, whose targets are weak labels.
      Default is 0.25.
    - domain_input (bool): Append the domain label to eventwise features.
    - discard_remainder (bool): Retained for compatibility; batch remainder
      handling is controlled by the loader's sampler.
    - periodic_save_interval (int or None): Save the best model state at each
      interval of epochs when a save path is also set.
    - periodic_save_path (str or None): Path for periodic best-model
      checkpoints.
    - particle_type (str): The type of particle being trained on. Default is "electron".
    - mask_model (bool or None): Whether to filter predictions and targets during training.
    - variance_target (torch.nn.Module or None): Frozen value model supplied
      to loss functions that estimate uncertainty around fixed predictions.
    - z_pid (tuple): ``(enabled, type_model, isolation_model)``; when enabled,
      use these frozen particle-pair models to construct inputs and require
      ``norm_target``.
    - verbosity (int): Controls progress output; values below 0 suppress
      epoch summaries.
    - epoch_callback (callable or None): Called with ``(epoch_index,
      best_validation_loss)`` after each epoch.
    - early_stopping (int or None): Stop training if the validation loss does not improve for this many epochs. 
      Default is None (no early stopping).
    - synthetic_background (bool): When True, create synthetic background
      samples by shuffling the lepton 2 particle features across the batch.
    - use_transformer (bool): Preserve cell, track, and flat tensors as
      separate model inputs. Requires ``DetectorGraphTransformer`` and
      six-element batches from ``H5EgammaDataset``.

    Returns:
    - tuple: ``(train_losses, val_losses)``, containing the mean training and
      validation losses for each epoch. The best model weights are loaded into
      ``model`` before returning.
    """
    if domain_adversary is not None and domain_loss_function is None:
        raise ValueError(
            "domain_loss_function is required when domain_adversary is provided."
        )
    if domain_adversary is not None and gradient_reversal is None:
        raise ValueError(
            "gradient_reversal is required for adversarial training."
        )
    if domain_adversary is None and (
        domain_loss_function is not None or gradient_reversal is not None
    ):
        raise ValueError(
            "domain_adversary is required when configuring adversarial training."
        )
    if domain_loss_weight < 0 or mixed_target_loss_weight < 0:
        raise ValueError("Loss weights must be non-negative.")
    _validate_transformer_mode(model, use_transformer)
    if use_transformer and synthetic_background:
        raise ValueError(
            "synthetic_background only supports pair-model inputs."
        )
    if discard_remainder and not isinstance(discard_remainder, bool):
        raise TypeError("discard_remainder must be a boolean.")
    if z_pid[0] and norm_target is None:
        raise ValueError("norm_target must be provided when z_pid is True.")

    model.to(device)
    optimizers = optimizer if isinstance(optimizer, list) else [optimizer]
    if not optimizers:
        raise ValueError("At least one optimizer is required.")

    if domain_adversary is not None:
        domain_adversary.to(device)
        optimizer_param_ids = {
            id(parameter)
            for current_optimizer in optimizers
            for group in current_optimizer.param_groups
            for parameter in group["params"]
        }
        missing_parameters = [
            parameter
            for parameter in domain_adversary.parameters()
            if id(parameter) not in optimizer_param_ids
        ]
        if missing_parameters:
            muon_optimizer = next(
                (
                    current_optimizer
                    for current_optimizer in optimizers
                    if isinstance(current_optimizer, torch.optim.Muon)
                ),
                None,
            )
            if muon_optimizer is None:
                optimizers[0].add_param_group({"params": missing_parameters})
            else:
                matrix_parameters = [
                    parameter for parameter in missing_parameters if parameter.ndim == 2
                ]
                other_parameters = [
                    parameter for parameter in missing_parameters if parameter.ndim != 2
                ]
                if matrix_parameters:
                    muon_optimizer.add_param_group({"params": matrix_parameters})
                if other_parameters:
                    other_optimizer = next(
                        (
                            current_optimizer
                            for current_optimizer in optimizers
                            if current_optimizer is not muon_optimizer
                        ),
                        None,
                    )
                    if other_optimizer is None:
                        raise ValueError(
                            "Muon cannot optimize non-2D domain-adversary parameters; "
                            "provide a separate optimizer for them."
                        )
                    other_optimizer.add_param_group({"params": other_parameters})
    if gradient_reversal is not None:
        gradient_reversal.to(device)
    if isinstance(loss_function, torch.nn.Module):
        loss_function.to(device)
    if isinstance(gradient_reversal, torch.nn.Module):
        gradient_reversal.to(device)
    for current_optimizer in optimizers:
        for state in current_optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    best_domain_adversary_state = None

    means_i, means_e = _move_to_device(means, device)
    stds_i, stds_e = _move_to_device(stds, device)

    binary_value = torch.as_tensor(binary_target, dtype=torch.float32, device=device) if binary_target is not False else None
    if use_mask is not None:
        use_mask = bool(use_mask)

    if variance_target is not None:
        variance_target.to(device)
        variance_target.eval()
        for parameter in variance_target.parameters():
            parameter.requires_grad_(False)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        samples_seen = 0
        expected_batches = len(train_loader)
        for batch, data in enumerate(train_loader):
            inputs, eventwise_features, targets, domain_targets, skip_batch = _prepare_training_inputs(
                data,
                device,
                (means_i, means_e),
                (stds_i, stds_e),
                norm_target=norm_target,
                gev_target=gev_target,
                z_pid=z_pid,
                binary_value=binary_value,
                use_mask=use_mask,
                z_target=z_target,
                domain_input=domain_input,
                verbosity=verbosity,
                domain=domain,
                batch_numbers=(batch, expected_batches),
                particle_type=particle_type,
                use_transformer=use_transformer,
                cell_position_indices=getattr(model, "cell_position_indices", None),
                cell_valid_index=getattr(model, "cell_valid_index", None),
            )
            if skip_batch:
                continue

            if synthetic_background:
                synthetic_inputs = _create_synthetic_background(inputs)
                inputs = torch.cat((inputs[0], synthetic_inputs[0]), dim=0), torch.cat((inputs[1], synthetic_inputs[1]), dim=0)
                eventwise_features = torch.cat((eventwise_features, eventwise_features), dim=0)
                targets = torch.cat((targets, torch.zeros_like(targets)), dim=0)
                domain_targets = torch.cat((domain_targets, torch.ones_like(domain_targets)), dim=0)

            for current_optimizer in optimizers:
                current_optimizer.zero_grad()
            outputs = _call_with_inputs(model, inputs, eventwise_features)
            targets = targets.to(dtype=outputs.dtype)

            if variance_target:
                base_values = _call_with_inputs(variance_target, inputs, eventwise_features)
                loss = _weighted_task_loss(
                    loss_function,
                    outputs,
                    targets,
                    domain_targets,
                    mixed_target_loss_weight,
                    variance_target_base_value=base_values
                )
            else:
                loss = _weighted_task_loss(
                    loss_function,
                    outputs,
                    targets,
                    domain_targets,
                    mixed_target_loss_weight,
                )

            if domain_adversary is not None:
                if domain_targets is None:
                    raise ValueError(
                        "The data loader must provide domain targets for "
                        "adversarial training."
                    )
                domain_outputs = _domain_logits(
                    model,
                    domain_adversary,
                    inputs,
                    eventwise_features,
                    gradient_reversal,
                )
                loss = loss + domain_loss_weight * _domain_loss(
                    domain_loss_function,
                    domain_outputs,
                    domain_targets,
                )
            loss.backward()
            for current_optimizer in optimizers:
                current_optimizer.step()

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            samples_seen += batch_size

            average_loss = running_loss / samples_seen
            if verbosity > 0:
                print(
                    f'Batch {batch + 1}/{expected_batches}, '
                    f'Loss: {average_loss:.4f}',
                    #f'Target Mean/Std: {targets.mean().item():.4f}/{targets.std().item():.4f}',
                    end='\r',
                )

        if samples_seen == 0:
            raise ValueError("All samples were rejected.")
        #if samples_seen != len(train_loader.dataset) and not (
        #    discard_remainder or mask_model is not None
        #):
        #    raise RuntimeError(
        #        f"Training loader yielded {samples_seen} samples, "
        #        f"but its dataset contains {len(train_loader.dataset)}."
        #    )
        epoch_loss = running_loss / samples_seen

        val_loss = validate_model(
            model,
            loss_function,
            val_loader,
            device,
            means,
            stds,
            binary_target=binary_target,
            domain_adversary=domain_adversary,
            domain_loss_function=domain_loss_function,
            gradient_reversal=gradient_reversal,
            domain_loss_weight=domain_loss_weight,
            mixed_target_loss_weight=mixed_target_loss_weight,
            domain_input=domain_input,
            domain=domain,
            z_target=z_target,
            norm_target=norm_target,
            use_mask=use_mask,
            variance_target=variance_target,
            z_pid=z_pid,
            verbosity=verbosity,
            gev_target=gev_target,
            synthetic_background=synthetic_background,
            particle_type=particle_type,
            use_transformer=use_transformer,
        )

        if not torch.isfinite(torch.tensor(val_loss)):
            print(f"Warning: Non-finite validation loss detected at epoch {epoch + 1}. Stopping training.")
            break

        val_losses.append(val_loss)
        train_losses.append(epoch_loss)
        if verbosity > 0:
            print(200*" ", end='\r')  # Clear the line
        if verbosity > -1:
            print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {epoch_loss:.4f}, Validation Loss: {val_loss:.4f}')

        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            if domain_adversary is not None:
                best_domain_adversary_state = copy.deepcopy(
                    domain_adversary.state_dict()
                )

        if periodic_save_interval is not None and periodic_save_path is not None:
            if (epoch + 1) % periodic_save_interval == 0:
                torch.save(best_model_state, periodic_save_path)
                if verbosity > -1:
                    print(f"Model saved at epoch {epoch + 1} to {periodic_save_path}")
        if epoch_callback is not None:
            epoch_callback(epoch, min(val_losses))
        if early_stopping is not None and len(val_losses) > early_stopping:
            if all(val_losses[-early_stopping:] > best_val_loss):
                if verbosity > -1:
                    print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    # Load the best model state before returning
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    if best_domain_adversary_state is not None:
        domain_adversary.load_state_dict(best_domain_adversary_state)

    return train_losses, val_losses



def validate_model(
        model : torch.nn.Module, 
        loss_function : callable, 
        val_loader : torch.utils.data.DataLoader, 
        device : str | torch.device = 'cpu', 
        means : tuple | None = None, 
        stds : tuple | None = None, 
        binary_target : bool | float = False,
        domain : str = "bool",
        domain_adversary : torch.nn.Module | None = None,
        domain_loss_function : Callable | None = None,
        gradient_reversal : torch.nn.Module | None = None,
        domain_loss_weight : float = 1.0,
        mixed_target_loss_weight : float = 0.25,
        domain_input : bool = False,
        z_target : bool = False,
        norm_target : tuple | None = None,
        gev_target : bool = False,
        use_mask : bool = False,
        variance_target : torch.nn.Module | None = None,
        z_pid : tuple[bool, torch.nn.Module, torch.nn.Module] = (False, None, None),
        synthetic_background : bool = False,
        verbosity : int = 1,
        particle_type : str = "electron",
        use_transformer: bool = False,
        ) -> float:
    """
    Evaluate the task and optional domain losses on a validation loader.

    Arguments:
    - model (torch.nn.Module): The PyTorch model to validate.
    - loss_function (callable): The loss function to use for validation.
    - val_loader (torch.utils.data.DataLoader): The data loader for the validation dataset.

    Keywords:
    - device (str or torch.device): The device to use for validation (e.g., 'cpu' or 'cuda'). Default is 'cpu'.
    - means (tuple): A tuple containing the means for input normalization. Default is None.
    - stds (tuple): A tuple containing the standard deviations for input normalization. Default is None.
    - binary_target (bool or float): If truthy, convert targets equal to this
      value into positive binary labels. ``True`` selects value 1. Default is
      False.
    - domain (str): Mixed-domain binary-target handling mode (``"bool"`` or
      ``"int"``). Default is ``"bool"``.
    - domain_adversary (torch.nn.Module, optional): Domain classifier applied
      to the model embedding. Default is None.
    - domain_loss_function (callable, optional): Domain loss function.
    - gradient_reversal (torch.nn.Module, optional): Gradient-reversal module
      applied before the domain classifier.
    - domain_loss_weight (float): Weight of the adversarial domain loss.
      Default is 1.0.
    - mixed_target_loss_weight (float): Relative weight for the physics loss
      for domain target 1, whose targets are weak labels. Default is 0.25.
    - domain_input (bool): Append the domain label to eventwise features.
    - z_target (bool): Compute invariant-mass targets from pair kinematics.
    - norm_target (tuple or None): Target mean and standard deviation used
      for target normalization. Default is None.
    - gev_target (bool): Scale targets to the configured GeV training units.
    - use_mask (bool): Whether to use a mask to filter predictions and targets.
    - variance_target (torch.nn.Module or None): Frozen model providing fixed
      value predictions to variance loss functions.
    - particle_type (str): The type of particle being validated. Default is "electron".
    - z_pid (tuple): Optional ``(enabled, type_model, isolation_model)``
      configuration used to construct pair inputs.
    - verbosity (int): Controls progress output.
    - use_transformer (bool): Preserve cell, track, and flat tensors as
      separate model inputs. Requires ``DetectorGraphTransformer`` and
      six-element batches from ``H5EgammaDataset``.

    Returns:
    - float: Mean combined loss across samples retained by preprocessing.
    """
    if domain_adversary is not None and domain_loss_function is None:
        raise ValueError(
            "domain_loss_function is required when domain_adversary is provided."
        )
    if domain_adversary is not None and gradient_reversal is None:
        raise ValueError(
            "gradient_reversal is required for adversarial validation."
        )
    if domain_adversary is None and (
        domain_loss_function is not None or gradient_reversal is not None
    ):
        raise ValueError(
            "domain_adversary is required when configuring adversarial validation."
        )
    if domain_loss_weight < 0 or mixed_target_loss_weight < 0:
        raise ValueError("Loss weights must be non-negative.")
    _validate_transformer_mode(model, use_transformer)
    if use_transformer and synthetic_background:
        raise ValueError(
            "synthetic_background only supports pair-model inputs."
        )

    # Validation phase
    model.eval()
    if domain_adversary:
        domain_adversary.eval()
    val_loss = 0.0
    samples_seen = 0
    means_i, means_e = _move_to_device(means, device)
    stds_i, stds_e = _move_to_device(stds, device)
    binary_value = torch.as_tensor(binary_target, dtype=torch.float32, device=device) if binary_target is not False else None
    with torch.no_grad():
        expected_batches = len(val_loader)
        for batch, data in enumerate(val_loader):
            inputs, eventwise_features, targets, domain_targets, skip_batch = _prepare_training_inputs(
                data,
                device,
                (means_i, means_e),
                (stds_i, stds_e),
                norm_target=norm_target,
                gev_target=gev_target,
                z_pid=z_pid,
                binary_value=binary_value,
                use_mask=use_mask,
                z_target=z_target,
                domain_input=domain_input,
                verbosity=verbosity,
                domain=domain,
                batch_numbers=(batch, expected_batches),
                particle_type=particle_type,
                use_transformer=use_transformer,
                cell_position_indices=getattr(model, "cell_position_indices", None),
                cell_valid_index=getattr(model, "cell_valid_index", None),
            )
            if skip_batch:
                continue

            if synthetic_background:
                synthetic_inputs = _create_synthetic_background(inputs)
                inputs = torch.cat((inputs[0], synthetic_inputs[0]), dim=0), torch.cat((inputs[1], synthetic_inputs[1]), dim=0)
                eventwise_features = torch.cat((eventwise_features, eventwise_features), dim=0)
                targets = torch.cat((targets, torch.zeros_like(targets)), dim=0)
                domain_targets = torch.cat((domain_targets, torch.ones_like(domain_targets)), dim=0)
            
            outputs = _call_with_inputs(model, inputs, eventwise_features)
            targets = targets.to(dtype=outputs.dtype)

            if variance_target:
                base_values = _call_with_inputs(variance_target, inputs, eventwise_features)
                task_loss = _weighted_task_loss(
                    loss_function,
                    outputs,
                    targets,
                    domain_targets,
                    mixed_target_loss_weight,
                    variance_target_base_value=base_values
                )
            else:
                task_loss = _weighted_task_loss(
                    loss_function,
                    outputs,
                    targets,
                    domain_targets,
                    mixed_target_loss_weight,
                )

            loss = task_loss
            if domain_adversary is not None:
                if domain_targets is None:
                    raise ValueError(
                        "The data loader must provide domain targets for "
                        "adversarial validation."
                    )
                domain_outputs = _domain_logits(
                    model,
                    domain_adversary,
                    inputs,
                    eventwise_features,
                    gradient_reversal,
                )
                loss = loss + domain_loss_weight * _domain_loss(
                    domain_loss_function,
                    domain_outputs,
                    domain_targets,
                )
            batch_size = targets.size(0)
            val_loss += loss.item() * batch_size
            samples_seen += batch_size
            if verbosity > 0:
                print(200*" ", end='\r')  # Clear the line
                print(f"Validation batch {batch+1}/{expected_batches}: Loss = {loss.item():.4f}", end='\r')

    if samples_seen == 0:
        raise ValueError("All samples were rejected.")
    #if samples_seen != len(val_loader.dataset) and mask_model is None:
    #    raise RuntimeError(
    #        f"Validation loader yielded {samples_seen} samples, "
    #        f"but its dataset contains {len(val_loader.dataset)}."
    #    )
    if verbosity > 0:
        print(200*" ", end='\r')  # Clear the line
    val_loss /= samples_seen
    return val_loss

def predict(
    model : torch.nn.Module, 
    test_loader : torch.utils.data.DataLoader, 
    device : str | torch.device = 'cpu', 
    means : tuple | None = None, 
    stds : tuple | None = None, 
    norm_target : tuple | None = None,
    variance_target : bool = False,
    gev_target : bool = False,
    domain_input : bool | int = False,
    verbosity : int = 1,
    use_transformer: bool = False,
) -> np.ndarray:
    """
    Predict with a trained model and convert outputs to their requested scale.

    Arguments:
    - model (torch.nn.Module): The trained PyTorch model to use for prediction.
    - test_loader (torch.utils.data.DataLoader): The data loader for the test dataset.

    Keywords:
    - device (str or torch.device): The device to use for prediction (e.g., 'cpu' or 'cuda'). Default is 'cpu'.
    - means (tuple or None): Particle and eventwise input means.
    - stds (tuple or None): Particle and eventwise input standard deviations.
    - norm_target (tuple or None): Target mean and standard deviation used to
      reverse target normalization.
    - variance_target (bool): Convert log-variance outputs to standard
      deviations.
    - gev_target (bool): Apply the configured GeV conversion when target
      normalization is not supplied.
    - domain_input (bool or int): If True, append each sample's domain label to
      eventwise features; if an integer, append that constant domain value.
    - verbosity (int): Controls progress output.
    - use_transformer (bool): Preserve cell, track, and flat tensors as
      separate model inputs. Requires ``DetectorGraphTransformer`` and
      six-element batches from ``H5EgammaDataset``.
    
    Returns:
    - predictions (numpy.ndarray): Concatenated predictions in loader order.
      The dataset's target reads are temporarily disabled when supported and
      restored before return.
    """
    _validate_transformer_mode(model, use_transformer)
    model.eval()
    predictions = []
    means_i, means_e = _move_to_device(means, device)
    stds_i, stds_e = _move_to_device(stds, device)
    dataset = getattr(test_loader, "dataset", None)
    previous_skip_target_reads = None
    if dataset is not None and hasattr(dataset, "__getitems__"):
        previous_skip_target_reads = getattr(dataset, "skip_target_reads", False)
        dataset.skip_target_reads = True
    try:
        with torch.inference_mode():
            expected_batches = len(test_loader)
            for batch, data in enumerate(test_loader):
                inputs, eventwise_features, _, domain = _tuple_unpack_to_device(
                    data,
                    device,
                    use_transformer=use_transformer,
                    cell_position_indices=getattr(
                        model, "cell_position_indices", None
                    ),
                    cell_valid_index=getattr(model, "cell_valid_index", None),
                )
                inputs = (
                    _normalize_transformer_inputs(inputs, means_i, stds_i)
                    if use_transformer
                    else _normalize_inputs(inputs, means_i, stds_i)
                )
                eventwise_features = _normalize_inputs(eventwise_features, means_e, stds_e)

                inputs = (
                    _sanitize_transformer_inputs(inputs)
                    if use_transformer
                    else _function_on_inputs(
                        torch.nan_to_num,
                        inputs,
                        (),
                        {"nan": 0.0, "posinf": 0.0, "neginf": 0.0},
                    )
                )
                eventwise_features = torch.nan_to_num(eventwise_features, nan=0.0, posinf=0.0, neginf=0.0)  # Replace NaN values with 0.0
                
                if domain_input or type(domain_input) == int:
                    if type(domain_input) == int:
                        domain = torch.ones_like(domain) * domain_input
                    eventwise_features = torch.column_stack((eventwise_features, domain.to(dtype=eventwise_features.dtype)))

                outputs = _call_with_inputs(model, inputs, eventwise_features)
                outputs = outputs.to(dtype=torch.float32)

                outputs = _prepare_predict_outputs(outputs, device, norm_target, variance_target, gev_target)

                predictions.append(outputs.cpu().numpy())
                if verbosity > 0:
                    print(200*" ", end='\r')  # Clear the line
                    print(f"Prediction batch {batch+1}/{expected_batches}: Predictions shape = {outputs.shape}", end='\r')
            if verbosity > 0:
                print(200*" ", end='\r')  # Clear the line
            if verbosity > -1:
                print("Prediction completed")
    finally:
        if dataset is not None and previous_skip_target_reads is not None:
            dataset.skip_target_reads = previous_skip_target_reads
    return np.concatenate(predictions)

def compressed_training_function(
    h5_files : list[str],
    dataset_class : type[Dataset],
    nn_model : type[torch.nn.Module],
    model_kwargs : dict,
    loss_function : torch.nn.Module,
    optimizer_class : type[torch.optim.Optimizer],
    optimizer_kwargs : dict,
    num_epochs : int = 10,
    mix_files : list[str] | None = None,
    mixture_ratio : float = 0.5,
    exclude_features : list[str] | None = None,
    exclude_fields : dict[str, list[str]] | None = None,
    y_source : str = "truth",
    y_field : str = "pt",
    fallback_source : str | None = None,
    fallback_field : list[str] | None = None,
    valid_fields : dict[str, list[str]] | None = None,
    batch_size : int = 4096,
    num_workers : int = 8,
    prefetch_factor : int = 2,
    persistent_workers : bool = True,
    pin_memory : bool = True,
    domain_adversary : bool = False,
    gradient_reversal_strength : float = 0.1,
    domain_loss_weight : float = 0.20,
    domain_loss_function : Callable | None = None,
    mixed_target_loss_weight : float = 0.20,
    domain_input : bool = False,
    binary_target : bool | float = False,
    validation_split : float = 0.25,
    use_old_model : torch.nn.Module | bool = False,
    discard_remainder : bool = True,
    domain : str = "bool",
    z_target : bool = False,
    norm_target : bool | None = None,
    gev_target : bool = False,
    periodic_save_interval : int | None = None,
    periodic_save_path : str | None = None,
    use_mask : bool | str = False,
    variance_target : str | bool = False,
    means_library_path : str | Path = "./means_library",
    z_pid : tuple[bool, str, str] = (False, "", ""),
    npy_training : bool | Path = False,
    verbosity : int = 1,
    epoch_callback : Callable[[int, float], None] | None = None,
    early_stopping : int | None = None,
    muon_skip_particle_input_projection: bool = False,
    create_synthetic_background : bool = False,
    particle_type : str = "electron",
    use_transformer: bool = False,
) -> tuple[torch.nn.Module, list, list]:
    """
    Create datasets, loaders, models, and optimizer, then train the model.

    The HDF5 or saved-NumPy datasets are split into training and validation
    subsets. Normalization values are loaded from ``means_library_path``;
    model and optimizer instances are created from the supplied classes and
    keyword arguments.

    Arguments:
    - h5_files (list of str): Main HDF5 files.
    - dataset_class (type): Dataset class used for HDF5 training.
    - nn_model (type): Model class instantiated for training.
    - model_kwargs (dict): Model constructor keyword arguments.
    - loss_function (torch.nn.Module): Task loss.
    - optimizer_class (type): Optimizer class. Muon is combined with AdamW for
      non-2D parameters and, by default, the first particle-branch projection
      weights.
    - optimizer_kwargs (dict): Keyword arguments for the selected optimizer.
      With Muon, ``lr``, ``weight_decay``, and ``eps`` are also used for AdamW.

    Keywords:
    - num_epochs (int): Training epochs. Default is 10.
    - mix_files (list of str or None): Additional mixed-source files.
    - mixture_ratio (float): Main-source fraction when mixing. Default is 0.5.
    - exclude_features, exclude_fields: Feature groups or fields to omit.
    - y_source, y_field: Preferred target source and field(s).
    - fallback_source, fallback_field: Optional target fallback source and
      position-matched field(s).
    - valid_fields (dict or None): Fields required to be finite.
    - batch_size (int): Samples per batch. Default is 4096.
    - num_workers (int): DataLoader worker count. Default is 8.
    - prefetch_factor (int): Batches prefetched per worker. Default is 2.
    - persistent_workers (bool): Keep workers alive between epochs.
    - pin_memory (bool): Pin DataLoader memory.
    - domain_adversary (bool): Enable adversarial domain classification.
    - gradient_reversal_strength (float): Gradient-reversal scale.
    - domain_loss_weight (float): Weight of adversarial loss.
    - domain_loss_function (callable or None): Optional domain loss.
    - mixed_target_loss_weight (float): Weight for weak mixed-source targets.
    - domain_input (bool): Append the domain label to eventwise features.
    - binary_target (bool or float): Optional positive target value to classify.
    - validation_split (float): Fraction assigned to validation.
    - use_old_model (torch.nn.Module or bool): Existing model instance to train
      instead of constructing one.
    - discard_remainder (bool): Drop incomplete mixture-ratio batches.
    - domain (str): Mixed-domain target mode (``"bool"`` or ``"int"``).
    - z_target (bool): Train on invariant masses derived from pair targets.
    - norm_target (bool or None): Whether to normalize targets.
    - gev_target (bool): Apply the configured GeV target scaling.
    - periodic_save_interval (int or None): Epoch interval for checkpointing.
    - periodic_save_path (str or None): Checkpoint destination.
    - use_mask (bool or str): Optional mask-model checkpoint path.
    - variance_target (str or bool): Optional fixed-value model checkpoint.
    - means_library_path (str or Path): Normalization-statistics directory.
    - z_pid (tuple): Enable and provide type/isolation checkpoint paths.
    - npy_training (bool or Path): Use saved NumPy data when truthy.
    - verbosity (int): Controls progress output.
    - epoch_callback (callable or None): Called with epoch index and best
      validation loss after each epoch.
    - early_stopping (int or None): Stop training if the validation loss does not improve for this many epochs. 
      Default is None (no early stopping).
    - muon_skip_particle_input_projection (bool): Keep the first particle
      input projection weight(s) on AdamW instead of Muon. Default is True.
    - create_synthetic_background (bool): When True, create synthetic background
      samples by shuffling the lepton 2 particle features across the batch.
    - particle_type (str): Particle type for the model. Default is "electron".
    - use_transformer (bool): Preserve cell, track, and flat tensors for a
      ``DetectorGraphTransformer``. Requires HDF5 dataset batches.
    Returns:
    - tuple: ``(model, train_losses, val_losses, means, stds, norm_target)``.
      The loss lists contain one average value per epoch.
    """
    if not isinstance(muon_skip_particle_input_projection, bool):
        raise TypeError("muon_skip_particle_input_projection must be a boolean.")
    if not isinstance(use_transformer, bool):
        raise TypeError("use_transformer must be a boolean.")
    if use_transformer and npy_training:
        raise ValueError(
            "use_transformer requires HDF5 batches; saved NumPy datasets "
            "combine particle modalities."
        )
    if use_transformer and dataset_class == dataset_classes.ZPairDataset:
        raise ValueError(
            "use_transformer requires cell, track, and flat modality batches; "
            "ZPairDataset returns particle pairs instead."
        )
    if use_transformer and z_pid[0]:
        raise ValueError("z_pid preprocessing does not support transformer inputs.")
    if use_transformer and (variance_target or create_synthetic_background):
        raise ValueError(
            "Transformer mode does not support the compressed trainer's "
            "legacy variance or synthetic-background models."
        )

    model_kwargs = dict(model_kwargs)
    data_type = misc_functions._particle_feature_name(particle_type)
    if fallback_source is None:
        fallback_source = data_type

    train_size_egam = int((1 - validation_split) * len(h5_files))
    train_size_data = int((1 - validation_split) * len(mix_files))

    if dataset_class == dataset_classes.ZPairDataset:
        z_pair = True
    else:
        z_pair = False

    mean_dataset = dataset_classes.H5EgammaDataset(
        h5_files[0],
        #mix_files=mix_files[:train_size_data],
        #mixture_ratio=mixture_ratio,
        exclude_features = "truth",
        #exclude_fields = valid_fields,
        y_source = "tracks",
        fallback_source = data_type,
        y_field = None,
    )

    means, stds = data_loading.load_means_stds(means_library_path, data_type, exclude_features = exclude_features, exclude_fields = exclude_fields, dataset = mean_dataset)
    #means, stds = misc_functions.compute_mean_std(mean_dataset, sample_size = 300_000, batch_size=batch_size, num_workers=num_workers, persistent_workers=persistent_workers, pin_memory=pin_memory)

    if norm_target:
        if z_target:
            norm_target = (55_000, 40_000) #Temporary solution for z_target means/stds.
        else:   
            means_t, stds_t = data_loading.load_means_stds(means_library_path, data_type, include_fields = {data_type: y_field}, dataset = mean_dataset)
            norm_target = (means_t[0], stds_t[0])
            #norm_target = misc_functions.compute_target_mean_std(mean_dataset, sample_size = 1_000_000, batch_size=batch_size, num_workers=num_workers, persistent_workers=persistent_workers, pin_memory=pin_memory)

    if npy_training:

        train_dataset = dataset_classes.NPYDataset(
            npy_training,
            target_column = y_field,
            dataset_type = "training",
            z_pair = z_pair
        )

        val_dataset = dataset_classes.NPYDataset(
            npy_training,
            target_column = y_field,
            dataset_type = "validation",
            z_pair = z_pair
        )

    else:
        train_dataset = dataset_class(
            h5_files[:train_size_egam],
            mix_files = mix_files[:train_size_data],
            exclude_features = exclude_features,
            exclude_fields = exclude_fields,
            y_source = y_source,
            y_field = y_field,
            fallback_source = fallback_source,
            fallback_field = fallback_field,
            mixture_ratio = mixture_ratio,
            valid_fields = valid_fields,
        )

        val_dataset = dataset_class(
            h5_files[train_size_egam:],
            mix_files = mix_files[train_size_data:],
            exclude_features = exclude_features,
            exclude_fields = exclude_fields,
            y_source = y_source,
            y_field = y_field,
            fallback_source = fallback_source,
            fallback_field = fallback_field,
            mixture_ratio = mixture_ratio,
            valid_fields = valid_fields,
        )

    cell_position_fields = model_kwargs.pop("cell_position_fields", None)
    cell_valid_field = model_kwargs.pop("cell_valid_field", None)
    if (cell_position_fields is None) != (cell_valid_field is None):
        raise ValueError(
            "cell_position_fields and cell_valid_field must be provided together."
        )
    if cell_position_fields is not None:
        if not use_transformer:
            raise ValueError(
                "Cell geometry fields can only be configured for transformer models."
            )
        if not isinstance(cell_position_fields, (tuple, list)) or len(cell_position_fields) != 3:
            raise ValueError("cell_position_fields must name exactly three fields.")
        if not isinstance(cell_valid_field, str):
            raise TypeError("cell_valid_field must be a field name.")
        cell_fields = train_dataset._field_names.get("cells", [])
        requested_cell_fields = [*cell_position_fields, cell_valid_field]
        missing_cell_fields = [
            field for field in requested_cell_fields if field not in cell_fields
        ]
        if missing_cell_fields:
            raise ValueError(
                "Transformer cell geometry fields are missing from the dataset: "
                f"{missing_cell_fields}. Available cell fields: {cell_fields}."
            )
        if "cell_position_indices" in model_kwargs or "cell_valid_index" in model_kwargs:
            raise ValueError(
                "Configure cell fields by name or by index, not both."
            )
        model_kwargs["cell_position_indices"] = tuple(
            cell_fields.index(field) for field in cell_position_fields
        )
        model_kwargs["cell_valid_index"] = cell_fields.index(cell_valid_field)

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if npy_training:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers, pin_memory=pin_memory)
    else:
        train_sampler = data_loading.ShuffledContiguousBatchSampler(len(train_dataset), batch_size=batch_size, dataset=train_dataset, discard_remainder=discard_remainder)
        train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=num_workers, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers, pin_memory=pin_memory)

    if npy_training:
        particle_fields = np.zeros(train_dataset.feature_length, dtype=bool)
        event_fields = np.zeros(train_dataset.eventwise_length, dtype=bool)
    else:
        particle_fields = [field for field in train_dataset.fields if not field.startswith("eventwise_")]
        event_fields = [field for field in train_dataset.fields if field.startswith("eventwise_")]

    if domain_input:
        event_size = len(event_fields) + 1
    else:
        event_size = len(event_fields)

    if use_transformer:
        particle_size = None
        embedding_size = None
    elif z_pid[0]:
        if particle_type == "electron":
            from functions_library.models_dicts import model_kwargs_dict_electron as model_kwargs_dict
        elif particle_type == "muon":
            from functions_library.models_dicts import model_kwargs_dict_muon as model_kwargs_dict
        else:
            from functions_library.models_dicts import model_kwargs_dict_tau as model_kwargs_dict

        type_model_kwargs = model_kwargs_dict["type"]
        isolation_model_kwargs = model_kwargs_dict["isolation"]

        type_model = neural_models.ParticleOriginNetwork(
            len(particle_fields) // 2,
            event_size,
            **type_model_kwargs
        ).to(device)
        isolation_model = neural_models.ParticleOriginNetwork(
            len(particle_fields) // 2,
            event_size,
            **isolation_model_kwargs
        ).to(device)
        type_model.load_state_dict(torch.load(z_pid[1], map_location=device))
        isolation_model.load_state_dict(torch.load(z_pid[2], map_location=device))

        target_fields = [field for field in train_dataset.y_fields]
        particle_size = len(target_fields) - 2
        embedding_size = model_kwargs["particle_hidden_sizes"][-1] * 2 + model_kwargs["event_hidden_sizes"][-1]
    elif dataset_class == dataset_classes.ZPairDataset:
        particle_size = len(particle_fields) // 2
        embedding_size = model_kwargs["particle_hidden_sizes"][-1] * 2 + model_kwargs["event_hidden_sizes"][-1]
    else:
        particle_size = len(particle_fields)
        embedding_size = model_kwargs["particle_hidden_sizes"][-1] + model_kwargs["event_hidden_sizes"][-1]

    if use_old_model == False:
        if use_transformer:
            model = nn_model(**model_kwargs).to(device)
        else:
            model = nn_model(
                particle_size,
                event_size,
                **model_kwargs
            ).to(device)
    else:
        model = use_old_model.to(device)

    if use_transformer:
        if not isinstance(model, neural_models.DetectorGraphTransformer):
            raise TypeError(
                "use_transformer=True requires nn_model or use_old_model "
                "to be a DetectorGraphTransformer."
            )
        with torch.no_grad():
            sample = train_dataset[0]
            sample_inputs = [
                feature.unsqueeze(0).to(device) for feature in sample[:4]
            ]
            if domain_input:
                sample_domain = sample[5].reshape(1).to(
                    device=device,
                    dtype=sample_inputs[3].dtype,
                )
                sample_inputs[3] = torch.column_stack(
                    (sample_inputs[3], sample_domain)
                )
            if (
                model.cell_position_indices is not None
                and model.cell_valid_index is not None
            ):
                cell_mask, cell_positions = _cell_graph_inputs(
                    sample_inputs[0],
                    model.cell_position_indices,
                    model.cell_valid_index,
                )
                model(
                    *sample_inputs,
                    cell_padding_mask=cell_mask,
                    cell_positions=cell_positions,
                )
            else:
                model(*sample_inputs)
        embedding_size = model.class_token.shape[-1]

    if variance_target:
        if particle_type == "electron":
            from functions_library.models_dicts import model_kwargs_dict_electron as model_kwargs_dict
        elif particle_type == "muon":
            from functions_library.models_dicts import model_kwargs_dict_muon as model_kwargs_dict
        else:
            from functions_library.models_dicts import model_kwargs_dict_tau as model_kwargs_dict

        variance_model_kwargs = model_kwargs_dict["pt"] #Temporary solution which does not work if eta and phi models are created
        variance_model = neural_models.ParticleOriginNetwork(
            particle_size,
            event_size,
            **variance_model_kwargs
        ).to(device)
        variance_model.load_state_dict(torch.load(variance_target, map_location=device))
    else:
        variance_model = None

    if domain_adversary:
        domain_adversary = neural_models.DomainAdversary(
            embedding_size=embedding_size,
            domain_count=1,
        )
        gradient_reversal = neural_models.GradientReversal(strength = gradient_reversal_strength)
    else:
        domain_adversary = None
        gradient_reversal = None

    named_parameters = list(model.named_parameters())
    if domain_adversary is not None:
        named_parameters.extend(
            (f"domain_adversary.{name}", parameter)
            for name, parameter in domain_adversary.named_parameters()
        )
    optimizer = _create_optimizer(
        optimizer_class,
        named_parameters,
        optimizer_kwargs,
        muon_skip_particle_input_projection,
    )

    print(f"Model parameters: {model_kwargs}")
    print(f"Optimizer parameters: {optimizer_kwargs}")
    train_losses, val_losses = train_model(model, 
                                           optimizer, 
                                           loss_function, 
                                           train_loader, 
                                           val_loader, 
                                           num_epochs=num_epochs, 
                                           device=device, 
                                           means=means, 
                                           stds=stds, 
                                           binary_target=binary_target, 
                                           domain_adversary = domain_adversary, 
                                           gradient_reversal = gradient_reversal,
                                           domain_loss_function = domain_loss_function, 
                                           domain_loss_weight = domain_loss_weight, 
                                           mixed_target_loss_weight = mixed_target_loss_weight,
                                           domain_input = domain_input,
                                           discard_remainder = discard_remainder,
                                           domain = domain,
                                           z_target = z_target,
                                           norm_target = norm_target,
                                           gev_target = gev_target,
                                           periodic_save_interval = periodic_save_interval,
                                           periodic_save_path = periodic_save_path,
                                           use_mask = use_mask,
                                           variance_target = variance_model,
                                           z_pid = (z_pid[0], type_model, isolation_model) if z_pid[0] else (False, None, None),
                                           verbosity = verbosity,
                                           epoch_callback = epoch_callback,
                                           early_stopping = early_stopping,
                                           synthetic_background = create_synthetic_background,
                                           particle_type = particle_type,
                                           use_transformer = use_transformer,
                                           )
    return model, train_losses, val_losses, means, stds, norm_target