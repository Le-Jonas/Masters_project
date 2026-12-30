def _find_h5_files(base_string: str, file_type: str = "EGAM") -> tuple:
    egam1_str = base_string + f"MC_{file_type}1"
    egam7_str = base_string + f"MC_{file_type}7"
    data_str = base_string + f"DATA_{file_type}"
    if file_type == "EGAM":
        name_strings = [
            f"MC_{file_type}1",
            f"MC_{file_type}7",
            f"DATA_{file_type}",
            f"MC_{file_type}",
        ]
        full_strings = [egam1_str, egam7_str, data_str]
        h5_files_dir = data_loading.create_path_lists(
            full_strings,
            outputs=name_strings,
            mixing_list=[(0, 1)],
            seed=42,
        )
        h5_files_egam1 = h5_files_dir[name_strings[0]]
        h5_files_egam7 = h5_files_dir[name_strings[1]]
        h5_files_data = h5_files_dir[name_strings[-2]]
        h5_files_egam = h5_files_dir[name_strings[-1]]
    else:
        name_strings = [f"MC_{file_type}1", f"DATA_{file_type}"]
        full_strings = [egam1_str, data_str]
        h5_files_dir = data_loading.create_path_lists(
            full_strings, outputs=name_strings, seed=42
        )
        h5_files_egam1 = h5_files_dir[name_strings[0]]
        h5_files_egam = h5_files_egam1
        h5_files_data = h5_files_dir[name_strings[-1]]
        h5_files_egam7 = []

    return h5_files_egam1, h5_files_egam7, h5_files_data, h5_files_egam

def _train(n_epoch: int, save_model: bool = True, trial=None):
    global npy_lr_modify
    # Choose two folders from the same particle type and simulation category.
    base_string = f"/groups/hep/morancho/ATLAS_Open_Data/Zee_Analysis/h5/"
    h5_file_name = (
        "EGAM" if particle_type == "electron"
        else "MUON" if particle_type == "muon"
        else "TAU"
    )
    h5_files_sig, h5_files_bkg, h5_files_data, h5_files_mc = _find_h5_files(
        base_string, file_type=h5_file_name
    )
    h5_files_data = h5_files_data[:20]

    first_index_field = (
        "firstEgammaIndex" if particle_type == "electron"
        else "firstMuonIndex" if particle_type == "muon"
        else "firstTauIndex"
    )
    exclude_fields = {
        data_type: ["pt", "eta", "phi", "e", "truthOrigin", "truthType",
                    "passid_VeryLoose", "passid_Loose", "passid_Medium",
                    "passid_Tight", "passiso_Loose_VarRad"],
        "truth": ["pt", "eta", "phi"],
        "eventwise": [
            first_index_field, "eventNumber", "runNumber", "mcEventWeight"
        ],
    }
    valid_fields = {
        data_type: ["pt", "eta", "phi", "truthOrigin", "truthType",
                    "passid_VeryLoose", "passid_Loose", "passid_Medium",
                    "passid_Tight", "passiso_Loose_VarRad"],
        "truth": ["pt", "eta", "phi"],
    }
    particle_library = Path(f"../Masters_project/{particle_type}_library")
    models_path = particle_library / "models_library"
    models_path.mkdir(parents=True, exist_ok=True)
    means_library_path = particle_library / "means_library"

    epoch_callback = None
    #if trial is not None:
    #    def epoch_callback(epoch, best_val_loss):
    #        trial.report(best_val_loss, step=epoch)
    #        if trial.should_prune():
    #            raise opt.TrialPruned()

    for variable in variables:
        dataset_class = variable_kwargs_dict[variable]["dataset"]
        nn_model = variable_kwargs_dict[variable]["nn_model"]
        loss_class = variable_kwargs_dict[variable]["loss_function"]
        binary_target = variable_kwargs_dict[variable]["binary_target"]
        norm_target = variable_kwargs_dict[variable]["norm_target"]
        gev_target = variable_kwargs_dict[variable]["gev_target"]
        field = variable_kwargs_dict[variable]["y_field"]
        if particle_type == "muon" and variable == "type":
            binary_target *= 3
        elif particle_type == "tau" and variable == "type":
            raise NotImplementedError(
                "Training the type model for tau is not implemented yet."
            )
        try:
            var_name = variable.split("_")[0]
            logvar_name = variable.split("_")[1]
            if logvar_name == "logvar":
                variance_target = str(models_path / f"model_{var_name}.pth")
        except IndexError:
            variance_target = False

        if nn_model == neural_models.DetectorGraphTransformer:
            use_transformer = True
        else:
            use_transformer = False

        model_kwargs = model_kwargs_dict[variable]
        optimizer_kwargs = optimizer_kwargs_dict[variable]
        z_target = True if variable == "z" else False
        use_mask = variable in ["pt", "eta", "phi", "pt_logvar", "z"]

        if npy_training is not None:
            if npy_lr_modify:
                optimizer_kwargs["lr"] *= 100
                npy_lr_modify = False


        mc_files = (
            h5_files_sig
            if variable in ["z", "pt", "pt_logvar", "eta", "phi"]
            else h5_files_mc
        )
        variable_name = "pair_" + variable if variable in ["z", "origin", "origin-all"] else variable
        periodic_save_interval = 4 if save_model else None
        periodic_save_path = (
            str(models_path / f"model_{variable_name}.pth") if save_model else None
        )
        synthetic_background = variable in ["origin", "origin-all"]
        if variable != "origin":
            model, train_losses, val_losses, _, _, _ = model_training.compressed_training_function(
                h5_files = mc_files,
                mix_files = h5_files_data,
                mixture_ratio = 0.66,
                dataset_class = dataset_class,
                nn_model = nn_model,
                model_kwargs = model_kwargs,
                loss_function = loss_class,
                optimizer_class = torch.optim.Muon,
                optimizer_kwargs = optimizer_kwargs,
                batch_size = 4096,
                num_workers = 7,
                exclude_features = ["truth"],
                exclude_fields = exclude_fields,
                y_field = field[0],
                fallback_field = field[1],
                fallback_source = data_type,
                valid_fields = valid_fields,
                binary_target = binary_target,
                z_target = z_target,
                norm_target = norm_target,
                gev_target = gev_target,
                pin_memory = True,
                num_epochs = n_epoch,
                #domain_adversary = True,
                #domain_loss_function = torch.nn.BCEWithLogitsLoss(),
                #domain_loss_weight = 0.05,
                #gradient_reversal_strength = 0.50,
                mixed_target_loss_weight = 1.0,
                domain_input = True,
                domain = "bool",
                periodic_save_interval = periodic_save_interval,
                periodic_save_path = periodic_save_path,
                means_library_path = means_library_path,
                use_mask = use_mask,
                npy_training = npy_training,
                verbosity = 0,
                variance_target = variance_target,
                prefetch_factor = 2,
                persistent_workers = True,
                epoch_callback = epoch_callback,
                create_synthetic_background = synthetic_background,
                particle_type = particle_type,
                use_transformer = use_transformer,
            )
            if save_model:
                torch.save(model.state_dict(), models_path / f"model_{variable_name}.pth")

        else:
            model, train_losses, val_losses, _, _, _ = model_training.compressed_training_function(
                h5_files = mc_files,
                mix_files = h5_files_data,
                mixture_ratio = 0.66,
                dataset_class = dataset_class,
                nn_model = nn_model,
                model_kwargs = model_kwargs,
                loss_function = loss_class,
                optimizer_class = torch.optim.Muon,
                optimizer_kwargs = optimizer_kwargs,
                batch_size = 2048,
                num_workers = 7,
                exclude_features = ["truth"],
                exclude_fields = exclude_fields,
                y_source = data_type,
                fallback_source = data_type,
                y_field = ["truthOrigin", "pt", "eta", "phi", "z0", "sig_z0"],
                fallback_field = ["passid_Loose", "pt", "eta", "phi", "z0", "sig_z0"],
                valid_fields = valid_fields,
                binary_target = binary_target,
                z_target = z_target,
                norm_target = norm_target,
                pin_memory = True,
                num_epochs = n_epoch,
                #domain_adversary = True,
                #domain_loss_function = torch.nn.BCEWithLogitsLoss(),
                #domain_loss_weight = 0.05,
                #gradient_reversal_strength = 0.50,
                mixed_target_loss_weight = 1.0,
                domain_input = True,
                periodic_save_interval = periodic_save_interval,
                periodic_save_path = periodic_save_path,
                means_library_path = means_library_path,
                z_pid = (
                    True,
                    str(models_path / "model_type.pth"),
                    str(models_path / "model_isolation.pth"),
                ),
                epoch_callback = epoch_callback,
                create_synthetic_background = synthetic_background,
                verbosity = 0,
                particle_type = particle_type,
            )

            if save_model:
                torch.save(model.state_dict(), models_path / f"model_{variable_name}.pth")

        fig = plt.figure(figsize=(10, 6))
        plt.plot(np.arange(len(train_losses)), train_losses, label="Training Loss")
        plt.plot(np.arange(len(val_losses)), val_losses, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training and Validation Loss for {variable_name}")
        plt.legend()
        plotting_funcs.save_plot(f"../Masters_project/plots/{date.today()}/loss_plot_{variable_name}.png", fig)
        plt.close()
    print("Training completed successfully.")

def _write(write_string: str):
    base_string = "/groups/hep/morancho/ATLAS_Open_Data/Zee_Analysis/h5/"
    h5_file_name = (
        "EGAM" if particle_type == "electron"
        else "MUON" if particle_type == "muon"
        else "TAU"
    )
    h5_files_egam1, h5_files_egam7, h5_files_data, h5_files_egam = (
        _find_h5_files(base_string, file_type=h5_file_name)
    )

    validation_split = 0.25
    train_size_egam = int((1 - validation_split) * len(h5_files_egam))
    train_size_data = int((1 - validation_split) * len(h5_files_data))

    particle_library = Path(f"../Masters_project/{particle_type}_library")
    models_path = particle_library / "models_library"
    means_path = particle_library / "means_library"
    csv_path = particle_library / "csv_library"
    csv_path.mkdir(parents=True, exist_ok=True)
    subset_path = particle_library / "subset_library"
    subset_path.mkdir(parents=True, exist_ok=True)
    first_index_field = (
        "firstEgammaIndex" if particle_type == "electron"
        else "firstMuonIndex" if particle_type == "muon"
        else "firstTauIndex"
    )
    exclude_fields = {
        data_type: ["pt", "eta", "phi", "e", "truthOrigin", "truthType",
                    "passid_VeryLoose", "passid_Loose", "passid_Medium",
                    "passid_Tight", "passiso_Loose_VarRad"],
        "truth": ["pt", "eta", "phi"],
        "eventwise": [
            first_index_field, "eventNumber", "runNumber", "mcEventWeight"
        ],
    }
    valid_fields = {
        data_type: ["pt", "eta", "phi", "truthOrigin", "truthType",
                    "passid_VeryLoose", "passid_Loose", "passid_Medium",
                    "passid_Tight", "passiso_Loose_VarRad"],
        "truth": ["pt", "eta", "phi"],
    }
    model_configs = {
        "z": [False, True],
        "pt": [False, True],
        "pt_logvar": [False, True],
        "eta": [False, False],
        "phi": [False, False],
        "origin": [False, False],
        "type": [False, False],
        "isolation": [False, False],
    }
    if write_string in ["model_to_csv", "all"]:
        data_loading.models_to_csv_files(
            models_path,
            csv_path,
            model_kwargs_dict,
            h5_files_egam[train_size_egam:],
            h5_files_data[train_size_data:],
            exclude_fields=exclude_fields,
            valid_fields = valid_fields,
            batch_size = 2048,
            num_workers = 7,
            pin_memory = False,
            max_rows = 1_000_000,
            model_type = "egamma",
            model_configs = model_configs,
            domain_input = True,
            npy_training = npy_training,
            means_path = means_path,
            prediction_list = variables,
            particle_type = particle_type,
        )
    if write_string in ["model_to_csv", "all"]:
        data_loading.models_to_csv_files(
            models_path,
            csv_path,
            model_kwargs_dict,
            h5_files_egam[train_size_egam:],
            h5_files_data[train_size_data:],
            exclude_fields=exclude_fields,
            valid_fields = valid_fields,
            batch_size = 2048,
            num_workers = 7,
            pin_memory = False,
            max_rows = 1_000_000,
            model_type = "pair",
            model_configs = model_configs,
            npy_training = npy_training,
            domain_input = True,
            prediction_list = variables,
            means_path = means_path,
            synthetic_background = True,
            particle_type = particle_type,
        )
    if write_string in ["data_to_csv", "all"]:
        data_loading.datasets_to_csv_files(
            h5_files_egam[train_size_egam:],
            h5_files_data[train_size_data:],
            csv_path,
            exclude_fields=exclude_fields,
            valid_fields = valid_fields,
            batch_size = 2048,
            num_workers = 7,
            pin_memory = False,
            max_rows = 1_000_000,
            synthetic_background = True,
            particle_type = particle_type,
            )

    if write_string in ["data_to_subset", "all"]:
        file_lists = [
            (files, name)
            for files, name in (
                (h5_files_egam1, "sig"),
                (h5_files_egam7, "bkg"),
                (h5_files_data, "data"),
            )
            if files
        ]
        y_field = variable_kwargs_dict[variables[0]]["y_field"][0]
        fallback_field = variable_kwargs_dict[variables[0]]["y_field"][1]
        pair_dataset = variables[0] in ["z", "origin", "origin-all"]
        sample_size = 20_000 if pair_dataset else 50_000
        for files, name in file_lists:
            data_loading.save_data_subset(
                files,
                subset_path,
                name,
                valid_fields = valid_fields,
                exclude_features = ["truth"],
                exclude_fields = exclude_fields,
                sample_size = sample_size,
                y_field = y_field,
                fallback_field = fallback_field,
                z_pair = pair_dataset,
                particle_type = particle_type,
            )
    if write_string in ["save_field_names", "all"]:
        dataset = dataset_classes.H5EgammaDataset(
            h5_files_egam1[0],
            exclude_features=["truth"],
            exclude_fields=exclude_fields,
        )
        np.savetxt(
            subset_path / f"field_names_{data_type}.csv",
            dataset.fields,
            delimiter=",",
            fmt="%s",
        )
    print("Writing completed successfully.")

def _plot():
    base_string = f"/groups/hep/wrt770/Master_Project/git_shared/Masters_project"
    csv_string = f"{base_string}/csv_library"
    atlas_mass_paths = [f"{csv_string}/z_pair_atlas_mc.csv", f"{csv_string}/z_pair_atlas_data.csv"]
    atlas_origin_paths = [f"{csv_string}/origin_pair_atlas_mc.csv", f"{csv_string}/origin_pair_atlas_data.csv"]
    predictions_paths = [f"{csv_string}/origin_pair_predictions_mc.csv", f"{csv_string}/origin_pair_predictions_data.csv"]
    origin_truth_path = f"{csv_string}/origin_pair_truth_mc.csv"
    z_mass_truth_path = f"{csv_string}/z_pair_truth_mc.csv"
    save_namespace = ["mc", "data"]
    plotting_path = f"{base_string}/plots/{date.today()}/"

    N_pred_true, N_cut_true, N_pred_fit_mc, N_cut_fit_mc, N_pred_fit_data, N_cut_fit_data = misc_functions.create_pseudo_roc_curve(
        predictions_paths, atlas_mass_paths, atlas_origin_paths, origin_truth_path, z_mass_truth_path, plotting_path, 
        save_namespace=save_namespace, bins = np.arange(54.75, 125.25, 0.5), n_total = 100)

    #print(f"N_tp and N_fp for the cut threshold: {N_cut_true}, {N_cut_fit_mc}, {N_cut_fit_data}")
    #print(f"N_tp and N_fp for the pseudo-roc curve: {N_pred_true}, {N_pred_fit_mc}, {N_pred_fit_data}")

    print("Plotting completed successfully.")

def _test(test_length: int):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    base_string = "/groups/hep/morancho/ATLAS_Open_Data/Zee_Analysis/h5/"
    h5_file_name = (
        "EGAM" if particle_type == "electron"
        else "MUON" if particle_type == "muon"
        else "TAU"
    )
    h5_files_egam1, h5_files_egam7, h5_files_data, h5_files_egam = (
        _find_h5_files(base_string, file_type=h5_file_name)
    )
    h5_files_data = h5_files_data[:20]

    batch_size = 4096
    num_workers = 7
    pin_memory = True
    persistent_workers = True
    model_kwargs = {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 8], "event_hidden_sizes" : [64, 64, 16, 4], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1}
    valid_fields = {
        data_type: ["pt", "eta", "phi", "e", "truthOrigin", "truthType",
                    "passid_VeryLoose", "passid_Loose", "passid_Medium",
                    "passid_Tight", "passiso_Loose_VarRad"],
        "truth": ["pt", "eta", "phi"],
    }
    use_mask = True
    mixed_target_loss_weight = 0.80

    test_dataset = dataset_classes.H5EgammaDataset(
        h5_files_egam,
        mix_files = h5_files_data,
        mixture_ratio = 0.66,
        exclude_features = ["truth"],
        exclude_fields = valid_fields,
        y_source = "truth",
        y_field = ["pt", "truthType"],
        fallback_source = data_type,
        fallback_field = ["pt", "passid_Tight"],
        valid_fields = valid_fields,
    )

    means, stds = misc_functions.compute_mean_std(test_dataset, sample_size=100_000, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers, verbosity=0)
    sampler = data_loading.ShuffledContiguousBatchSampler(len(test_dataset), batch_size=batch_size, dataset=test_dataset, discard_remainder=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_sampler = sampler, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

    particle_fields = [field for field in test_dataset.fields if not field.startswith("eventwise_")]
    event_fields = [field for field in test_dataset.fields if field.startswith("eventwise_")]

    event_size = len(event_fields) + 1
    particle_size = len(particle_fields)
    embedding_size = model_kwargs["particle_hidden_sizes"][-1] + model_kwargs["event_hidden_sizes"][-1]

    model = neural_models.ParticleOriginNetwork(
        particle_size,
        event_size,
        **model_kwargs
    ).to(device)

    loss_function = training_classes.LogCoshLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters())

    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


    means_i, means_e = model_training._move_to_device(means, device)
    stds_i, stds_e = model_training._move_to_device(stds, device)

    print(f"Warming up the loader and data files {test_length} batches")
    for batch, data in enumerate(test_loader):
        if batch >= test_length:
            break

    print(f"Starting time evaluation of loading only for {test_length} batches")
    time_start = time.perf_counter()
    for batch, data in enumerate(test_loader):
        if batch >= test_length:
            break
    time_end = time.perf_counter()
    print(f"Time taken to load {test_length} batches: {time_end - time_start:.2f} seconds")

    print(f"Starting time evaluation of loading and preprocessing for {test_length} batches")
    time_start = time.perf_counter()
    for batch, data in enumerate(test_loader):
        inputs, eventwise_features, targets, domain_targets, _ = model_training._prepare_training_inputs(
            data,
            device,
            (means_i, means_e),
            (stds_i, stds_e),
            use_mask=use_mask,
            verbosity=0,
            domain_input=True,
            particle_type=particle_type,
        )
        if batch >= test_length:
            break
    time_end = time.perf_counter()
    print(f"Time taken to load and preprocess {test_length} batches: {time_end - time_start:.2f} seconds")

    print(f"Starting time evaluation of full training process for {test_length} batches")
    time_start = time.perf_counter()
    running_loss = 0.0
    samples_seen = 0
    for batch, data in enumerate(test_loader):
        inputs, eventwise_features, targets, domain_targets, _ = model_training._prepare_training_inputs(
            data,
            device,
            (means_i, means_e),
            (stds_i, stds_e),
            use_mask=use_mask,
            verbosity=0,
            domain_input=True,
            particle_type=particle_type,
        )
        optimizer.zero_grad()
        outputs = model_training._call_with_inputs(model, inputs, eventwise_features)
        targets = targets.to(dtype=outputs.dtype)

        loss = model_training._weighted_task_loss(
            loss_function,
            outputs,
            targets,
            domain_targets,
            mixed_target_loss_weight,
        )

        loss.backward()
        optimizer.step()
        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        samples_seen += batch_size
        average_loss = running_loss / samples_seen

        if batch >= test_length:
            break
    time_end = time.perf_counter()
    print(f"Time taken to train on {test_length} batches: {time_end - time_start:.2f} seconds")
    print(f"Testing completed successfully.")

if __name__ == "__main__":
    particle_type = "electron"  # Change this to "muon" or "tau" as needed

    import torch
    import matplotlib.pyplot as plt
    import numpy as np
    from functions_library import dataset_classes, neural_models, training_classes, model_training, data_loading, misc_functions, plotting_funcs
    from pathlib import Path
    from datetime import date
    import time

    data_type = misc_functions._particle_feature_name(particle_type)

    if particle_type == "electron":
        from functions_library.models_dicts import model_kwargs_dict_electron as model_kwargs_dict, fields_dict_electron as fields_dict, optimizer_kwargs_dict_electron as optimizer_kwargs_dict, variable_kwargs_dict
    elif particle_type == "muon":
        from functions_library.models_dicts import model_kwargs_dict_muon as model_kwargs_dict, fields_dict_muon as fields_dict, optimizer_kwargs_dict_muon as optimizer_kwargs_dict, variable_kwargs_dict
    elif particle_type == "tau":
        from functions_library.models_dicts import model_kwargs_dict_tau as model_kwargs_dict, fields_dict_tau as fields_dict, optimizer_kwargs_dict_tau as optimizer_kwargs_dict, variable_kwargs_dict
    else:
        raise ValueError("Invalid particle type. Choose from 'electron', 'muon', or 'tau'.")

    npy_training = None #"./subset_library" #Method to use preprocessed npy files for training and writing. Much faster but only small subset
    npy_lr_modify = False
    variables = ["pt"]

    time_start = time.perf_counter()
    _train(25, save_model=True)
    #_write("model_to_csv")
    #_plot("pseudo_roc_plot")
    #_test(100)
    time_end = time.perf_counter()
    print(f"Total execution time: {time_end - time_start:.2f} seconds")
