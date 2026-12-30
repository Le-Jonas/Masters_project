import torch.nn as tnn
from functions_library import neural_models, training_classes, dataset_classes

model_kwargs_dict_electron = {
    "type" : {"particle_hidden_sizes": [1024, 512, 256, 256], "event_hidden_sizes" : [64, 32, 32, 32, 8], "consolidation_hidden_sizes" : [256, 128, 128, 32], "output_size" : 1},
    "isolation" : {"particle_hidden_sizes": [512, 256, 128, 128], "event_hidden_sizes" : [48, 24, 8], "consolidation_hidden_sizes" : [128, 128, 128, 128, 32], "output_size" : 1},
    "pt" : {"d_model" : 128, "nhead" : 4, "num_layers" : 4, "dim_feedforward" : 512, "output_size" : 1, "cell_position_fields": ("x", "y", "z"), "cell_valid_field": "valid", "cell_neighbors": 8},
    #"pt" : {"particle_hidden_sizes": [256, 256, 128, 64, 64], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [48, 12], "output_size" : 1},
    "pt_logvar" : {"particle_hidden_sizes": [64, 32, 32, 16, 16], "event_hidden_sizes" : [64, 48, 16], "consolidation_hidden_sizes" : [16, 4], "output_size" : 1},
    "eta" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "phi" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "origin" : {"particle_hidden_sizes": [512, 512, 256, 256, 128], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [128, 32], "output_size" : 1},
    "origin-all" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "z" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1}
}

model_kwargs_dict_muon = {
    "type" : {"particle_hidden_sizes": [1024, 512, 256, 256], "event_hidden_sizes" : [64, 32, 32, 32, 8], "consolidation_hidden_sizes" : [256, 128, 128, 32], "output_size" : 1},
    "isolation" : {"particle_hidden_sizes": [512, 256, 128, 128], "event_hidden_sizes" : [48, 24, 8], "consolidation_hidden_sizes" : [128, 128, 128, 128, 32], "output_size" : 1},
    "pt" : {"d_model" : 128, "nhead" : 4, "num_layers" : 4, "dim_feedforward" : 512, "output_size" : 1, "cell_position_fields": ("x", "y", "z"), "cell_valid_field": "valid", "cell_neighbors": 8},
    #"pt" : {"particle_hidden_sizes": [256, 256, 128, 64, 64], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [48, 12], "output_size" : 1},
    "pt_logvar" : {"particle_hidden_sizes": [64, 32, 32, 16, 16], "event_hidden_sizes" : [64, 48, 16], "consolidation_hidden_sizes" : [16, 4], "output_size" : 1},
    "eta" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "phi" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "origin" : {"particle_hidden_sizes": [512, 512, 256, 256, 128], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [128, 32], "output_size" : 1},
    "origin-all" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "z" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1}
}

model_kwargs_dict_tau = {
    "type" : {"particle_hidden_sizes": [1024, 512, 256, 256], "event_hidden_sizes" : [64, 32, 32, 32, 8], "consolidation_hidden_sizes" : [256, 128, 128, 32], "output_size" : 1},
    "isolation" : {"particle_hidden_sizes": [512, 256, 128, 128], "event_hidden_sizes" : [48, 24, 8], "consolidation_hidden_sizes" : [128, 128, 128, 128, 32], "output_size" : 1},
    "pt" : {"d_model" : 128, "nhead" : 4, "num_layers" : 4, "dim_feedforward" : 512, "output_size" : 1, "cell_position_fields": ("x", "y", "z"), "cell_valid_field": "valid", "cell_neighbors": 8},
    #"pt" : {"particle_hidden_sizes": [256, 256, 128, 64, 64], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [48, 12], "output_size" : 1},
    "pt_logvar" : {"particle_hidden_sizes": [64, 32, 32, 16, 16], "event_hidden_sizes" : [64, 48, 16], "consolidation_hidden_sizes" : [16, 4], "output_size" : 1},
    "eta" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "phi" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "origin" : {"particle_hidden_sizes": [512, 512, 256, 256, 128], "event_hidden_sizes" : [128, 64, 64, 64, 16], "consolidation_hidden_sizes" : [128, 32], "output_size" : 1},
    "origin-all" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1},
    "z" : {"particle_hidden_sizes": [1024, 256, 256, 256, 256, 256, 64, 32], "event_hidden_sizes" : [64, 64, 16, 8], "consolidation_hidden_sizes" : [32, 32, 32, 8], "output_size" : 1}
}



fields_dict_electron = {
    "type" : {"egammas" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "isolation" : {"egammas" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt" : {"egammas" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt_logvar" : {"egammas" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "eta" : {"egammas" : ["eta", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "phi" : {"egammas" : ["phi", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "origin" : {"egammas" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "origin-all" : {"egammas" : ["truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstEgammaIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "z" : {"egammas" : ["z0"]},
}

fields_dict_muon = {
    "type" : {"muons" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "isolation" : {"muons" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt" : {"muons" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt_logvar" : {"muons" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "eta" : {"muons" : ["eta", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "phi" : {"muons" : ["phi", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "origin" : {"muons" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "origin-all" : {"muons" : ["truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstMuonIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "z" : {"muons" : ["z0"]},
}

fields_dict_tau = {
    "type" : {"taus" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "isolation" : {"taus" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt" : {"taus" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "pt_logvar" : {"taus" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "eta" : {"taus" : ["eta", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "phi" : {"taus" : ["phi", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]}, 
    "origin" : {"taus" : ["pt", "e", "truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "origin-all" : {"taus" : ["truthOrigin", "truthType", "passid_VeryLoose", "passid_Loose", "passid_Medium", "passid_Tight", "passiso_Loose_VarRad"], "eventwise" : ["firstTauIndex", "eventNumber", "runNumber", "mcEventWeight"]},
    "z" : {"taus" : ["z0"]},
}

optimizer_kwargs_dict_electron = {
    "type" : {"lr" : 1e-4, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 5e-8, "ns_steps" : 1},
    "isolation" : {"lr" : 5e-4, "momentum" : 0.98, "eps" : 1e-07, "weight_decay" : 6e-7, "ns_steps" : 1},
    "pt" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "pt_logvar" : {"lr" : 1e-3, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 7e-4, "ns_steps" : 9},
    "eta" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "phi" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "origin" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "origin-all" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "z" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
}

optimizer_kwargs_dict_muon = {
    "type" : {"lr" : 1e-4, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 5e-8, "ns_steps" : 1},
    "isolation" : {"lr" : 5e-4, "momentum" : 0.98, "eps" : 1e-07, "weight_decay" : 6e-7, "ns_steps" : 1},
    "pt" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "pt_logvar" : {"lr" : 1e-3, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 7e-4, "ns_steps" : 9},
    "eta" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "phi" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "origin" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "origin-all" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "z" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
}

optimizer_kwargs_dict_tau = {
    "type" : {"lr" : 1e-4, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 5e-8, "ns_steps" : 1},
    "isolation" : {"lr" : 5e-4, "momentum" : 0.98, "eps" : 1e-07, "weight_decay" : 6e-7, "ns_steps" : 1},
    "pt" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "pt_logvar" : {"lr" : 1e-3, "momentum" : 0.93, "eps" : 1e-07, "weight_decay" : 7e-4, "ns_steps" : 9},
    "eta" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "phi" : {"lr" : 5e-4, "momentum" : 0.96, "eps" : 1e-07, "weight_decay" : 2e-7, "ns_steps" : 6},
    "origin" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "origin-all" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
    "z" : {"lr" : 5e-5, "momentum" : 0.97, "eps" : 1e-07, "weight_decay" : 3e-4, "ns_steps" : 9},
}

variable_kwargs_dict = {
    "type" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.ParticleOriginNetwork, "loss_function" : tnn.BCEWithLogitsLoss(), "binary_target" : 2, "norm_target" : False, "gev_target" : False, "y_field": [["truthType", "passid_VeryLoose"], ["passid_Medium", "passid_VeryLoose"]]},
    "isolation" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.ParticleOriginNetwork, "loss_function" : tnn.BCEWithLogitsLoss(), "binary_target" : 1, "norm_target" : False, "gev_target" : False, "y_field": [["passiso_Loose_VarRad"], ["passiso_Loose_VarRad"]]},
    "pt" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.DetectorGraphTransformer, "loss_function" : training_classes.LogCoshLoss(), "binary_target" : False, "norm_target" : False, "gev_target" : True, "y_field": [["pt", "truthType"], ["pt", "passid_Tight"]]},
    "pt_logvar" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.ParticleOriginNetwork, "loss_function" : training_classes.GaussianVarianceNLLLoss(), "binary_target" : False, "norm_target" : False, "gev_target" : True, "y_field": [["pt", "truthType"], ["pt", "passid_Tight"]]},
    "eta" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.ParticleOriginNetwork, "loss_function" : tnn.MSELoss(), "binary_target" : False, "norm_target" : False, "gev_target" : False, "y_field": [["eta", "truthType"], ["eta", "passid_Tight"]]},
    "phi" : {"dataset": dataset_classes.H5EgammaDataset, "nn_model" : neural_models.ParticleOriginNetwork, "loss_function" : training_classes.AngularMSELoss(), "binary_target" : False, "norm_target" : False, "gev_target" : False, "y_field": [["phi", "truthType"], ["phi", "passid_Tight"]]},
    "origin" : {"dataset": dataset_classes.ZPairDataset, "nn_model" : neural_models.ParticlePairNetwork, "loss_function" : tnn.BCEWithLogitsLoss(), "binary_target" : 13, "norm_target" : True, "gev_target" : False, "y_field": [["truthOrigin", "pt", "eta", "phi", "z0", "sig_z0"], ["passid_Loose", "pt", "eta", "phi", "z0", "sig_z0"]]},
    "origin-all" : {"dataset": dataset_classes.ZPairDataset, "nn_model" : neural_models.ParticlePairNetwork, "loss_function" : tnn.BCEWithLogitsLoss(), "binary_target" : 13, "norm_target" : False, "gev_target" : False, "y_field": [["truthOrigin", "pt", "eta", "phi"], ["passid_Loose", "pt", "eta", "phi"]]},
    "z" : {"dataset": dataset_classes.ZPairDataset, "nn_model" : neural_models.ParticlePairNetwork, "loss_function" : training_classes.LogCoshLoss(), "binary_target" : False, "norm_target" : False, "gev_target" : True, "y_field": [["pt", "eta", "phi"], ["pt", "eta", "phi"]]}
}