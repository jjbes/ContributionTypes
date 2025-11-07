import yaml
import subprocess
import shlex

with open("configs/llms_slurm.yaml", "r") as f:
    config_data = yaml.safe_load(f)

NB_SEEDS = 1 # Number of model seeds to run

#Running slurm scripts
for file_name, item in config_data.items():
    model_name = item["model_name"]
    model_folder = item["model_folder"]
    batch_size = item["batch_size"]
    k_shots = item["k_shots"]
    srun_params_list = item["srun_params"]
    srun_params_str = " ".join(srun_params_list)
    srun_params = shlex.split(srun_params_str) #Safely split arguments

    for seed in range(NB_SEEDS):
        python_cmd = [
            "python", "utils/predict_llms.py",
            "--dataset", "taln-ls2n/ARRContributions",
            "--instructions", "templates/instructions.md",
            "--typology", "templates/typology.json",
            "--model_name", str(model_name),
            "--model_folder", str(model_folder),
            "--file_name", str(file_name),
            "--batch_size", str(batch_size),
            "--k_shots", str(k_shots),
            "--seed", str(seed),
        ]

        full_cmd = ["srun"] + srun_params + python_cmd

        print("[Running]:", " ".join(full_cmd))
        subprocess.Popen(full_cmd, stdout=subprocess.PIPE)
