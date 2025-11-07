import yaml
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

MAX_WORKERS = 1 #Number of parallel scripts to run
NB_SEEDS = 5 # Number of model seeds to run

with open("configs/plms.yaml", "r") as f:
    config_data = yaml.safe_load(f)

#Building script commands
commands = []

for file_name, item in config_data.items():
    model = item["model"]
    batch_size = item["batch_size"]

    for seed in range(NB_SEEDS):
        cmd = [
            "python", "utils/predict_plms.py",
            "--dataset", "taln-ls2n/ARRContributions",
            "--model", str(model),
            "--file_name", str(file_name),
            "--batch_size", str(batch_size),
            "--seed", str(seed),
        ]
        commands.append(cmd)

# Handling parallel scripts
def run_command(cmd):
    print("[Running]:", " ".join(cmd))
    result = subprocess.run(cmd, check=True)
    return result

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = []
    for cmd in commands:
        futures.append(executor.submit(run_command, cmd))
        time.sleep(0.5) 

    for future in as_completed(futures):
        try:
            future.result()
        except subprocess.CalledProcessError as e:
            print(f"[Error] Command failed: {e}")
