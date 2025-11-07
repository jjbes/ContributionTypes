import yaml
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

MAX_WORKERS = 5 #Number of parallel scripts to run
NB_SEEDS = 5 # Number of model seeds to run

#Building script commands
commands = []

for seed in range(NB_SEEDS):
    cmd = [
        "python", "utils/predict_baseline.py",
        "--dataset", "taln-ls2n/ARRContributions",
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
