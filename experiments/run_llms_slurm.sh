#!/bin/bash

module purge
module load pytorch-gpu/py3/2.7.0

python run_llms_slurm.py