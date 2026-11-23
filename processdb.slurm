#!/bin/bash
#SBATCH --job-name=processdatabase
#SBATCH --array=999
#SBATCH --time=24:00:00               # Max runtime (HH:MM:SS) - adjust if Minion takes longer
#SBATCH --mem=32G                       # RAM per job
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%a.out      
#SBATCH --error=logs/%a.err       

# Create a logs directory if it doesn't exist so your folder doesn't get messy
mkdir -p logs

source .venv/bin/activate

python -m utils.preprocess_database
