#!/bin/bash
#SBATCH --job-name=processdb
#SBATCH --time=12:00:00               # Max runtime (HH:MM:SS) - adjust if Minion takes longer
#SBATCH --mem=32G                       # RAM per job
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out      
#SBATCH --error=logs/%x_%j.err 

# Create a logs directory if it doesn't exist so your folder doesn't get messy
mkdir -p logs
source .venv/bin/activate

# only uncomment if need to fully replace features but i think there is a better way of doing this in the python script
#rm -rf database/seperated/test/*
#rm -rf database/seperated/train/*
#rm -rf database/seperated/validate/*

python -m utils.preprocess_database
