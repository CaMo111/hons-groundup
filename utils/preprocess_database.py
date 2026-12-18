from collections import defaultdict
import mdtraj as md
import numpy as np
import ipdb
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig
import torch
import torch_geometric as pyg
import os 
from pathlib import Path
from torch_geometric.loader import DataLoader

from utils.process_ligand import processLigand
from utils.process_protein import processProtein
from utils.affinity_dict import affinitydict

import csv 
import re 

import argparse
from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer

ESMMODEL = "weights/ESMC-600M"

def pdb2smiles():
    pdb2smile="database/LP_PDBBind.csv"
    pdb2smiledict = {}
    with open(pdb2smile, "r") as f:
        reader = csv.DictReader(f)
        id_col = reader.fieldnames[0]
        for row in reader:
            pdb_id = row[id_col].strip().lower()
            smiles = row["smiles"].strip()
            pdb2smiledict[pdb_id] = smiles    
    return pdb2smiledict 

def load_id_set(filepath):
    """Reads a newline-delimited list of PDB IDs into a stripped set."""
    with open(filepath, "r") as f:
        return {line.strip() for line in f if line.strip()}

def preprocess_database(dict_, database_dir, save_path, esm_model, esm_tokenizer, replace=False):
    # create a global .pt dataset that runs features for all 
    # only preprocess all features if not globally done alr
    # then can use dataloader 

    # Utilise save keyword to recalculate features
    testDict = load_id_set('./database/test.txt')                
    validateDict = load_id_set('./database/valid.txt')
    smile_dict = pdb2smiles()

    aff_dict = dict_
    base_path = Path(database_dir)

    for year_dir in base_path.iterdir():
        for pdb_dir in year_dir.iterdir():

            pdb_id = pdb_dir.name
            protein_file = pdb_dir / f"{pdb_id}_protein.pdb"
            #ligand_file = pdb_dir / f"{pdb_id}_ligand.mol2"
            ligand_file = pdb_dir / f"{pdb_id}_ligand.mol2"
            smilestr = smile_dict[pdb_id]

            print("processing", pdb_id)

            if pdb_id in testDict:
                _save = save_path + f"test/{pdb_id}.pt"
            elif pdb_id in validateDict:
                _save = save_path + f"validate/{pdb_id}.pt"
            else:         
                _save = save_path + f"train/{pdb_id}.pt"

            if replace == False and os.path.exists(_save) and os.path.getsize(_save) > 0:
                print('file already exists and replace is toggled off')
                continue
            
            try:
                l = processLigand(smilestr, ligand_file) #pass smile into ligand processing instead of mol2 file 
                p = processProtein(esm_model, esm_tokenizer, protein_file)
                target = torch.tensor([aff_dict[pdb_id]], dtype=torch.float)
                obj = {
                    'ligand': l.graph,
                    'protein': p.graph,
                    'affinity': target,
                    'smile': smilestr,
                    'pdb_id': pdb_id
                }

                torch.save(obj, _save)         

            except Exception as e:
                print(f"failed to process {pdb_id}: {e}")

    print(f"successfully processed protein-ligand pairs")

if __name__ == "__main__":
    # RUN USING THIS COMMAND: uv run -m utils.preprocess_database
    parser = argparse.ArgumentParser()
    parser.add_argument("--esm_model", action="store_true", default=ESMMODEL)
    args = parser.parse_args()
    print('ARGS:', args)
    print(f"ESM MODEL {args.esm_model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    esm_model = EsmcForMaskedLM.from_pretrained(args.esm_model, device=device).eval()
    esm_model = esm_model.to(device).eval()
    esm_tokenizer = EsmcTokenizer()

    print("device", esm_model.device)
    print('esm=', esm_model)

    # CHANGE REPLACE IF CHANGING THE FEATURES!!!
    preprocess_database(affinitydict(), './database/P-L/', './database/seperated/', esm_model, esm_tokenizer, replace=False)