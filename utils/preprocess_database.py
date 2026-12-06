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

        # lines = f.readlines()
        # pdb2smiledict = {}
        # for line in lines:
        #     parts= line.rstrip("\n").split(",")
        #     #print(parts)
        #     pdb2smiledict[parts[0]] = parts[2]
    
    return pdb2smiledict 
            

    # hetpath="database/INDEX_general_PL.2020R1.lst"
    # smilepath="database/Components-smiles-stereo-oe.smi"
    

    # #build het2smile dict
    # with open(smilepath, "r") as s:
    #     liness_ = s.readlines()
    #     het2smile={}
    #     for sline in liness_:
    #         parts= sline.rstrip("\n").split("\t")
    #         smile, het = parts[0].strip(), parts[1].strip()
    #         het2smile[het] = smile
        

    # with open(hetpath, "r") as f:
    #     lines= f.readlines()
    #     for line in lines:
    #         match = re.search(r"\(([^)]+)\)", line)
    #         if match:
    #             #19007 of these 
    #             #print(match.group(1))
    #             #one of 2500~ pdb values that cannot translate straight to smile 
    #             try:
    #                 het=match.group(1)
    #                 smile = het2smile[het]
    #             except:
    #                 #use LP-PDBBind as backup instead
    #                 print(match.group(1), 'failed', line)
    # print(count)

            

def load_id_set(filepath):
    """Reads a newline-delimited list of PDB IDs into a stripped set."""
    with open(filepath, "r") as f:
        return {line.strip() for line in f if line.strip()}

def preprocess_database(dict_, database_dir, save_path, save=False):
    # create a global .pt dataset that runs features for all 
    # only preprocess all features if not globally done alr
    # then can use dataloader 
    # if not os.path.exists(save_path):
    #     print('save path does not exist' )
    # else:
    #     print('save path does exist: ', save_path)

    # if not os.path.exists(save_path):
    # Utilise save keyword to recalculate features
    if save:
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



                print(pdb_id, protein_file, ligand_file)
                
                try:
                    l = processLigand(smilestr) #pass smile into ligand processing instead of mol2 file 
                    p = processProtein(protein_file)
                    target = torch.tensor([aff_dict[pdb_id]], dtype=torch.float)
                    obj = {
                        'ligand': l.graph,
                        'protein': p.graph,
                        'affinity': target,
                        'smile': smilestr,
                        'pdb_id': pdb_id
                    }

                    
                    if pdb_id in testDict:
                        _save = save_path + f"test/{pdb_id}.pt"
                    elif pdb_id in validateDict:
                        _save = save_path + f"validate/{pdb_id}.pt"
                    else:         
                        _save = save_path + f"train/{pdb_id}.pt"
                    torch.save(obj, _save)         

                except Exception as e:
                    print(f"failed to process {pdb_id}: {e}")


        print(f"successfully processed protein-ligand pairs")

if __name__ == "__main__":
    # RUN USING THIS COMMAND: python -m utils.preprocess_database
    # pdb2smiles()
    preprocess_database(affinitydict(), './database/P-L/', './database/seperated/', save=True)
