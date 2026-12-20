import torch_geometric as pyg
from torch_geometric.nn import PNAConv 
from models.model import AffinityLock
import os 
import torch
from torch_geometric.loader import DataLoader
from pathlib import Path
from torch.utils.data import Dataset
import argparse
import math
import time

class IndividualPTDataset(Dataset):
    def __init__(self, ligand_3d, protein_3d, folder_path="database/seperated/test/"):
        super().__init__()
        self.folder = Path(folder_path)
        self.file_paths = sorted(list(self.folder.glob("*.pt")))
        self.ligand_3d = ligand_3d
        self.protein_3d = protein_3d
        
        if len(self.file_paths) == 0:
            raise FileNotFoundError(f"No .pt files found in {self.folder.resolve()}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        obj = torch.load(self.file_paths[idx], weights_only=False)
        return obj

def test(model, lig3d, prot3d):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss = torch.nn.MSELoss()
    mae_loss = torch.nn.L1Loss()

    dataset = IndividualPTDataset(
    ligand_3d=lig3d,
    protein_3d=prot3d,
    folder_path="database/seperated/test"
    )
    print(f"Found {len(dataset)} preprocessed .pt files.")

    train_loader = DataLoader(
        dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=4,         
        persistent_workers=True
    )

    model.eval()

    t0 = time.perf_counter()
    with torch.no_grad():
        total_loss = 0.0
        total_mae = 0.0

        for step, batch in enumerate(train_loader):
            ligand_b = batch['ligand'].to(device)
            protein_b = batch['protein'].to(device)
            y = batch['affinity'].to(device)

            outputs = model(ligand_b, protein_b)

            loss_ = loss(outputs, y.squeeze(-1))
            total_loss += loss_.item()
            total_mae += mae_loss(outputs, y.squeeze(-1)).item()

    avg_loss = total_loss / len(train_loader)
    total_time = time.perf_counter() - t0
    runtime_smol = total_time/len(dataset)
    avg_mae = total_mae / len(train_loader)

    print(f"--- Avg MSE Loss: {avg_loss:.4f} ---")
    print(f"--- Avg RMSE Loss: {math.sqrt(avg_loss):.4f} ---")
    print(f"--- Avg MAE Loss: {avg_mae:.4f} ---")
    print(f"--- Runtime s/mol: {runtime_smol} ---")
    return 


# if __name__ == "__main__":
#     test()
