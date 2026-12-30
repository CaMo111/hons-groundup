import torch_geometric as pyg
from torch_geometric.nn import PNAConv 
from models.model import AffinityLock
from utils.affinity_dict import affinitydict
from utils.test_model import test
import os 
import torch
from torch_geometric.loader import DataLoader
from pathlib import Path
from torch.utils.data import Dataset
import argparse

# LIGAND/PROTEIN_3D: FALSE IF ONLY SCALAR, TRUE IF UTILISING 3D FEATURES
NUMEPOCHS = 300
BATCH_SIZE = 32
LIGAND_3D = False # 
PROTEIN_3D = True  #

#ESM FUSION PARAMS
ESM_MODEL = "ESMC-600M"
ESM_HDIM = 64
ESM_SCALAR_HDIM = 64
ESM_OUTPUT_DIM = 64

class IndividualPTDataset(Dataset):
    def __init__(self, ligand_3d, protein_3d, folder_path="./database/sample/test/"):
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ligand_3d", action="store_true", default=LIGAND_3D)
    parser.add_argument("--protein_3d", action="store_true", default=PROTEIN_3D)
    parser.add_argument("--num_epochs", type=int, action="store", default=NUMEPOCHS)
    parser.add_argument("--esm_model", action="store", default=ESM_MODEL)

    parser.add_argument("--esm_hdim", type=int, action="store", default=ESM_HDIM)
    parser.add_argument("--esm_scalar_hdim", type=int, action="store", default=ESM_SCALAR_HDIM)
    parser.add_argument("--esm_output_dim", type=int, action="store", default=ESM_OUTPUT_DIM)
    args = parser.parse_args()

    print('ARGS:', args)
    print(f"Config -> LIGAND_3D: {args.ligand_3d} | PROTEIN_3D: {args.protein_3d} | NUMBER OF EPOCHS: {args.num_epochs} | ESM MODEL: {args.esm_model}")
    #these take protein_pdb and ligand_pdb strings pointing to the relative .pdb file
    #preprocess this over the entire database and use torch.save 
    # https://github.com/pyg-team/pytorch_geometric/blob/master/examples/graph_gps.py
    dict_ = affinitydict()
    
    # TRAINING 
    dataset = IndividualPTDataset(
    ligand_3d=args.ligand_3d,
    protein_3d=args.protein_3d,
    folder_path="database/seperated/train/"
    )
    print(f"Found {len(dataset)} preprocessed .pt files.")

    train_loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4,         
        persistent_workers=True
    )

    # VALIDATION
    validation_dataset = IndividualPTDataset(
    ligand_3d=args.ligand_3d,
    protein_3d=args.protein_3d,
    folder_path="database/seperated/validate/"
    )

    print(f"Found {len(validation_dataset)} preprocessed (validation) .pt files.")

    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=4,         
        persistent_workers=True
    )


    lig = dataset[0]['ligand']
    ligand_dim = (lig.x.shape[1], lig.x_vec) if args.ligand_3d else (lig.x.shape[1], 0)

    prot = dataset[0]['protein']
    protein_dim = (prot.x.shape[1], prot.x_vec.shape[1]) if args.protein_3d else (prot.x.shape[1], 0)

    # only need edge dims for GVP conv in protein
    if args.protein_3d:
        protein_edge_dim = (prot.edge_attr.shape[1], prot.edge_vec.shape[1])
    else:
        protein_edge_dim = None


    if args.esm_model:
        esm_dim = prot.x_esm.shape[1]
    else:
        esm_dim = None

    esm_hdims = (args.esm_hdim, args.esm_scalar_hdim, args.esm_output_dim)
    print("ESM H DIMS = ", esm_hdims)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = AffinityLock(ligand_dim, protein_dim, protein_edge_dim, esm_dim, esm_hdims, ligand_3d=args.ligand_3d, protein_3d=args.protein_3d).to(device)
    loss = torch.nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    num_epochs = args.num_epochs

    os.makedirs("./models", exist_ok=True)
    save_path = f"./models/weights_{'prot3d' if args.protein_3d else 'prot2d'}_{'mol3d' if args.ligand_3d else 'mol2d'}_{args.esm_model}_{args.esm_hdim}.pt"
    patience = 20
    optimalval_loss = float('inf') 
    epochs_noimprovement = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        # TRAIN LOOP
        for step, batch in enumerate(train_loader):
            ligand_b = batch['ligand'].to(device)
            protein_b = batch['protein'].to(device)
            y = batch['affinity'].to(device)

            optimiser.zero_grad()

            pred = model.forward(ligand_b, protein_b)
            loss_ = loss(pred, y.squeeze(-1))
            loss_.backward()
            optimiser.step()

            total_loss += loss_.item()

            if (step + 1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] | Step [{step+1}/{len(train_loader)}] | Loss: {loss_.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"--- Epoch [{epoch+1}/{num_epochs}] Complete | Avg Loss: {avg_loss:.4f} ---")

        # VALIDATE LOOP
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for batch in validation_loader:
                ligand_b = batch['ligand'].to(device)
                protein_b = batch['protein'].to(device)
                y = batch['affinity'].to(device)
                pred = model.forward(ligand_b, protein_b)
                loss_ = loss(pred, y.squeeze(-1))

                validation_loss += loss_.item()

        avg_val_loss = validation_loss / len(validation_loader)

        #print(f"--- Epoch [{epoch+1}/{num_epochs}] VALIDATION Complete | Avg Loss: {avg_val_loss:.4f} ---")
        if avg_val_loss < optimalval_loss:
            print(f"--- VALIDATION Epoch [{epoch+1}/{num_epochs}], NEW BEST LOSS ACHIEVED, MODEL SAVED | Validation Loss: {avg_val_loss:.4f} --- \n")
            optimalval_loss = avg_val_loss
            epochs_noimprovement = 0 
            torch.save(model.state_dict(), save_path)
        else:
            # check if exceeded validation max steps
            epochs_noimprovement += 1 
            print(f"--- VALIDATION Epoch [{epoch+1}/{num_epochs}], SKIPPING, LOSS (Validation Loss: {avg_val_loss:.4f} , Best validation loss: {optimalval_loss:.4f} ) HAS NOT IMPROVED {epochs_noimprovement} / {patience} --- \n")
            if epochs_noimprovement >= patience:
                print(f"--- {epochs_noimprovement} / {patience}, STOPPING PREEMPTIVELY")
                break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    test(model, args.ligand_3d, args.protein_3d)
    return

if __name__ == "__main__":
    main()
