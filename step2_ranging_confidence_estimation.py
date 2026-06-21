"""
This script evaluates the ranging quality for each anchor node.
The predicted absolute error is mapped to a 0-1 confidence interval,
where a smaller error corresponds to a higher confidence score.
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# ==========================================
# Section 1: Hyperparameters and Configuration
# ==========================================
BASE_DIR = "."
IN_DIR = os.path.join(BASE_DIR, "ranging_dataset")
OUT_DIR = os.path.join(BASE_DIR, "eval_dataset")
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 512
EPOCHS = 80
LR = 1e-2
WEIGHT_DECAY = 0
HIDDEN_DIM = 160

# ==========================================
# Section 2: Data Management
# ==========================================
class RangingErrorDataset(Dataset):
    def __init__(self, file_paths):
        d_est_list, d_true_list = [], []
        env_feat_list, bert_score_list = [], []

        print(f"[Data I/O] Loading {len(file_paths)} ranging data slices...")
        for p in sorted(file_paths):
            data = torch.load(p, map_location='cpu')
            d_est_list.append(data['d_est'])
            d_true_list.append(data['d_true'])
            env_feat_list.append(data['env_feat'])
            bert_score_list.append(data['bert_score'])

        self.d_est = torch.cat(d_est_list, dim=0)
        self.d_true = torch.cat(d_true_list, dim=0)
        self.env_feat = torch.cat(env_feat_list, dim=0)
        self.bert_score = torch.cat(bert_score_list, dim=0)

        N = self.d_est.size(0)

        # Vectorized construction for efficiency
        d_e = self.d_est.unsqueeze(-1)
        bs = self.bert_score.unsqueeze(-1).unsqueeze(-1).expand(N, 8, 1)
        ef = self.env_feat.unsqueeze(1).expand(N, 8, 192)

        # Node Feature Matrix: [N, 8, 194] (d_e + bs + ef)
        self.node_feats = torch.cat([d_e, bs, ef], dim=-1)
        # Target Absolute Error: [N, 8]
        self.target_errors = torch.abs(self.d_true - self.d_est)

        print(f"[Data I/O] Ready. Total samples: {N}")

    def __len__(self):
        return self.node_feats.size(0)

    def __getitem__(self, idx):
        return self.node_feats[idx], self.target_errors[idx]

# ==========================================
# Section 3: Network Architecture
# ==========================================
class ConfidenceEstimator(nn.Module):
    """
    Predicts absolute ranging error for each node using topological context.
    """
    def __init__(self, in_channels=194, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.fc_in = nn.Linear(in_channels, hidden_dim)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.05)

    def forward(self, x):
        B = x.size(0)
        x = self.norm(x)
        x = F.relu(self.fc_in(x))

        x_flat = x.view(B, 8, -1)
        pred_error = self.regressor(x_flat).squeeze(-1)
        
        # Scaling to typical error range
        return pred_error * 0.1

# ==========================================
# Section 4: Training and Export
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    pth_files = sorted(glob.glob(os.path.join(IN_DIR, "Ranging_*.pth")))
    if not pth_files:
        print(f"[Error] No data files found in: {IN_DIR}")
        return

    full_dataset = RangingErrorDataset(pth_files)
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_ds, test_ds = random_split(full_dataset, [train_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    model = ConfidenceEstimator().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    print("-" * 60)
    print(f"[Phase 1] Training Confidence Estimator...")
    print("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for feats, target in train_loader:
            feats, target = feats.to(device, non_blocking=True), target.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(feats)
            loss = criterion(preds, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch [{epoch:02d}/{EPOCHS}] Loss: {total_loss / len(train_loader):.6f}")

    print("\n[Phase 2] Exporting Scored Datasets...")
    model.eval()
    all_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)
    all_err_preds = []
    with torch.no_grad():
        for feats, _ in all_loader:
            feats = feats.to(device)
            preds = model(feats)
            all_err_preds.append(preds.cpu())

    all_err_preds = torch.cat(all_err_preds, dim=0)
    
    # [Logic Update] Convert absolute error to 0-1 ranging score
    # Lower error results in higher score (Confidence)
    min_err = all_err_preds.min()
    max_err = all_err_preds.max()
    all_ranging_scores = 1.0 - (all_err_preds - min_err) / (max_err - min_err + 1e-8)

    total_samples = 0
    for p in sorted(pth_files):
        data = torch.load(p, map_location='cpu')
        n = data['d_est'].size(0)

        score_p = all_ranging_scores[total_samples: total_samples + n]
        total_samples += n

        save_dict = data
        save_dict['ranging_score'] = score_p # [N, 8] Normalized score (0-1)

        base_name = os.path.basename(p)
        out_path = os.path.join(OUT_DIR, f"Eval_{base_name}")
        torch.save(save_dict, out_path)
        print(f"  -> Exported: {out_path}")

    print("-" * 60)
    print("[Complete] Step 2 Processing finished.")
    print("-" * 60)

if __name__ == "__main__":
    main()
