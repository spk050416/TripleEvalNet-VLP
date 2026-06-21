"""
This script performs weighted least squares localization using 
Dynamic Reference Selection and estimates the reliability of the 
localization results through error ellipses.
"""

import os
import glob
import torch
import numpy as np
import scipy.stats
from torch.utils.data import Dataset, DataLoader

# ==========================================
# Section 1: Configuration and Hyperparameters
# ==========================================
BASE_DIR = "."
IN_DIR = os.path.join(BASE_DIR, "eval_dataset")
OUT_DIR = os.path.join(BASE_DIR, "result")
os.makedirs(OUT_DIR, exist_ok=True)

# Anchor coordinates (3D)
ANCHOR_COORDS = torch.tensor([
    [-1.2240, 2.0940, 2.7550], [2.9940, 2.0680, 2.7490],
    [-0.4430, 4.8880, 2.7500], [1.9780, 4.9200, 2.7560],
    [-0.8260, 6.7660, 2.7580], [3.0200, 6.8360, 2.7560],
    [0.7460, 3.2190, 2.7490], [0.7700, 6.1130, 2.7490]
], dtype=torch.float32)

# Assumed receiver height
RX_HEIGHT = 0.485

# ==========================================
# Section 2: Data Management
# ==========================================
class LocalizationDataset(Dataset):
    def __init__(self, file_paths):
        self.d_est, self.ranging_score = [], []
        self.d_true, self.pos_true = [], []

        print(f"[Data I/O] Loading {len(file_paths)} evaluation slices...")
        for p in sorted(file_paths):
            data = torch.load(p, map_location='cpu')
            self.d_est.append(data['d_est'])
            # Transforming score back to error scale for weighting logic
            # Score 1.0 -> High reliability (low sigma)
            # Score 0.0 -> Low reliability (high sigma)
            self.ranging_score.append(data['ranging_score'])
            self.pos_true.append(data['pos_true'])

        self.d_est = torch.cat(self.d_est, dim=0)
        self.ranging_score = torch.cat(self.ranging_score, dim=0)
        self.pos_true = torch.cat(self.pos_true, dim=0)

    def __len__(self):
        return self.d_est.size(0)

    def __getitem__(self, idx):
        return self.d_est[idx], self.ranging_score[idx], self.pos_true[idx]

# ==========================================
# Section 3: Core Algorithm - Dynamic WLS
# ==========================================
def solve_weighted_localization(d_est, ranging_score, coords, rx_h):
    """
    Computes position and reliability (covariance) using Weighted Least Squares 
    guided by dynamic reference selection.
    """
    B = d_est.size(0)
    device = d_est.device
    
    # Standard deviation estimation from scores (empirical mapping for weighting)
    # Lower score -> Higher sigma (uncertainty)
    sigma_est = 1.0 - ranging_score + 0.05 

    # Dynamic Reference Selection: Sort by reliability (highest score first)
    sorted_indices = torch.argsort(ranging_score, dim=1, descending=True)

    d_est_sorted = torch.gather(d_est, 1, sorted_indices)
    sigma_sorted = torch.gather(sigma_est, 1, sorted_indices)

    coords_expanded = coords.unsqueeze(0).expand(B, -1, -1).to(device)
    sorted_indices_3d = sorted_indices.unsqueeze(-1).expand(-1, -1, 3)
    coords_sorted = torch.gather(coords_expanded, 1, sorted_indices_3d)

    # 2D Projection: d_2d^2 = d_3d^2 - delta_z^2
    dz = coords_sorted[:, :, 2] - rx_h
    d2d_sq = (d_est_sorted ** 2 - dz ** 2).clamp(min=0.01)

    # Linear system construction relative to the most reliable anchor
    x1, y1 = coords_sorted[:, 0, 0], coords_sorted[:, 0, 1]
    d1_sq = d2d_sq[:, 0]

    A, b, weights = [], [], []
    for i in range(1, 8):
        xi, yi = coords_sorted[:, i, 0], coords_sorted[:, i, 1]
        di_sq = d2d_sq[:, i]

        A.append(torch.stack([2 * (xi - x1), 2 * (yi - y1)], dim=-1))
        b.append(xi ** 2 + yi ** 2 - x1 ** 2 - y1 ** 2 - (di_sq - d1_sq))

        # Variance propagation for weights
        var_i = (2 * d_est_sorted[:, i] * sigma_sorted[:, i]) ** 2 + \
                (2 * d_est_sorted[:, 0] * sigma_sorted[:, 0]) ** 2
        weights.append(1.0 / (var_i + 1e-6))

    A = torch.stack(A, dim=1)  # [B, 7, 2]
    b = torch.stack(b, dim=1).unsqueeze(-1)  # [B, 7, 1]
    W = torch.diag_embed(torch.stack(weights, dim=1))

    try:
        AtW = torch.bmm(A.transpose(1, 2), W)
        AtWA = torch.bmm(AtW, A)
        AtWB = torch.bmm(AtW, b)
        pos_mu = torch.linalg.solve(AtWA, AtWB).squeeze(-1)

        # Posterior uncertainty scaling
        v = torch.bmm(A, pos_mu.unsqueeze(-1)) - b
        vtWv = torch.bmm(torch.bmm(v.transpose(1, 2), W), v).squeeze(-1).squeeze(-1)
        sigma0_sq = (vtWv / 5.0).clamp(min=1.0)
        cov_matrix = torch.inverse(AtWA) * sigma0_sq.view(B, 1, 1) * 2.2
    except RuntimeError:
        pos_mu = torch.linalg.lstsq(A, b).solution.squeeze(-1)
        cov_matrix = torch.eye(2, device=device).unsqueeze(0).expand(B, -1, -1) * 0.1

    return pos_mu, cov_matrix

# ==========================================
# Section 4: Main Evaluation
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pth_files = sorted(glob.glob(os.path.join(IN_DIR, "Eval_*.pth")))
    if not pth_files:
        print("[Error] No evaluation data found.")
        return

    dataset = LocalizationDataset(pth_files)
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)

    print("-" * 60)
    print(f"[Step 3] Executing Localization and Reliability Analysis")
    print("-" * 60)

    errors, hits, total = [], 0, 0
    CHI2_95 = scipy.stats.chi2.ppf(0.95, df=2)

    with torch.no_grad():
        for d_est, score_est, pos_true in loader:
            d_est, score_est, pos_true = d_est.to(device), score_est.to(device), pos_true.to(device)

            pos_pred, cov_mats = solve_weighted_localization(d_est, score_est, ANCHOR_COORDS, RX_HEIGHT)

            # Accuracy Metrics
            err = torch.norm(pos_pred - pos_true[:, :2], dim=1)
            errors.extend(err.cpu().numpy())

            # Reliability (Confidence Interval) Metrics
            diff = (pos_true[:, :2] - pos_pred).unsqueeze(-1)
            try:
                prec = torch.inverse(cov_mats)
                mahal_sq = torch.bmm(torch.bmm(diff.transpose(1, 2), prec), diff).squeeze()
                hits += (mahal_sq <= CHI2_95).sum().item()
            except RuntimeError:
                pass
            total += d_est.size(0)

    print(f"\nFinal Performance Metrics:")
    print(f"  - Average Localization Error (MAE): {np.mean(errors):.4f} m")
    print(f"  - Confidence Interval Hit Rate (95%): {hits/total*100:.2f}%")
    print("-" * 60)

if __name__ == "__main__":
    main()
