"""
======================================================================================
This script performs self-supervised pre-training to evaluate signal quality
based on reconstruction uncertainty.
"""

import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==========================================
# Section 1: Hyperparameters and Configuration
# ==========================================
BASE_DIR  = "." 
PTH_DIR   = os.path.join(BASE_DIR, "merged_dataset")
OUT_DIR   = os.path.join(BASE_DIR, "scored_dataset")
os.makedirs(OUT_DIR, exist_ok=True)

SEQ_LEN     = 1000
PATCH_SIZE  = 20
NUM_PATCHES = SEQ_LEN // PATCH_SIZE
MASK_RATIO  = 0.40

BATCH_SIZE   = 128
EPOCHS       = 150
LR           = 8e-4
WEIGHT_DECAY = 1e-4
HIDDEN_DIM   = 96

# ==========================================
# Section 2: Data Management
# ==========================================
class SignalDataset(Dataset):
    def __init__(self, file_paths):
        self.raw_signals, self.d_trues, self.pos_trues, self.file_ids = [], [], [], []
        print(f"[Data I/O] Loading {len(file_paths)} data files...")
        for fid, p in enumerate(sorted(file_paths)):
            data = torch.load(p, map_location='cpu')
            n = data['raw_signal'].size(0)
            self.raw_signals.append(data['raw_signal'])
            self.d_trues.append(data['d_true'])
            self.pos_trues.append(data['pos_true'])
            self.file_ids.extend([(fid, p)] * n)

        self.raw_signals = torch.cat(self.raw_signals, dim=0)
        self.d_trues     = torch.cat(self.d_trues, dim=0)
        self.pos_trues   = torch.cat(self.pos_trues, dim=0)
        print(f"[Data I/O] Finished loading. Total samples: {self.raw_signals.size(0)}")

    def __len__(self): 
        return self.raw_signals.size(0)
    
    def __getitem__(self, idx): 
        return self.raw_signals[idx], self.d_trues[idx], self.pos_trues[idx], idx

# ==========================================
# Section 3: Self-supervised Mask Generation
# ==========================================
def create_patch_mask(batch_size, num_patches, mask_ratio):
    num_mask = int(num_patches * mask_ratio)
    mask = torch.zeros(batch_size, num_patches, dtype=torch.bool)
    for b in range(batch_size):
        indices = torch.randperm(num_patches)[:num_mask]
        mask[b, indices] = True
    return mask

# ==========================================
# Section 4: Architecture
# ==========================================
class LiteSigNet(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=HIDDEN_DIM, patch_size=PATCH_SIZE):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim

        self.patch_embed = nn.Conv1d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.mask_token = nn.Parameter(torch.randn(1, hidden_dim, 1) * 0.02)

        self.rnn_encoder = nn.RNN(input_size=hidden_dim,
                                  hidden_size=hidden_dim,
                                  num_layers=2,
                                  batch_first=True,
                                  bidirectional=True,
                                  nonlinearity='tanh')

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.head_mu     = nn.Linear(hidden_dim * 2, patch_size)
        self.head_logvar = nn.Linear(hidden_dim * 2, patch_size)

    def forward(self, x, patch_mask):
        B = x.size(0)
        x = x.unsqueeze(1)
        tokens = self.patch_embed(x)
        mask_tokens = self.mask_token.expand(B, -1, tokens.size(-1))
        mask_expanded = patch_mask.unsqueeze(1).expand(-1, self.hidden_dim, -1)
        tokens = torch.where(mask_expanded, mask_tokens, tokens)

        tokens_seq = tokens.transpose(1, 2)
        encoded_seq, _ = self.rnn_encoder(tokens_seq)

        attn_weights = F.softmax(self.attention(encoded_seq), dim=1)
        env_feat = torch.sum(encoded_seq * attn_weights, dim=1)
        env_feat = F.normalize(env_feat, dim=-1)

        mu     = self.head_mu(encoded_seq).reshape(B, -1)
        logvar = self.head_logvar(encoded_seq).reshape(B, -1)
        return mu, logvar, env_feat

# ==========================================
# Section 5: Loss Function
# ==========================================
def gaussian_nll_loss(mu, logvar, target, patch_mask):
    seq_mask = patch_mask.unsqueeze(-1).expand(-1, -1, PATCH_SIZE).reshape(-1, SEQ_LEN).float()
    var = torch.exp(logvar).clamp(min=1e-6)
    nll = 0.5 * (logvar + (target - mu) ** 2 / var)
    return (nll * seq_mask).sum() / (seq_mask.sum() + 1e-8)

# ==========================================
# Section 7: Main Execution
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pth_files = sorted(glob.glob(os.path.join(PTH_DIR, "*.pth")))
    if not pth_files: 
        return print(f"[Error] Data not found in: {PTH_DIR}")

    dataset = SignalDataset(pth_files)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    model = LiteSigNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print("-" * 60)
    print(f"[Step 1] Training LiteSigNet (Params: {sum(p.numel() for p in model.parameters()):,})")
    print("-" * 60)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for raw_s, _, _, _ in dataloader:
            raw_s = raw_s.to(device)
            x_norm = (raw_s - raw_s.mean(dim=1, keepdim=True)) / (raw_s.std(dim=1, keepdim=True) + 1e-8)
            mask = create_patch_mask(raw_s.size(0), NUM_PATCHES, MASK_RATIO).to(device)
            mu, logvar, _ = model(x_norm, mask)
            loss = gaussian_nll_loss(mu, logvar, x_norm, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{EPOCHS}] Loss: {total_loss/len(dataloader):.4f}")

    print("\n[Step 2] Evaluating signal quality scores...")
    model.eval()
    score_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    all_nlls, all_env_feats = [], []
    with torch.no_grad():
        for raw_s, _, _, _ in score_loader:
            raw_s = raw_s.to(device)
            B = raw_s.size(0)
            x_norm = (raw_s - raw_s.mean(dim=1, keepdim=True)) / (raw_s.std(dim=1, keepdim=True) + 1e-8)
            m_nll, m_feat = 0, 0
            for _ in range(3):
                mask = create_patch_mask(B, NUM_PATCHES, MASK_RATIO).to(device)
                mu, logvar, env_feat = model(x_norm, mask)
                var = torch.exp(logvar).clamp(min=1e-6)
                seq_mask = mask.unsqueeze(-1).expand(-1, -1, PATCH_SIZE).reshape(-1, SEQ_LEN).float()
                nll = (((mu - x_norm)**2 / var + logvar) * seq_mask).sum(dim=1) / (seq_mask.sum(dim=1) + 1e-8)
                m_nll += nll
                m_feat += env_feat
            all_nlls.append((m_nll/3).cpu())
            all_env_feats.append(F.normalize(m_feat/3, dim=-1).cpu())

    all_nlls = torch.cat(all_nlls, dim=0)
    all_env_feats = torch.cat(all_env_feats, dim=0)
    u_score = -all_nlls
    final_score = (u_score - u_score.min()) / (u_score.max() - u_score.min() + 1e-8)

    print("\n[Step 3] Saving processed dataset...")
    os.makedirs(OUT_DIR, exist_ok=True)
    
    file_groups = {}
    for i in range(len(dataset)):
        fpath = dataset.file_ids[i][1]
        if fpath not in file_groups: 
            file_groups[fpath] = []
        file_groups[fpath].append(i)

    for fpath, indices in file_groups.items():
        idx_ts = torch.tensor(indices)
        torch.save({
            'raw_signal': dataset.raw_signals[idx_ts],
            'd_true': dataset.d_trues[idx_ts],
            'pos_true': dataset.pos_trues[idx_ts],
            'bert_score': final_score[idx_ts],
            'env_feat': all_env_feats[idx_ts],
            'reconstruction_error': all_nlls[idx_ts]
        }, os.path.join(OUT_DIR, f"Scored_{os.path.basename(fpath)}"))

    print("\n[Complete] Step 1 Processing finished.")

if __name__ == "__main__":
    main()
