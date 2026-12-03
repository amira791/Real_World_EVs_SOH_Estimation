# ============================================================
# train.py (Fixed NaN & Scaling)
# ============================================================
import os
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from mv_transsoh import MVTransSOH, mv_transsoh_loss

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
PARQUET_PATH = r"C:\Users\admin\Desktop\DR2\16 Contributions\Contr05\real-dataset\dataset_300_combined_with_missing.parquet"
BATCH_SIZE = 32        
MAX_SEQ_LEN = 64       
EPOCHS = 20
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# 1. Dataset & DataLoader
# ------------------------------------------------------------
def parse_seq(s, expected_len):
    if pd.isna(s): return np.zeros(expected_len, dtype=np.float32)
    vals = [float(x) for x in str(s).split(',') if x.strip() != '']
    if len(vals) < expected_len:
        vals = vals + [0.0] * (expected_len - len(vals))
    return np.array(vals[:expected_len], dtype=np.float32)

class BatterySequenceDataset(Dataset):
    def __init__(self, df, max_seq_len=64, scaler=None):
        self.samples = []
        self.max_seq_len = max_seq_len
        
        grouped = df.groupby('vin')
        
        for vin, group in grouped:
            group = group.sort_values('start_time_s').reset_index(drop=True)
            n_eps = len(group)
            
            v_curves_list = []
            cells_list = []
            scalars_list = []
            soh_list = []
            
            # First pass: collect raw scalars to fit the scaler
            raw_scalars = group[['avg_current_a', 'max_current_a', 'duration_s', 'max_temp_c', 'min_temp_c']].values
            
            for i, row in group.iterrows():
                curr = parse_seq(row['seq_current_a'], 50)
                temp = parse_seq(row['seq_temp_c'], 50)
                
                q_cum = np.cumsum(np.abs(curr))
                q_norm = q_cum / (q_cum[-1] + 1e-8) if q_cum[-1] > 0 else np.zeros(50)
                v_shape = np.linspace(0, 1, 50)
                mask = np.ones(50)
                v_curves = np.stack([curr, temp, q_norm, v_shape, mask], axis=0)
                
                cells = parse_seq(row['cell_voltages_mid'], 96)
                scalars = np.array([
                    row['avg_current_a'], row['max_current_a'], row['duration_s'],
                    row['max_temp_c'], row['min_temp_c']
                ], dtype=np.float32)
                
                v_curves_list.append(v_curves)
                cells_list.append(cells)
                scalars_list.append(scalars)
                soh_list.append(row['SOH_pct'] / 100.0)
            
            # Scale scalars if a scaler is provided
            if scaler is not None:
                scalars_list = [scaler.transform(s.reshape(1, -1))[0] for s in scalars_list]
            
            # Sliding windows
            if n_eps <= max_seq_len:
                pad_len = max_seq_len - n_eps
                v_curves_list += [np.zeros((5, 50))] * pad_len
                cells_list += [np.zeros(96)] * pad_len
                scalars_list += [np.zeros(5)] * pad_len
                soh_list += [0.0] * pad_len
                
                self.samples.append({
                    'v_curves': np.stack(v_curves_list),
                    'cells': np.stack(cells_list),
                    'scalars': np.stack(scalars_list),
                    'soh': np.array(soh_list, dtype=np.float32),
                    'length': n_eps
                })
            else:
                for start in range(0, n_eps - max_seq_len + 1, 32):
                    end = start + max_seq_len
                    self.samples.append({
                        'v_curves': np.stack(v_curves_list[start:end]),
                        'cells': np.stack(cells_list[start:end]),
                        'scalars': np.stack(scalars_list[start:end]),
                        'soh': np.array(soh_list[start:end], dtype=np.float32),
                        'length': max_seq_len
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        next_delta = np.zeros_like(s['soh'])
        next_delta[:-1] = s['soh'][1:] - s['soh'][:-1]
        
        return {
            'v_curves': torch.tensor(s['v_curves'], dtype=torch.float32),
            'cells': torch.tensor(s['cells'], dtype=torch.float32),
            'scalars': torch.tensor(s['scalars'], dtype=torch.float32),
            'soh': torch.tensor(s['soh'], dtype=torch.float32),
            'next_delta': torch.tensor(next_delta, dtype=torch.float32),
            'length': s['length']
        }

# ------------------------------------------------------------
# 2. Training & Evaluation Loops
# ------------------------------------------------------------
def train_one_epoch(model, dataloader, optimizer):
    model.train()
    total_loss = 0
    total_nll = 0
    total_aux = 0
    
    for batch in dataloader:
        v_curves = batch['v_curves'].to(DEVICE)
        cells    = batch['cells'].to(DEVICE)
        scalars  = batch['scalars'].to(DEVICE)
        soh      = batch['soh'].to(DEVICE)
        next_delta = batch['next_delta'].to(DEVICE)
        lengths  = batch['length'].to(DEVICE)
        
        batch_size, seq_len, _, _ = v_curves.shape
        valid_mask = (torch.arange(seq_len, device=DEVICE).unsqueeze(0) < 
                      lengths.unsqueeze(1)).float()   
        
        z_history = torch.zeros(batch_size, 0, 64, device=DEVICE)
        loss = 0.0
        nll_sum = 0.0
        aux_sum = 0.0
        
        for t in range(seq_len):
            v_t = v_curves[:, t, :, :]   
            c_t = cells[:, t, :]         
            s_t = scalars[:, t, :]       
            y_t = soh[:, t]              
            d_t = next_delta[:, t]       
            
            mu, logvar, aux_delta, _ = model(v_t, c_t, s_t, z_history)
            
            mask_t = valid_mask[:, t]
            
            if mask_t.sum() > 0:
                loss_t, nll_t, aux_t = mv_transsoh_loss(mu, logvar, aux_delta, y_t, d_t)
                loss    += loss_t * mask_t.mean()
                nll_sum += nll_t  * mask_t.mean()
                aux_sum += aux_t  * mask_t.mean()
            
            with torch.no_grad():
                s_e = model.cnn(v_t)
                p_e, _ = model.cell_encoder(c_t)
                z_e = model.fusion(s_e, p_e, s_t)          
            z_history = torch.cat([z_history, z_e.unsqueeze(1)], dim=1)
        
        optimizer.zero_grad()
        loss.backward()
        
        # 3. GRADIENT CLIPPING (Prevents NaN)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        total_nll  += nll_sum.item()
        total_aux  += aux_sum.item()
    
    n = len(dataloader)
    return total_loss / n, total_nll / n, total_aux / n

def evaluate(model, dataloader):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            v_curves = batch['v_curves'].to(DEVICE)
            cells    = batch['cells'].to(DEVICE)
            scalars  = batch['scalars'].to(DEVICE)
            soh      = batch['soh'].to(DEVICE)
            lengths  = batch['length'].to(DEVICE)
            
            batch_size, seq_len, _, _ = v_curves.shape
            valid_mask = (torch.arange(seq_len, device=DEVICE).unsqueeze(0) < 
                          lengths.unsqueeze(1))   
            
            z_history = torch.zeros(batch_size, 0, 64, device=DEVICE)
            
            for t in range(seq_len):
                v_t = v_curves[:, t, :, :]
                c_t = cells[:, t, :]
                s_t = scalars[:, t, :]
                y_t = soh[:, t]
                
                mu, _, _, _ = model(v_t, c_t, s_t, z_history)
                
                mask_t = valid_mask[:, t]
                all_preds.extend(mu[mask_t].cpu().numpy())
                all_targets.extend(y_t[mask_t].cpu().numpy())
                
                s_e = model.cnn(v_t)
                p_e, _ = model.cell_encoder(c_t)
                z_e = model.fusion(s_e, p_e, s_t)
                z_history = torch.cat([z_history, z_e.unsqueeze(1)], dim=1)
    
    all_preds = np.array(all_preds) * 100
    all_targets = np.array(all_targets) * 100
    
    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
    mape = np.mean(np.abs((all_preds - all_targets) / (all_targets + 1e-8))) * 100
    return mae, rmse, mape

# ------------------------------------------------------------
# 3. Main Execution
# ------------------------------------------------------------
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    
    print("Loading Parquet...")
    df = pd.read_parquet(PARQUET_PATH)
    
    print("Splitting by VIN...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(df, groups=df['vin']))
    
    df_train = df.iloc[train_idx]
    df_val = df.iloc[val_idx]
    
    print(f"Train VINs: {df_train['vin'].nunique()}, Val VINs: {df_val['vin'].nunique()}")
    
    # 1. FIT SCALER ON TRAIN DATA ONLY
    print("Fitting StandardScaler on training scalars...")
    scaler_cols = ['avg_current_a', 'max_current_a', 'duration_s', 'max_temp_c', 'min_temp_c']
    scaler = StandardScaler()
    scaler.fit(df_train[scaler_cols].values)
    
    print("Building Train Dataset...")
    train_dataset = BatterySequenceDataset(df_train, max_seq_len=MAX_SEQ_LEN, scaler=scaler)
    print("Building Val Dataset...")
    val_dataset = BatterySequenceDataset(df_val, max_seq_len=MAX_SEQ_LEN, scaler=scaler)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Train Samples: {len(train_dataset)}, Val Samples: {len(val_dataset)}")
    
    model = MVTransSOH().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    best_val_mae = float('inf')
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        train_loss, train_nll, train_aux = train_one_epoch(model, train_loader, optimizer)
        print(f"  Train Loss: {train_loss:.4f} (NLL: {train_nll:.4f}, Aux: {train_aux:.4f})")
        
        val_mae, val_rmse, val_mape = evaluate(model, val_loader)
        print(f"  Val MAE: {val_mae:.2f}%, RMSE: {val_rmse:.2f}%, MAPE: {val_mape:.2f}%")
        
        scheduler.step(val_mae)
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), "best_mv_transsoh.pth")
            print(f"  * New Best Model Saved (MAE: {val_mae:.2f}%) *")
            
    print("\nTraining Complete!")
    print(f"Best Validation MAE: {best_val_mae:.2f}%")