# ============================================================
# build_training_data.py
# Extracts multi-modal features (X) and SOH labels (Y) from raw EV data
# ============================================================
import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
INPUT_PATH = r"\\FS19\HomeDir\129963\Desktop\DR2\4 Coding\sample_data\vin93.csv"
# Output directory: same as this python file
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(OUT_DIR, "vin93_training_data.csv")

V_START = 3.90
V_END = 4.05
CHARGE_STATUS = 1
NOMINAL_AH = 155.0

# NumPy 2.x compatibility
_TRAPZ = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', None)
if _TRAPZ is None:
    raise RuntimeError("Neither np.trapezoid nor np.trapz is available.")


def load_raw(path):
    """Load and clean raw CSV (same logic as exploration script)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Ensure numeric types
    for c in ['terminaltime', 'soc', 'chargestatus', 'totalcurrent', 'maxvoltagebattery', 
              'totalodometer', 'speed', 'maxtemperaturevalue', 'mintemperaturevalue']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    df = df.dropna(subset=['terminaltime'])
    df = df.sort_values('terminaltime').drop_duplicates('terminaltime').reset_index(drop=True)

    # Basic filters
    df = df[(df.soc >= 0) & (df.soc <= 100)]
    df = df[(df.maxvoltagebattery > 2.0) & (df.maxvoltagebattery <= 4.30)]
    df['gap_s'] = df['terminaltime'].diff()
    return df


def extract_features_and_labels(df):
    """Find windows, compute SOH labels, and extract multi-modal features."""
    print("=" * 80)
    print(f"EXTRACTING TRAINING DATA FROM: [{V_START}V, {V_END}V]")
    print("=" * 80)

    # 1. Find contiguous charge episodes
    is_chg = (df.chargestatus == CHARGE_STATUS).values
    chg_start = np.zeros(len(df), dtype=bool)
    chg_start[1:] = is_chg[1:] & ~is_chg[:-1]
    starts = np.where(chg_start)[0]

    chg_end = np.zeros(len(df), dtype=bool)
    chg_end[:-1] = is_chg[:-1] & ~is_chg[1:]
    ends = np.where(chg_end)[0]
    if is_chg[-1]:
        ends = np.append(ends, len(df) - 1)

    print(f"Total charge episodes found: {len(starts)}")

    training_data = []

    for s, e in zip(starts, ends):
        seg = df.iloc[s:e + 1]
        if len(seg) < 10:
            continue

        # 2. Find window boundaries
        mask_39 = seg.maxvoltagebattery >= V_START
        mask_405 = seg.maxvoltagebattery >= V_END
        if not mask_405.any():
            continue

        idx_39 = seg.index[mask_39]
        idx_405 = seg.index[mask_405]
        if len(idx_39) == 0:
            continue

        idx_start = idx_39[0]
        valid_405 = idx_405[idx_405 > idx_start]
        if len(valid_405) == 0:
            continue
        idx_end = valid_405[0]

        win = seg.loc[idx_start:idx_end]
        if len(win) < 2:
            continue

        # 3. Calculate SOH (Y)
        t = win.terminaltime.values.astype(float)
        I = win.totalcurrent.values.astype(float)
        dQ_Ah = -_TRAPZ(I, t) / 3600.0

        soc_start = win.soc.iloc[0]
        soc_end = win.soc.iloc[-1]
        dSOC = soc_end - soc_start
        duration = t[-1] - t[0]

        if dSOC <= 0:
            continue # Skip invalid SOC changes

        cap = dQ_Ah / (dSOC / 100.0)
        soh = cap / NOMINAL_AH * 100.0

        # 4. Extract Point Features (X - Tabular)
        # We take the values at the *start* of the window
        mileage_km = win.totalodometer.iloc[0]
        soc_in = soc_start
        max_temp = win.maxtemperaturevalue.max() if 'maxtemperaturevalue' in win else np.nan
        min_temp = win.mintemperaturevalue.min() if 'mintemperaturevalue' in win else np.nan
        avg_current = I.mean()
        max_current = np.abs(I).max()
        start_time = t[0]

        # 5. Extract 1D Sequences (X - Time Series)
        # We downsample to exactly 50 points to make the CSV size manageable
        # and to standardize the input length for the neural network.
        n_points = len(win)
        if n_points > 50:
            indices = np.linspace(0, n_points - 1, 50).astype(int)
        else:
            indices = np.arange(n_points)

        seq_time = win.terminaltime.values[indices]
        seq_current = win.totalcurrent.values[indices]
        seq_voltage = win.maxvoltagebattery.values[indices]
        seq_temp = win.maxtemperaturevalue.values[indices] if 'maxtemperaturevalue' in win else np.full(len(indices), np.nan)
        
        # Convert sequences to comma-separated strings for CSV storage
        str_current = ",".join([f"{val:.2f}" for val in seq_current])
        str_voltage = ",".join([f"{val:.3f}" for val in seq_voltage])
        str_temp = ",".join([f"{val:.1f}" for val in seq_temp])

        # 6. Extract 2D Cell Voltages (X - Spatial)
        # If 'batteryvoltage' exists, we take a snapshot at the middle of the window.
        cell_voltages_mid = np.full(96, np.nan) # Assuming 96 cells
        if 'batteryvoltage' in win.columns:
            mid_idx = len(win) // 2
            raw_cells = str(win.batteryvoltage.iloc[mid_idx])
            if '~' in raw_cells:
                try:
                    cells = [float(x) for x in raw_cells.split('~')]
                    # Pad or truncate to exactly 96 cells
                    if len(cells) >= 96:
                        cell_voltages_mid = np.array(cells[:96])
                    else:
                        cell_voltages_mid[:len(cells)] = cells
                except ValueError:
                    pass
        str_cells = ",".join([f"{val:.3f}" if not np.isnan(val) else "nan" for val in cell_voltages_mid])

        # 7. Assemble the row
        training_data.append({
            'vin': 'vin93',
            'episode': f"{s}-{e}",
            'start_time_s': start_time,
            'duration_s': duration,
            
            # Point Features (Tabular)
            'mileage_km': mileage_km,
            'soc_in': soc_in,
            'soc_out': soc_end,
            'dSOC': dSOC,
            'max_temp_c': max_temp,
            'min_temp_c': min_temp,
            'avg_current_a': avg_current,
            'max_current_a': max_current,
            
            # 1D Sequence Features (Strings)
            'seq_current_a': str_current,
            'seq_voltage_v': str_voltage,
            'seq_temp_c': str_temp,
            
            # 2D Cell Voltage Map (String)
            'cell_voltages_mid': str_cells,
            
            # Target (Y)
            'dQ_Ah': dQ_Ah,
            'capacity_Ah': cap,
            'SOH_pct': soh
        })

    print(f"Total valid windows extracted: {len(training_data)}")
    return pd.DataFrame(training_data)


def apply_filters(df):
    """Apply the physical plausibility filters established earlier."""
    n_before = len(df)
    df = df[
        (df.duration_s >= 300) &
        (df.dSOC >= 5.0) &
        (df.capacity_Ah >= 80) &
        (df.capacity_Ah <= 180)
    ].copy()
    print(f"Applied filters: kept {len(df)} out of {n_before} windows.")
    return df


if __name__ == "__main__":
    print(f"Loading raw data from {INPUT_PATH}...")
    df = load_raw(INPUT_PATH)
    
    # Extract raw features and labels
    training_df = extract_features_and_labels(df)
    
    # Apply quality filters to remove noisy windows
    training_df = apply_filters(training_df)
    
    # Save to CSV
    training_df.to_csv(OUT_CSV, index=False)
    
    print("\n" + "=" * 80)
    print("TRAINING DATA SUMMARY")
    print("=" * 80)
    print(f"Rows (samples) : {len(training_df)}")
    print(f"Columns        : {len(training_df.columns)}")
    print(f"Target (SOH)   : min={training_df.SOH_pct.min():.1f}%  median={training_df.SOH_pct.median():.1f}%  max={training_df.SOH_pct.max():.1f}%")
    print(f"\nColumns list:")
    for col in training_df.columns:
        print(f"  - {col}")
    
    print(f"\nSaved successfully to: {OUT_CSV}")