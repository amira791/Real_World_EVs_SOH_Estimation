# ============================================================
# create_dataset_part1.py (FIXED SAVING)
# ============================================================
import os
import glob
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
DATASET_DIRS = [
    r"C:\dataset_300",
    r"\\FS19\HomeDir\129963\Desktop\DR2\CSV_Data"
]

# CHANGED: Save to local C: drive to avoid network quota issues
OUT_DIR = r"C:\dataset_300_output"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_PARQUET = os.path.join(OUT_DIR, "dataset_300_combined.parquet")
OUT_CSV_GZ = os.path.join(OUT_DIR, "dataset_300_combined.csv.gz") 

V_START = 3.90
V_END = 4.05
CHARGE_STATUS = 1
NOMINAL_AH = 155.0

_TRAPZ = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', None)
if _TRAPZ is None:
    raise RuntimeError("Neither np.trapezoid nor np.trapz is available.")

def load_raw(path):
    """Load and clean a single raw CSV."""
    # ADDED low_memory=False to fix the DtypeWarning
    df = pd.read_csv(path, low_memory=False) 
    df.columns = [c.strip().lower() for c in df.columns]
    
    for c in ['terminaltime', 'soc', 'chargestatus', 'totalcurrent', 'maxvoltagebattery', 
              'totalodometer', 'speed', 'maxtemperaturevalue', 'mintemperaturevalue']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    df = df.dropna(subset=['terminaltime'])
    df = df.sort_values('terminaltime').drop_duplicates('terminaltime').reset_index(drop=True)

    df = df[(df.soc >= 0) & (df.soc <= 100)]
    df = df[(df.maxvoltagebattery > 2.0) & (df.maxvoltagebattery <= 4.30)]
    return df

def extract_from_single_vin(df, vin_name):
    is_chg = (df.chargestatus == CHARGE_STATUS).values
    chg_start = np.zeros(len(df), dtype=bool)
    chg_start[1:] = is_chg[1:] & ~is_chg[:-1]
    starts = np.where(chg_start)[0]
    
    chg_end = np.zeros(len(df), dtype=bool)
    chg_end[:-1] = is_chg[:-1] & ~is_chg[1:]
    ends = np.where(chg_end)[0]
    if is_chg[-1]: ends = np.append(ends, len(df) - 1)
    
    training_data = []
    for s, e in zip(starts, ends):
        seg = df.iloc[s:e + 1]
        if len(seg) < 10: continue
        
        mask_39 = seg.maxvoltagebattery >= V_START
        mask_405 = seg.maxvoltagebattery >= V_END
        if not mask_405.any(): continue
        
        idx_39 = seg.index[mask_39]
        idx_405 = seg.index[mask_405]
        if len(idx_39) == 0: continue
        
        idx_start = idx_39[0]
        valid_405 = idx_405[idx_405 > idx_start]
        if len(valid_405) == 0: continue
        idx_end = valid_405[0]
        
        win = seg.loc[idx_start:idx_end]
        if len(win) < 2: continue

        t = win.terminaltime.values.astype(float)
        I = win.totalcurrent.values.astype(float)
        dQ_Ah = -_TRAPZ(I, t) / 3600.0
        
        soc_start = win.soc.iloc[0]
        soc_end = win.soc.iloc[-1]
        dSOC = soc_end - soc_start
        duration = t[-1] - t[0]
        if dSOC <= 0: continue
        
        cap = dQ_Ah / (dSOC / 100.0)
        soh = cap / NOMINAL_AH * 100.0

        mileage_km = win.totalodometer.iloc[0] if 'totalodometer' in win else np.nan
        max_temp = win.maxtemperaturevalue.max() if 'maxtemperaturevalue' in win else np.nan
        min_temp = win.mintemperaturevalue.min() if 'mintemperaturevalue' in win else np.nan
        avg_current = I.mean()
        max_current = np.abs(I).max()
        start_time = t[0]

        n_points = len(win)
        if n_points > 50: indices = np.linspace(0, n_points - 1, 50).astype(int)
        else: indices = np.arange(n_points)

        seq_current = win.totalcurrent.values[indices]
        seq_voltage = win.maxvoltagebattery.values[indices]
        seq_temp = win.maxtemperaturevalue.values[indices] if 'maxtemperaturevalue' in win else np.full(len(indices), np.nan)
        
        str_current = ",".join([f"{val:.2f}" for val in seq_current])
        str_voltage = ",".join([f"{val:.3f}" for val in seq_voltage])
        str_temp = ",".join([f"{val:.1f}" for val in seq_temp])

        cell_voltages_mid = np.full(96, np.nan)
        if 'batteryvoltage' in win.columns:
            mid_idx = len(win) // 2
            raw_cells = str(win.batteryvoltage.iloc[mid_idx])
            if '~' in raw_cells:
                try:
                    cells = [float(x) for x in raw_cells.split('~')]
                    if len(cells) >= 96: cell_voltages_mid = np.array(cells[:96])
                    else: cell_voltages_mid[:len(cells)] = cells
                except ValueError: pass
        str_cells = ",".join([f"{val:.3f}" if not np.isnan(val) else "nan" for val in cell_voltages_mid])

        training_data.append({
            'vin': vin_name, 'episode': f"{s}-{e}", 'start_time_s': start_time, 'duration_s': duration,
            'mileage_km': mileage_km, 'soc_in': soc_start, 'soc_out': soc_end, 'dSOC': dSOC,
            'max_temp_c': max_temp, 'min_temp_c': min_temp, 'avg_current_a': avg_current, 'max_current_a': max_current,
            'seq_current_a': str_current, 'seq_voltage_v': str_voltage, 'seq_temp_c': str_temp,
            'cell_voltages_mid': str_cells,
            'dQ_Ah': dQ_Ah, 'capacity_Ah': cap, 'SOH_pct': soh
        })
    return pd.DataFrame(training_data)

def apply_filters(df):
    df = df[(df.duration_s >= 300) & (df.dSOC >= 5.0) & (df.capacity_Ah >= 80) & (df.capacity_Ah <= 180)].copy()
    return df


if __name__ == "__main__":
    print("Scanning folders...")
    all_csv_files = []
    seen_vins = set()
    for folder in DATASET_DIRS:
        if not os.path.exists(folder): continue
        for f in sorted(glob.glob(os.path.join(folder, "vin*.csv"))):
            vin_name = os.path.basename(f).replace('.csv', '')
            if vin_name not in seen_vins:
                seen_vins.add(vin_name)
                all_csv_files.append((f, vin_name))
                
    total_files = len(all_csv_files)
    print(f"Found {total_files} unique VIN files.\n")

    all_dfs = []
    
    for i, (filepath, vin_name) in enumerate(all_csv_files, 1):
        filename = os.path.basename(filepath)
        print(f"[{i}/{total_files}] Processing {filename}...", end=" ")
        
        try:
            df_raw = load_raw(filepath)
            if len(df_raw) == 0: continue
            df_vin = extract_from_single_vin(df_raw, vin_name)
            if len(df_vin) > 0:
                df_filtered = apply_filters(df_vin)
                if len(df_filtered) > 0:
                    all_dfs.append(df_filtered)
                    print(f"OK ({len(df_filtered)} windows)")
                else: print("0 valid windows")
            else: print("0 raw windows")
        except Exception as e:
            print(f"FAILED ({e})")

    # --- SAVE THE COMBINED DATASET ---
    print("\n" + "=" * 60)
    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        final_df = final_df.sort_values(by=['vin', 'start_time_s']).reset_index(drop=True)
        
        print(f"Total windows extracted: {len(final_df)}")
        print("Saving dataset to local C: drive...")
        
        # 1. Save as Parquet (Best for ML, uses ~90% less space)
        try:
            final_df.to_parquet(OUT_PARQUET, index=False)
            print(f"[OK] Saved as Parquet: {OUT_PARQUET}")
        except ImportError:
            print("[WARNING] Could not save as Parquet (missing `pyarrow` library).")
            print("          Run: `pip install pyarrow`")
        
        # 2. Save as Gzipped CSV (Compresses text by ~85%)
        print("Saving as compressed CSV (.csv.gz)...")
        final_df.to_csv(OUT_CSV_GZ, index=False, compression='gzip')
        print(f"[OK] Saved as Compressed CSV: {OUT_CSV_GZ}")
        
        print("\n" + "=" * 60)
        print("DATASET CREATION COMPLETE")
        print("=" * 60)
        print(f"Total VINs processed : {len(all_dfs)}")
        print(f"Total windows        : {len(final_df)}")
        print(f"SOH Label range      : {final_df.SOH_pct.min():.1f}% - {final_df.SOH_pct.max():.1f}%")
        print(f"SOH Median           : {final_df.SOH_pct.median():.1f}%")
    else:
        print("ERROR: No valid windows found in ANY file.")