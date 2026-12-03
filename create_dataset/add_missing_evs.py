# ============================================================
# add_missing_evs.py
# Processes the 2 missing EVs and appends them to the existing Parquet.
# ============================================================
import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
SOURCE_DIR = r"C:\Users\admin\Desktop\DR2\11 All Datasets\07 300-EV Real-World BMS Dataset Liu et al. (2025)\CompleteDataset_New\CSV_Data"
EXISTING_PARQUET = r"C:\Users\admin\Desktop\DR2\16 Contributions\Contr05\real-dataset\dataset_300_combined.parquet"
OUTPUT_PARQUET = EXISTING_PARQUET.replace('.parquet', '_with_missing.parquet')

MISSING_VINS = ['vin168', 'vin257']

V_START = 3.90
V_END = 4.05
CHARGE_STATUS = 1
NOMINAL_AH = 155.0

_TRAPZ = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', None)
if _TRAPZ is None:
    raise RuntimeError("Neither np.trapezoid nor np.trapz is available.")


def load_raw(path):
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
    return df[(df.duration_s >= 300) & (df.dSOC >= 5.0) & (df.capacity_Ah >= 80) & (df.capacity_Ah <= 180)].copy()


if __name__ == "__main__":
    print(f"Loading existing dataset: {EXISTING_PARQUET}")
    existing_df = pd.read_parquet(EXISTING_PARQUET)
    print(f"Existing dataset size: {len(existing_df)} rows, {existing_df['vin'].nunique()} VINs")

    new_dfs = []
    for vin_name in MISSING_VINS:
        filepath = os.path.join(SOURCE_DIR, f"{vin_name}.csv")
        print(f"\nProcessing {filepath}...", end=" ")
        if not os.path.exists(filepath):
            print("FILE NOT FOUND")
            continue
        try:
            df_raw = load_raw(filepath)
            df_vin = extract_from_single_vin(df_raw, vin_name)
            if len(df_vin) > 0:
                df_filtered = apply_filters(df_vin)
                if len(df_filtered) > 0:
                    new_dfs.append(df_filtered)
                    print(f"OK ({len(df_filtered)} windows)")
                else:
                    print("0 valid windows after filters")
            else:
                print("0 raw windows")
        except Exception as e:
            print(f"FAILED ({e})")

    if not new_dfs:
        print("\nNo new data extracted. Exiting.")
    else:
        new_df = pd.concat(new_dfs, ignore_index=True)
        final_df = pd.concat([existing_df, new_df], ignore_index=True)
        final_df = final_df.sort_values(by=['vin', 'start_time_s']).reset_index(drop=True)

        # Overwrite the original file
        final_df.to_parquet(OUTPUT_PARQUET, index=False)
        print("\n" + "=" * 60)
        print("COMPLETE")
        print("=" * 60)
        print(f"New windows added: {len(new_df)}")
        print(f"Total windows: {len(final_df)}")
        print(f"Total VINs: {final_df['vin'].nunique()}")
        print(f"Saved to: {OUTPUT_PARQUET}")