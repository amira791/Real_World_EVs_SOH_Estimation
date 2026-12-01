# ============================================================
# plot_all_soh_curves.py
# Plots SOH vs time for every VIN in the combined dataset
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for faster bulk plotting
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
PARQUET_PATH = r"C:\dataset_300_output\dataset_300_combined.parquet"
# Save plots in a folder next to this python script
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_output")
os.makedirs(OUT_DIR, exist_ok=True)

def plot_single_vin(df_vin, vin_name, out_dir):
    """Plots and saves the SOH curve for a single VIN."""
    if len(df_vin) < 5:
        return False # Not enough data to plot a trend

    # Convert start_time_s to days since first charge
    t0 = df_vin['start_time_s'].min()
    t_days = (df_vin['start_time_s'] - t0) / 86400.0
    soh = df_vin['SOH_pct']

    # Rolling median (dynamic window: 10% of data, min 5, max 50)
    window_size = max(5, min(50, len(soh) // 10))
    rolling = soh.rolling(window_size, center=True, min_periods=1).median()

    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.scatter(t_days, soh, s=10, alpha=0.5, color='steelblue', label='Windows')
    ax.plot(t_days, rolling, linewidth=2, color='darkorange', label=f'Rolling Median')
    
    global_median = soh.median()
    ax.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(global_median, color='crimson', linestyle=':', linewidth=1.5, 
               label=f'Median: {global_median:.1f}%')

    ax.set_xlabel('Time (days)')
    ax.set_ylabel('SOH (%)')
    ax.set_title(f'{vin_name} — SOH vs. Time ({len(df_vin)} windows)')
    ax.set_ylim(60, 120)
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize='small')
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"{vin_name}_SOH.png")
    plt.savefig(out_path, dpi=100)
    plt.close(fig)  # Close to free memory
    return True


if __name__ == "__main__":
    print(f"Loading combined dataset from: {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)
    
    # Sort by VIN and time so the plot lines connect correctly
    df = df.sort_values(by=['vin', 'start_time_s'])
    
    unique_vins = df['vin'].unique()
    total_vins = len(unique_vins)
    print(f"Found {total_vins} unique VINs. Generating plots in: {OUT_DIR}\n")

    success_count = 0
    
    for i, vin in enumerate(unique_vins, 1):
        df_vin = df[df['vin'] == vin]
        print(f"[{i}/{total_vins}] Plotting {vin} ({len(df_vin)} windows)...", end=" ")
        
        try:
            success = plot_single_vin(df_vin, vin, OUT_DIR)
            if success:
                print("OK")
                success_count += 1
            else:
                print("SKIPPED (too few windows)")
        except Exception as e:
            print(f"FAILED ({e})")

    print("\n" + "=" * 60)
    print(f"COMPLETE: {success_count} plots saved to {OUT_DIR}")