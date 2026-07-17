import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

current_directory = Path(__file__).parent
charts_folder = Path(current_directory, "ccr_plots")
charts_folder.mkdir(parents=True, exist_ok=True)

csv_files = [
    "M4_CCR_by_regime_bar_sd_stats.csv",
    "M4_CCR_by_aggregation_plot_bar_sd_stats.csv",
    "M4_CCR_by_scenario_bar_sd_stats.csv",
]

for csv_file in csv_files:
    csv_path = Path(current_directory) / csv_file
    df = pd.read_csv(csv_path)
    
    group_col = df.columns[0]
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    x = np.arange(len(df))
    width = 0.6
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(df)))
    bars = ax.bar(x, df["mean"], width, label="Mean", color=colors, yerr=df["std"], capsize=5)
    
    ax.set_xlabel(group_col.replace("_", " ").title())
    ax.set_ylabel("Collective Coverage Ratio (CCR)")
    ax.set_title(f"CCR by {group_col.replace('_', ' ').title()}")
    ax.set_xticks(x)
    ax.set_xticklabels(df[group_col])
    
    plt.tight_layout()
    
    # Save plot
    output_name = csv_file.replace(".csv", ".png")
    output_path = Path(charts_folder) / output_name
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    
    plt.close()

