import pandas as pd
import numpy  as np
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 12})


current_directory = Path(__file__).parent
charts_folder = Path(current_directory, "generated")
charts_folder.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(Path(current_directory, "metrics_offline.parquet"))
mpm = pd.read_parquet(Path(current_directory, "mpm.parquet"))

# =============================================================================
# Compute M17_PLR and add it to dataframe
# =============================================================================
def compute_planning_latency_from_timestamps(frame: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(frame["datetime_start"], errors="coerce")
    end = pd.to_datetime(frame["datetime_end"], errors="coerce")
    return (end - start).dt.total_seconds()
df["M17_PLR"] = compute_planning_latency_from_timestamps(df)
# =============================================================================

metrics = [
    "M2_PE_mean", 
    "M1_NSR", 
    #"M10_NR", 
    "M3_ESR", 
    "crash_rate", 
    "stuck_rate", 
]

metric_names = {
    "M1_NSR": "Navigation Success Rate (NSR)",
    "M2_PE_mean": "Path Efficiency (PE)",
    "M9_COR": "Communication Overhead Ratio (COR)",
    "M10_NR": "Noise Resilience (NR)",
    "D1_TA": "Trust Accuracy (TA)",
    "M3_ESR": "Encounter Safety Rate (ESR)",
    "crash_rate": "Crash Rate (CR)",
    "stuck_rate": "Stuck Rate (SR)",
    "M5_BMA_mean": "Belief Map Accuracy (BMA)",
    "M17_PLR": "Travel Latency in seconds (TL)",
}

def generate_bar_plot(values, metric, plot_title, dest_folder):
    agent_counts = [10, 20, 60]
    fig, axes = plt.subplots(len(agent_counts), 2, figsize=(10, 10))
    
    # colormap
    cmap = plt.cm.viridis
    colors = [cmap(i / len(values)) for i in range(len(values))]
    
    # Collect data for CSV
    csv_data = []
    
    for idy, ttl in enumerate([1, 5]):
        for idx, agents in enumerate(agent_counts):
            # =================================================
            # Consider only \sigma = 2 for Experiment E2
            # =================================================
            if ("E2" in plot_title):
                sigma_values = [2.0]
            else:
                sigma_values = sorted(df["sigma"].unique())  
            # =================================================

            x = np.arange(len(sigma_values))
            width = 0.1
            
            for i, (name, data) in enumerate(values.items()):
                df_cat = data[data["n_agents"] == agents]
                if "Regime B" in name:
                        df_cat = df_cat[df_cat["ttl_payload"] == ttl]
                means = [df_cat[df_cat["sigma"] == sig][metric].median() for sig in sigma_values]
                stds = [df_cat[df_cat["sigma"] == sig][metric].std() for sig in sigma_values]
               
                # =================================================
                # Append data for csv file generation
                # =================================================
                for sig, mean_val, std_val in zip(sigma_values, means, stds):
                    csv_data.append({
                        "regime": name,
                        "n_agents": agents,
                        "ttl": ttl,
                        "sigma": sig,
                        "metric": metric,
                        "mean": mean_val,
                        "std": std_val
                    })
                # =================================================
                axes[idx][idy].bar(x + i*width, means, width, label=name, color=colors[i], yerr=stds, capsize=3, error_kw={'linewidth': 1})
            
            #axes[idx][idy].set_title(f"Agents: {agents}")
            axes[idx][0].annotate(
                f"Agents: {agents}", 
                xy = (0, 0.5), 
                xytext = (-axes[idx][0].yaxis.labelpad - 5, 0),
                xycoords = axes[idx][0].yaxis.label, textcoords='offset points',
                size = 'large', 
                ha = 'right', 
                va = 'center',
                rotation = 90,
            )
            axes[idx][0].set_ylabel(metric_names[metric].split("(")[1][:-1])
            axes[idx][1].set_yticklabels([])
            axes[idx][idy].set_xticks(x + width * 3.5)
            axes[idx][idy].set_xticklabels(sigma_values)
        
        axes[idx][idy].set_xlabel("Sigma (Noise Level)")
        axes[0][idy].set_title("TTL = " + str(ttl))
    # Create a single legend for all subplots
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=True)
    fig.suptitle(plot_title)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.05)
    plt.savefig(Path(dest_folder, plot_title.strip(" ") + ".pdf"), dpi=300, bbox_inches='tight')
    
    # Save data to CSV
    csv_df = pd.DataFrame(csv_data)
    csv_path = Path(dest_folder, plot_title.strip(" ") + ".csv")
    csv_df.to_csv(csv_path, index=False)
    
    plt.show()


def generate_spearman_correlation_plot(values, plot_title, dest_folder):
    agent_counts = [10, 20, 60]
    # =================================================
    # Consider only \sigma = 2 for Experiment E2
    # =================================================
    if ("E2" in plot_title):
        sigma_values = [2.0]
    else:
        sigma_values = sorted(df["sigma"].unique())  
    # =================================================
    
    fig, axes = plt.subplots(2, len(agent_counts), figsize=(15, 10))
    labels = []
    
    for i, ttl in enumerate([1, 5]):
        
        for j, agents in enumerate(agent_counts):
            heatmap_data = []
            labels = []
            
            for name, data in values.items():
                df_cat = data[data["n_agents"] == agents]
                if "Regime B" in name:
                    df_cat = df_cat[df_cat["ttl_payload"] == ttl]
                
                row = [df_cat[df_cat["sigma"] == sigma]["D1_TA"].mean() for sigma in sigma_values]
                heatmap_data.append(row)
                labels.append(name)
            
            heatmap_array = np.array(heatmap_data)
            
            # Plot heatmap
            axes[i][j].imshow(heatmap_array, cmap="viridis")
            axes[i][j].set_xticks(range(len(sigma_values)))
            axes[i][j].set_xticklabels(sigma_values)
            axes[i][j].set_yticklabels([])
            axes[i][j].set_yticks(range(len(labels)))
            axes[i][j].set_xlabel("Sigma (Noise Level)")
            axes[i][j].set_title(f"Agents: {agents}")
            
            # Add text annotations
            for x in range(len(labels)):
                for y in range(len(sigma_values)):
                    val = heatmap_array[x, y]
                    if not np.isnan(val):
                        axes[i][j].text(y, x, f'{val:.2E}', ha="center", va="center", color="w", fontsize=7)
    
        axes[i][0].set_yticks(range(len(labels)))
        axes[i][0].set_yticklabels(labels, fontsize=8)
        axes[i][0].set_ylabel("TTL = " + str(ttl))
    fig.suptitle(plot_title)
    plt.savefig(Path(dest_folder, plot_title + ".pdf"), dpi=300, bbox_inches='tight')
    
    plt.show()


experiments = [
    "E1", 
    "E2", 
    "E3", 
    "E4", 
    #"E5",
]

for e in experiments:
    exp_folder = Path(charts_folder, e)
    exp_folder.mkdir(parents=True, exist_ok=True)
    
    exp = df[df["experiment"] == e]
    
    centralised = {
        "CBS": exp[exp["architecture"] == "cbs"],
    }
    decentralised = {
        #"Regime A - SELF": exp[(exp["regime"] == "A") & (exp["aggregation"] == "SELF")],
        "Regime A - SELF": exp[(exp["regime"] == "A") & (exp["aggregation"] == "SELF_OCCLUDED")],
        "Regime A - UMEAN": exp[(exp["regime"] == "A") & (exp["aggregation"] == "UMEAN")],
        "Regime A - TRUST": exp[(exp["regime"] == "A") & (exp["aggregation"] == "TRUST")],
        #"Regime B - SELF": exp[(exp["regime"] == "B") & (exp["aggregation"] == "SELF")],
        "Regime B - SELF": exp[(exp["regime"] == "B") & (exp["aggregation"] == "SELF_OCCLUDED")],
        "Regime B - UMEAN": exp[(exp["regime"] == "B") & (exp["aggregation"] == "UMEAN")],
        "Regime B - TRUST": exp[(exp["regime"] == "B") & (exp["aggregation"] == "TRUST")],
        "Regime B - REPUTATION": exp[(exp["regime"] == "B") & (exp["aggregation"] == "REPUTATION")],   
    }
    
    for m in metrics:
         generate_bar_plot(centralised | decentralised, m, "Experiment " + e + " - " + metric_names[m], exp_folder)
     
    m = "M9_COR"
    generate_bar_plot(decentralised, m, "Experiment " + e + " - " + metric_names[m], exp_folder)
    m = "M17_PLR"
    generate_bar_plot(decentralised, m, "Experiment " + e + " - " + metric_names[m], exp_folder)    
    m = "M5_BMA_mean"
    generate_bar_plot(decentralised, m, "Experiment " + e + " - " + metric_names[m], exp_folder)    
    
    # decentralised_with_trust = {
    #     "Regime A - TRUST": exp[(exp["regime"] == "A") & (exp["aggregation"] == "TRUST")],
    #     "Regime B - TRUST": exp[(exp["regime"] == "B") & (exp["aggregation"] == "TRUST")],
    #     "Regime B - REPUTATION": exp[(exp["regime"] == "B") & (exp["aggregation"] == "REPUTATION")],   
    # }
    # generate_spearman_correlation_plot(decentralised_with_trust, "Experiment " + e + " - Trust Accuracy (TA)", exp_folder)
    # generate_bar_plot(decentralised_with_trust, "D1_TA", "Experiment " + e + " - " + metric_names["D1_TA"], exp_folder)
    
