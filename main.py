import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shutil
import os
from google.colab import files

# ==========================================
# [Setup] Create output directory
# ==========================================
output_dir = "massive_scale_results"
os.makedirs(output_dir, exist_ok=True)

# --- 1. Mathematical Model Definitions ---

def u_base(i, peak):
    """Base utility function"""
    return 1.0 - 0.25 * np.abs(i - peak)

def softmax(utilities, beta):
    """Softmax function"""
    exp_u = np.exp(beta * utilities)
    return exp_u / np.sum(exp_u)

def get_theoretical_probabilities(v2, beta):
    """Calculate theoretical probability distribution based on Sontaku (v2) and Certainty (beta)"""
    options = np.array([1, 2, 3, 4, 5])
    U1 = (1 - v2) * u_base(options, 1) + v2 * u_base(options, 4)
    U2 = (1 - v2) * u_base(options, 3) + v2 * u_base(options, 4)
    return 0.10 * softmax(U1, beta) + 0.90 * softmax(U2, beta)

# --- 2. User Configuration Parameters ---

NUM_TRIALS = 1000  # Number of Monte Carlo trials
N_SCALES = [10**3, 10**5, 10**7, 10**9]  # Sample sizes to test

V2_TARGET = 0.50  # Sontaku at Critical Point
BETA_TARGET = 5.0 # Certainty

# True mean (baseline without bias)
prob_truth = get_theoretical_probabilities(0.0, BETA_TARGET)
true_mean = np.sum(np.array([1, 2, 3, 4, 5]) * prob_truth)

# Biased theoretical mean
prob_biased = get_theoretical_probabilities(V2_TARGET, BETA_TARGET)
biased_theoretical_mean = np.sum(np.array([1, 2, 3, 4, 5]) * prob_biased)

print(f"[Setup Complete] Trials: {NUM_TRIALS}, Sontaku Level (v2): {V2_TARGET}")
print(f"True Mean (v2=0): {true_mean:.3f} ---> Biased Mean (v2={V2_TARGET}): {biased_theoretical_mean:.3f}\n")

# --- 3. Massive Scale Monte Carlo Simulation ---

results_summary = []
all_means_data = {}

for N in N_SCALES:
    # O(1) calculation using Multinomial Distribution
    simulated_counts = np.random.multinomial(N, prob_biased, size=NUM_TRIALS)
    simulated_probs = simulated_counts / N
    
    options = np.array([1, 2, 3, 4, 5])
    simulated_means = np.sum(simulated_probs * options, axis=1)
    all_means_data[N] = simulated_means
    
    count_1 = simulated_counts[:, 0]
    
    results_summary.append({
        "Sample_Size_N": N,
        "Mean_of_Means": np.mean(simulated_means),
        "Standard_Error": np.std(simulated_means),
        "CI_95_Lower": np.percentile(simulated_means, 2.5),
        "CI_95_Upper": np.percentile(simulated_means, 97.5),
        "Absolute_Count_of_Rating_1": np.mean(count_1)
    })

# --- 4. Export CSV ---

df_results = pd.DataFrame(results_summary)
csv_filename = os.path.join(output_dir, f'massive_scale_simulation_{NUM_TRIALS}trials.csv')
df_results.to_csv(csv_filename, index=False)
print(f"✅ Saved CSV: {csv_filename}")

# --- 5. Export Graphs (Separated for LaTeX Inclusion) ---

# Graph 1: Illusion of Stability (Violin Plot)
fig1, ax1 = plt.subplots(figsize=(8, 6))
N_labels = [str(n) for n in N_SCALES]
means_to_plot = [all_means_data[n] for n in N_SCALES]

parts = ax1.violinplot(means_to_plot, showmeans=True)
for pc in parts['bodies']:
    pc.set_facecolor('tab:red')
    pc.set_edgecolor('black')
    pc.set_alpha(0.7)

ax1.set_xticks(np.arange(1, len(N_SCALES) + 1))
ax1.set_xticklabels([f"10^{int(np.log10(n))}" for n in N_SCALES])
ax1.axhline(y=true_mean, color='blue', linestyle='--', linewidth=2, label=f'True Mean ({true_mean:.2f})')
ax1.axhline(y=biased_theoretical_mean, color='black', linestyle=':', linewidth=2, label=f'Biased Convergence ({biased_theoretical_mean:.2f})')

ax1.set_title('Fig 1: Convergence to False Stability with Increasing Sample Size', fontsize=14)
ax1.set_xlabel('Sample Size N (Log Scale)', fontsize=12)
ax1.set_ylabel(f'Distribution of Observed Means ({NUM_TRIALS} Trials)', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

plt.tight_layout()
fig1_path = os.path.join(output_dir, 'fig1_false_stability.png')
plt.savefig(fig1_path, bbox_inches='tight', dpi=300, facecolor='white')
plt.close(fig1)

# Graph 2: The Violence of Absolute Numbers (Line Plot)
fig2, ax2 = plt.subplots(figsize=(8, 6))
avg_counts = [res["Absolute_Count_of_Rating_1"] for res in results_summary]
ax2.plot(np.log10(N_SCALES), avg_counts, marker='o', color='purple', linewidth=3, markersize=10)
ax2.set_yscale('log')

ax2.set_title('Fig 2: The Violence of Absolute Numbers at N=1 Billion', fontsize=14)
ax2.set_xlabel('Sample Size N (Log Scale: 10^x)', fontsize=12)
ax2.set_ylabel('Absolute Count of Rating 1 (Log Scale)', fontsize=12)
ax2.set_xticks(np.log10(N_SCALES))
ax2.set_xticklabels([f"10^{int(np.log10(n))}" for n in N_SCALES])
ax2.grid(True, which="both", ls="--", alpha=0.5)

for i, txt in enumerate(avg_counts):
    ax2.annotate(f"{int(txt):,}", (np.log10(N_SCALES)[i], avg_counts[i]), 
                 textcoords="offset points", xytext=(0,10), ha='center', fontsize=10)

plt.tight_layout()
fig2_path = os.path.join(output_dir, 'fig2_absolute_violence.png')
plt.savefig(fig2_path, bbox_inches='tight', dpi=300, facecolor='white')
plt.close(fig2)

# --- 6. ZIP Archive and Download ---
print("Compressing results...")
zip_filename = "massive_scale_simulation_archive"
shutil.make_archive(zip_filename, 'zip', output_dir)

print(f"✅ Calculation complete! Automatically downloading {zip_filename}.zip ...")
files.download(f"{zip_filename}.zip")
