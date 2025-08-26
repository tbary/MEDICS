import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

exp_results = pd.DataFrame()
for i in range(1):
    new_csv =  pd.read_csv(f"../data/temp/WS_filt_110_Adaptive_1_{i}_results.csv", index_col=0)
    true_expert_perfs = new_csv.iloc[0].dropna()
    for col in true_expert_perfs.index:
        new_csv.loc[:,col] -= true_expert_perfs[col]
    new_csv = new_csv.iloc[1:].reset_index(drop=True)
    exp_results = pd.concat([exp_results, new_csv], axis=0, ignore_index=True)

estimated_perfs = exp_results.filter(like="acc_expert")

# Reset index to use it as a column
estimated_perfs = pd.concat([estimated_perfs, exp_results['step']], axis=1)

# Melt the DataFrame to long format
estimated_perfs_melted = estimated_perfs.melt(id_vars='step', var_name='expert', value_name='error')

#downsample
samples = estimated_perfs_melted['step'].unique()[::10]
estimated_perfs_melted = estimated_perfs_melted.loc[estimated_perfs_melted['step'].isin(samples)]

# Plot using seaborn
plt.figure(figsize=(10, 6))
sns.lineplot(data=estimated_perfs_melted, x='step', y='error', hue='expert')
plt.hlines(0, estimated_perfs["step"].min(), estimated_perfs["step"].max(), color='red', linestyles="--", alpha=0.5)


accuracy = exp_results[["correct_labels", "step"]]
accuracy.loc[:,"correct_labels"] = np.cumsum(accuracy["correct_labels"])/(np.arange(len(accuracy))+1)

# Plot using seaborn
plt.figure(figsize=(10, 6))
sns.lineplot(data=accuracy, x='step', y='correct_labels')

estimated_perfs = np.abs(estimated_perfs)
estimated_perfs['Mean absolute error'] = estimated_perfs.drop(columns=["step"]).mean(axis=1, skipna=True)

plt.figure(figsize=(10, 6))
sns.lineplot(data=estimated_perfs, x='step', y='Mean absolute error')
plt.hlines(0, estimated_perfs["step"].min(), estimated_perfs["step"].max(), color='red', linestyles="--", alpha=0.5)



trusted_exp_results = exp_results[exp_results["confidences"]>=exp_results["threshold"]]

plt.figure(figsize=(10, 6))
sns.lineplot(data=trusted_exp_results, x='n_queried_experts', y='correct_labels')

# Class centers
class_centers = np.array([0.05, 0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85, 0.95, 1.05])

# Calculate bin edges
# The edges will be halfway between each consecutive pair of centers
bin_edges = np.concatenate([
    [class_centers[0] - (class_centers[1] - class_centers[0]) / 2],  # First edge
    (class_centers[:-1] + class_centers[1:]) / 2,                    # Midpoint between centers
    [class_centers[-1] + (class_centers[-1] - class_centers[-2]) / 2] # Last edge
])

# Apply pd.cut using the calculated bin edges
exp_results['binned_confidences'] = pd.cut(exp_results['confidences'], bins=bin_edges, labels=class_centers)
plt.figure(figsize=(10, 6))
sns.lineplot(data=exp_results, x='binned_confidences', y='correct_labels')

plt.figure(figsize=(10, 6))
sns.lineplot(data=exp_results, x='binned_confidences', y='n_queried_experts')
plt.show()
