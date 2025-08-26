import pandas as pd
import glob
import os
import tqdm
import sys


strat_names = ["Adaptive_1", "Adaptive_2", "Adaptive_3", "Baseline_1", "Baseline_2", "Baseline_3"]
datasets_names = ["WS_filt_110", "MG", "GC", "AD"]
os.makedirs("../data/temp/merged", exist_ok=True)
path = "../data/temp"

def merge_files(name, strat):
    merged_name = f"{name}_{strat}_merged.csv"
    if not os.path.exists(os.path.join(path,'merged', merged_name)):
        pbar = tqdm.tqdm(total=len(glob.glob(os.path.join(path, f'{name}_{strat}_*'))), desc=f"Loading datasets for strat {strat}", leave=False)
        for fold, filename in enumerate(glob.glob(os.path.join(path, f'{name}_{strat}_*'))):
            new_csv =  pd.read_csv(filename, index_col=0)
            true_expert_perfs = new_csv.iloc[0].dropna()
            for col in true_expert_perfs.index:
                new_csv.loc[:,col] -= true_expert_perfs[col]
            new_csv = new_csv.iloc[1:].reset_index(drop=True)
            new_csv["cumul_accuracy"] = new_csv.groupby('threshold')['correct_labels'].expanding().mean().reset_index(level=0, drop=True)
            new_csv["cumul_cost"] = new_csv.groupby('threshold')['n_queried_experts'].expanding().mean().reset_index(level=0, drop=True)
            new_csv["roll_accuracy"] = new_csv.groupby('threshold')['correct_labels'].rolling(window=10).mean().reset_index(level=0, drop=True)
            new_csv["mean_exp_absolute_error"] = new_csv.filter(like="acc_expert").abs().mean(axis=1, skipna=True)
            new_csv["fold"] = fold
            new_csv = new_csv.drop(new_csv.filter(regex=r'^acc_expert').columns, axis=1)

            if fold == 0:
                new_csv.to_csv(os.path.join(path, 'merged', merged_name), index=False, header=True)
            else:
                new_csv.to_csv(os.path.join(path, 'merged', merged_name), mode='a', index=False, header=False)
            pbar.update(1)
        pbar.close()

if __name__ == "__main__":
    idx_name = int(sys.argv[1])
    idx_strat = int(sys.argv[2])
    merge_files(datasets_names[idx_name], strat_names[idx_strat])
    