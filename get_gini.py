import pandas as pd
import glob
import os
import tqdm
import sys


strat_names = ["Adaptive_1", "Adaptive_2", "Adaptive_3", "Baseline_1", "Baseline_2", "Baseline_3"]
datasets_names = ["WS_filt_110", "MG", "GC"]
os.makedirs("../data/temp/merged", exist_ok=True)
path = "../data/temp"

def merge_files(name, strat):
    all_ginis = []
    pbar = tqdm.tqdm(total=len(glob.glob(os.path.join(path, f'{name}_{strat}_*'))), desc=f"Loading datasets for strat {strat}", leave=False)
    for fold, filename in enumerate(glob.glob(os.path.join(path, f'{name}_{strat}_*'))):
        new_csv =  pd.read_csv(filename, index_col=0)
        new_csv = new_csv[new_csv['step']==new_csv['step'].max()]
        ginis = new_csv.groupby(["threshold"])['gini'].mean().reset_index()
        ginis["fold"] = fold
        all_ginis.append(ginis)

        pbar.update(1)
    pbar.close()

    output = pd.concat(all_ginis)
    output.to_csv(f"../data/temp/merged/gini_{name}_{strat}.csv")

if __name__ == "__main__":
    idx_name = int(sys.argv[1])
    idx_strat = int(sys.argv[2])
    merge_files(datasets_names[idx_name], strat_names[idx_strat])
    