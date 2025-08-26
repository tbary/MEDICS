import numpy as np
import os
import sys
import pandas as pd
from tqdm import tqdm

from experts.experts import bootstrap_data, extract_data
from coalitions.coalitions import VectorizedCoalition
from strategies.strategies import BaselineAUER, BaselineTop, BaselineRandom, AdaptiveAUER, AdaptiveTop, AdaptiveRandom

def gini(x):
    x = np.array(x, dtype=np.float64)
    if np.amin(x) < 0:
        raise ValueError("Gini coefficient is not defined for negative values.")
    if np.all(x == 0):
        return 0.0

    x_sorted = np.sort(x)
    n = len(x)
    cumx = np.cumsum(x_sorted)
    gini_index = (2 * np.sum((np.arange(1, n + 1) * x_sorted)) - (n + 1) * cumx[-1]) / (n * cumx[-1])
    return gini_index

def check_answers(coal_labels, y):
	return (coal_labels==y).astype(int)

def add_results(coalition, results, threshold, args, kwargs):
	coal_labels, confidences, n_queried_experts, exp_queries = coalition.main(*args, **kwargs)
	correct_labels = check_answers(coal_labels, args[-1])

	thresh_results = pd.DataFrame()
	thresh_results["confidences"] = confidences
	thresh_results["n_queried_experts"] = n_queried_experts
	thresh_results["correct_labels"] = correct_labels
	thresh_results["step"] = np.arange(1, len(args[-1]) + 1, dtype=int)
	thresh_results["threshold"] = threshold
	thresh_results["gini"] = gini(exp_queries)

	results.append(thresh_results)
	return results

def fast_bandit_experiment(y, my_experts, strategy, test_baseline, thresholds=None, n_experts_init=2):
	the_coalition = VectorizedCoalition(my_experts, strategy)
	
	results = []

	if test_baseline:
		for n_exp in n_experts_init:
			[expert.reset() for expert in my_experts]
			
			args = [n_labels, len(y), 0, y]
			kwargs = {'n_experts_init':n_exp}
			add_results(the_coalition, results, n_exp, args, kwargs)
			pbar.update(1)
	
	else:
		for th in thresholds:
			[expert.reset() for expert in my_experts]
			
			args = [n_labels, len(y), th, y]
			kwargs = {'n_experts_init':1} if th == 0.0 else {'n_experts_init':n_experts_init}
			add_results(the_coalition, results, th, args, kwargs)
			pbar.update(1)

	return pd.concat(results, axis=0, ignore_index=True)

thresholds  = np.arange(0.2,1,0.2) # [0.1 * n for n in range(10)] + [1-10**(-n) for n in range(2,16)]

strategy= [AdaptiveAUER(), AdaptiveTop(), AdaptiveRandom(), BaselineAUER(), BaselineTop(), BaselineRandom()]
names = ["Adaptive_1", "Adaptive_2", "Adaptive_3", "Baseline_1", "Baseline_2", "Baseline_3"]

# ============================== For simulated experiment ====================
def gen_simulated_experiment():
	resnet18 = pd.read_csv("../data/resnet18.csv")
	resnet50 = pd.read_csv("../data/resnet50.csv")
	vgg16 = pd.read_csv("../data/vgg16.csv")
	quilt = pd.read_csv("../data/quilt.csv")
	uni = pd.read_csv("../data/uni.csv")
	conch = pd.read_csv("../data/conch.csv")

	y = resnet18["label"].to_numpy()-1
	y_hat = np.vstack([serie["prediction"].to_numpy()-1 for serie in [resnet18, resnet50, vgg16, quilt, uni, conch]])
	n_labels = len(np.unique(y))
	return y, y_hat, n_labels
# ============================================================================

os.makedirs("../data/temp", exist_ok=True)

if __name__ == "__main__":
	SEED = int(sys.argv[1])
	dataset = int(sys.argv[2])
	np.random.seed(SEED)

	if dataset == 0:
		K = 110
		y, y_hat, n_labels = extract_data('../data/WeatherSentiment_amt_filt.csv')
		print(np.unique(y,return_counts=True))
		file_head = "WS_filt_110"
		k_exp = range(1,21)
		fraction = 2/3
	
	elif dataset == 1:
		K = 44
		y, y_hat, n_labels = extract_data('../data/mturk_answers.csv')
		print(np.unique(y,return_counts=True))
		file_head = "MG"
		k_exp = range(1,7)
		fraction = 2/3

	elif dataset == 2:
		K = 6
		y, y_hat, n_labels = gen_simulated_experiment()
		print(np.unique(y,return_counts=True))
		file_head = "GC"
		k_exp = [1, 2, 3, 4, 5, 6]
		fraction = 0.01453

	boot_y, my_experts, T = bootstrap_data(y, y_hat, K, fraction=fraction)

	pbar = tqdm(total=3*(len(k_exp)+len(thresholds)), desc="Simulate thresholds and strategies", leave=False)
	for strat, name in zip(strategy, names):
		if name in ["Baseline_1", "Baseline_2", "Baseline_3"]:
			results = fast_bandit_experiment(boot_y, my_experts, strat, test_baseline=True, n_experts_init=k_exp)
		else:
			results = fast_bandit_experiment(boot_y, my_experts, strat, test_baseline=False, thresholds=thresholds)
		results.to_csv(f"../data/temp/{file_head}_{name}_{SEED}_results.csv")
	pbar.close()
	