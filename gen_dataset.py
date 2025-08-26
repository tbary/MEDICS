import numpy as np
import pandas as pd

np.random.seed(0)

n_classes = 5
K = 20
T=750

gold_label = np.random.randint(0, n_classes, size=T)
difficulty = np.random.random(size=T)

def make_switch_matrix(n_classes, bias = 0.7):
    switch_matrix = np.random.beta(1/bias, bias, size=(n_classes, n_classes))
    np.fill_diagonal(switch_matrix,0)
    switch_matrix /= switch_matrix.sum(axis=1, keepdims=True)
    return switch_matrix

def get_labels(gold_label, difficulty, skill, switch_matrix):
    labels = gold_label.copy()
    wrong_labels = labels[difficulty>skill]

    vec_func = np.vectorize(lambda label: np.random.choice(n_classes, p=switch_matrix[label]))
    replacement_labels = vec_func(wrong_labels)

    labels[difficulty>skill] = replacement_labels
    return labels

def get_accuracy(gold_label, labels):
    return np.mean(gold_label==labels, axis= 1)

def gen_exp_answers(gold_label, difficulty, skill, bias):
    switch_matrix = make_switch_matrix(n_classes, bias=bias)
    labels = get_labels(gold_label, difficulty, skill, switch_matrix)
    return labels

def gen_coal_answers(gold_label, difficulty, skill_array, bias_array):
    labels_array = np.array([gen_exp_answers(gold_label, difficulty, skill, bias) for skill, bias in zip(skill_array, bias_array)])
    return labels_array

def save_dataset(gold_label, labels):
    task_id = np.array([f"task_{i}" for i in range(T)])
    worker_id = np.array([f"worker_{i}" for i in range(K)])

    data_dic = dict(zip(worker_id, labels))
    data_dic["taskID"] = task_id
    data_dic["gold_label"] = gold_label

    df = pd.DataFrame(data_dic)
    df = pd.melt(df, id_vars=["taskID", "gold_label"], var_name="workerID", value_name="label")

    df.to_csv("../data/test.csv", index=False, sep=";")


skill_array = np.random.beta(2,2, size=K)
bias_array = np.clip(np.random.normal(0.5,0.3, size=K), a_min=1e-4, a_max=None)

labels = gen_coal_answers(gold_label, difficulty, skill_array, bias_array)

print(bias_array)
print(get_accuracy(gold_label, labels))
save_dataset(gold_label, labels)