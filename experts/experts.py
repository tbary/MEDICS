import numpy as np
import pandas as pd
from abc import ABC, abstractmethod

class AbstractExpert(ABC):
    """Abstract definition of an expert. Experts have an index to be identified and keep count of the number of queries received.
       The abstract method "query_result" must implement the behavior of the expert when asked to provide a label."""
    def __init__(self, k):
        self._index = k
        self.n_queries = 0

    @abstractmethod
    def query_result(self, *args, **kwargs):
        pass    

    @property
    def index(self):
        return self._index 

    def reset(self, n_queries=0):
        self.n_queries = n_queries

    def __str__(self):
        return f"Expert #{self._index} ({self.n_queries} queries)"
    
    def __repr__(self):
        return self.__str__()

class VectorizedExpert(AbstractExpert):
    """Wrapper around the data collected from experts. p_k is the estimated probability to provide a correct label and y_hat is the vector of label collected."""
    def __init__(self, k, p_k, y_hat):
        super().__init__(k)
        self.p_k = p_k
        self.y_hat = y_hat 

    def query_result(self, t):
        answer =  self.y_hat[t]
        if answer!=-1:
            self.n_queries += 1
        return answer  

def bootstrap_data(y, y_hat, K, fraction=2/3):
    """Takes a fraction of the provided multiexpert dataset and generates its experts.
       :param y: array containing the ground truth labels
       :param y_hat: 2D array containing the crowdsourced labels, with the different experts on the first axis, and the different elements to label on the second.
       :param K: number of experts in the final coalition. Takes the K most active experts from the sampled dataset.
       :param fraction: fraction of the dataset that is sampled."""
    
    T = len(y)
    boot_T = int(T*fraction)
    
    check = False
    while not check:
        shuffler = np.random.choice(list(range(T)), boot_T, replace=False)
        boot_y = y[shuffler]
        boot_y_hat = y_hat[...,shuffler]
        # Ensure that at least K experts annotate at least one image
        check = np.sum(np.any(boot_y_hat != 0, axis = 1)) >= K        

    n_queries = np.sum(boot_y_hat!=-1, axis=1, dtype=int)
    n_success = np.sum(boot_y_hat== boot_y, axis=1, dtype=int)
    
    # Keep the K most active experts.
    keep = np.argsort(-n_queries)[:K]
    np.random.shuffle(keep)

    y_hat = boot_y_hat[keep,...]
    n_success = n_success[keep]
    n_queries = n_queries[keep]
    
    p = n_success/(n_queries+1e-6)
    p[n_queries==0]=np.NAN

    my_experts = [VectorizedExpert(k, p_k, y_hat_k) for k, p_k, y_hat_k in zip(range(K), p, y_hat)]

    return boot_y, my_experts, boot_T

def extract_data(path):
    """extracts the relevent data from the csv located in path"""
    my_dataset = pd.read_csv(path, sep=';')

    experts = pd.unique(my_dataset['workerID'])
    K_all = len(experts)
    exp_idx = dict(zip(experts,range(K_all)))
    
    requests = pd.unique(my_dataset['taskID'])
    T = len(requests)

    n_labels = len(pd.unique(my_dataset['gold_label']))
    
    y = np.array(my_dataset.drop_duplicates(subset=['taskID'])['gold_label'], dtype=int)
    y_hat = -np.ones((K_all,T), dtype=int)
    
    for t in range(T):
        req = requests[t]
        for _, entry in my_dataset.loc[my_dataset['taskID']==req].iterrows():
            y_hat[exp_idx[entry['workerID']],t]=entry['label']

    return y, y_hat, n_labels
