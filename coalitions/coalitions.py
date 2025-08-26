import numpy as np
from abc import ABC, abstractmethod


class AbstractCoalition(ABC):
    """Abstract definition of a coalition. Coalitions have an expert list and keep track of every expert queries and successes.
       get_coal_label should implement the behavior of the coalition when it attempts to generate a coalitional label.
       main should implement the behavior of the coalition when facing a stream of unlabelled data with an unknown list of agents."""
    def __init__(self, expert_list, query_strategy):
        self.experts = expert_list
        self.exp_queries = np.zeros(len(expert_list))
        self.exp_success = np.zeros(len(expert_list))
        self.query_strategy = query_strategy

    def get_results(self, label, y):
        return int(label == y)
    
    def reset(self):
        self.exp_queries = np.zeros(len(self.experts))
        self.exp_success = np.zeros(len(self.experts))

    @abstractmethod
    def get_coal_label(self, *args):
        pass

    @abstractmethod
    def main(self, *args):
        pass

class VectorizedCoalition(AbstractCoalition):
    def get_coal_label(self, n_experts_init, confidence_thresh):
        """:param n_experts_init: number of experts to query before starting to look at the confidence threshold.
           :param confidence_thresh: confidence threshold needed to submit a label."""
              
        available_experts_idx, trusts = self.query_strategy.select_expert(self.t, self.exp_queries, self.exp_success, self.n_labels)

        soft_labels = np.ones(self.n_labels)

        n_experts_queried=0
        while n_experts_queried < n_experts_init and len(available_experts_idx) > 0:
            top_available_expert = available_experts_idx.pop()
            expert_trust = trusts[top_available_expert]
            expert_label = self.experts[top_available_expert].query_result(self.t)
            
            if expert_label==-1:
                continue
            
            coal_label = self.query_strategy.propose_label(soft_labels, expert_label, expert_trust, self.n_labels)
            self.label_history[top_available_expert, self.t] = expert_label

            n_experts_queried+=1
            self.exp_queries[top_available_expert] += 1

        confidence = self.query_strategy.conf_on_label(soft_labels)
         
        while confidence < confidence_thresh and len(available_experts_idx)>0:
            top_available_expert = available_experts_idx.pop()
            expert_trust = trusts[top_available_expert]
            expert_label = self.experts[top_available_expert].query_result(self.t)
            
            if expert_label==-1:
                continue
            
            coal_label = self.query_strategy.propose_label(soft_labels, expert_label, expert_trust, self.n_labels)
            self.label_history[top_available_expert, self.t] = expert_label

            n_experts_queried+=1
            self.exp_queries[top_available_expert] += 1
            confidence = self.query_strategy.conf_on_label(soft_labels)
    
        trusts[self.exp_queries==0] = np.nan
        self.exp_queries, self.exp_success = self.query_strategy.update_experts_confidence(self.t+1, self.n_labels, self.label_history, self.y, mem=500, n_ops=20)    

        return coal_label, confidence, n_experts_queried

    def main(self, n_labels, T, confidence_threshold, y, n_experts_init=2):
        self.reset()
        self.n_labels = n_labels
        self.y = y
        K = len(self.experts)

        self.label_history = -np.ones((K, T), dtype=int)
        if type(n_experts_init) is int:
            n_experts_init = np.zeros(T, dtype=int)+n_experts_init

        coal_labels, confidences, n_experts = (np.empty(T) for _ in range(3))

        for self.t in range(T):
            coal_labels[self.t], confidences[self.t], n_experts[self.t] = self.get_coal_label(n_experts_init[self.t], confidence_threshold)
        
        return coal_labels, confidences, n_experts, self.exp_queries
