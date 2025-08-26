import numpy as np
from abc import ABC, abstractmethod

def find_single_exp_occurence(y_hat):
    single_occurences = (np.sum(y_hat!=-1, axis = 0) <= 1).astype(bool)
    return single_occurences

class AbstractStrategy(ABC):
    @abstractmethod
    def select_expert(self, *args, **kwargs):
        pass
    
    @abstractmethod
    def propose_label(self, *args, **kwargs):
        pass

    @abstractmethod
    def conf_on_label(self, *args, **kwargs):
        pass
    
    @abstractmethod
    def update_experts_confidence(self, *args, **kwargs):
        pass

class AbstractAdaptive(AbstractStrategy):
    def propose_label(self, soft_labels, expert_label, expert_trust, n_labels):
        # if an error is made, its probablity is uniformly spread across the wrong labels
        uniform_error_probability = (1-expert_trust)/(n_labels-1)

        soft_labels[expert_label] *= expert_trust / uniform_error_probability
        soft_labels *= uniform_error_probability

        selected_label = np.argmax(soft_labels)
        return selected_label    
    
    def conf_on_label(self, label_votes):
        return np.max(label_votes)/np.sum(label_votes)

    def update_experts_confidence(self, T, n_labels, y_hat, y, prior=None, mem=None, tol=1e-3, n_ops=10):
        n=0
        dist = np.inf
        K = y_hat.shape[0]
        
        # compute the size of the segment to work with
        mem = T if mem is None else min(T,mem)

        #isolate the segment of y_hat to work with (the mem last points)
        slice_of_interest = slice(T - mem, T)
        y_hat_mem = y_hat[...,slice_of_interest]
        y_hat_mem = y_hat_mem[...,~find_single_exp_occurence(y_hat_mem)]

        # compute how many times each expert has been queried in the mem last points
        n_queries = np.sum(y_hat_mem!=-1, axis=1, dtype=int)

        trusts = prior if prior is not None else np.ones(K)/n_labels * 1.1
        soft_votes = np.empty((mem, n_labels))
        all_labels = np.arange(n_labels)

        if y_hat_mem.shape[1] > 0:
            while n < n_ops and dist > tol:
                old_trusts = trusts.copy()

                # Expectation step: compute the WMV supposing that the expert trusts are correct
                soft_votes[:] = 1
                for t in range(y_hat_mem.shape[1]):
                    for k in range(K):
                        curr_label = y_hat_mem[k,t]
                        if curr_label!=-1:
                            soft_votes[t, curr_label] *= trusts[k]
                            soft_votes[t, all_labels!=curr_label] *= (1-trusts[k])/(n_labels-1)
                
                soft_votes /= np.sum(soft_votes, axis=1, keepdims=True)

                # Maximization step: compute the expert trusts supposing that the WMV is correct
                trusts[:] = 0
                for t in range(y_hat_mem.shape[1]):
                    for k in range(K):
                        curr_label = y_hat_mem[k,t]
                        if curr_label!=-1:
                            trusts[k] += soft_votes[t, curr_label]
                        
                trusts /= (n_queries + 1e-4)

                # Update stopping conditions
                dist = np.sqrt(np.linalg.norm(old_trusts-trusts))/K
                n+=1

        n_success = trusts*(n_queries + 1e-4)

        return n_queries, n_success
      
class AbstractBaseline(AbstractAdaptive):
    pass

def _AUER_expert_selection(t, all_queries, all_success, n_labels):
    # Compute confidence interval radius
    trusts = (all_success + 1) / (all_queries + 2)
    trusts[all_queries==0] = 1/n_labels + 1e-4
    cir = trusts + np.sqrt(8*np.log(t+1)/(all_queries+1e-10))
    cir[all_queries==0] =  np.inf

    priority = np.argsort(cir)
    return list(priority), trusts

def _greedy_expert_selection(_, all_queries, all_success, n_labels):
    trusts = (all_success + 1) / (all_queries + 2)
    trusts[all_queries==0] = 1/n_labels + 1e-4
    cir = trusts.copy()
    cir[all_queries==0] =  np.inf

    priority = np.argsort(cir)
    return list(priority), trusts

def _thompson_sampling_expert_selection(_, all_queries, all_success, n_labels):
    trusts = (all_success + 1) / (all_queries + 2)
    trusts[all_queries==0] = 1/n_labels + 1e-4

    alpha = all_success + 1
    beta = all_queries - all_success + 1

    sampled_values = np.random.beta(alpha, beta)

    sampled_values[all_queries == 0] = np.inf

    priority = np.argsort(sampled_values)
    
    return list(priority), trusts

def _random_expert_selection(_, all_queries, all_success, n_labels):
    trusts = (all_success + 1) / (all_queries + 2)
    trusts[all_queries==0] = 1/n_labels + 1e-4

    priority = np.random.choice(list(range(len(all_queries))), len(all_queries), replace=False)
    return list(priority), trusts

class BaselineAUER(AbstractBaseline):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _AUER_expert_selection(t, all_queries, all_success, n_labels)
    
class AdaptiveAUER(AbstractAdaptive):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _AUER_expert_selection(t, all_queries, all_success, n_labels)
    
class BaselineTop(AbstractBaseline):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _greedy_expert_selection(t, all_queries, all_success, n_labels)
    
class AdaptiveTop(AbstractAdaptive):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _greedy_expert_selection(t, all_queries, all_success, n_labels)
    
class BaselineRandom(AbstractBaseline):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _random_expert_selection(t, all_queries, all_success, n_labels)
    
class AdaptiveRandom(AbstractAdaptive):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _random_expert_selection(t, all_queries, all_success, n_labels)

class BaselineThompson(AbstractBaseline):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _thompson_sampling_expert_selection(t, all_queries, all_success, n_labels)
    
class AdaptiveThompson(AbstractAdaptive):
    def select_expert(self,t, all_queries, all_success, n_labels):
        return _thompson_sampling_expert_selection(t, all_queries, all_success, n_labels)