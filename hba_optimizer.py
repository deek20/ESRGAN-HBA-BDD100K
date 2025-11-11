import numpy as np, random

class HoneyBadgerOptimizer:
    def __init__(self, obj_func, n_agents=10, max_iter=50, bounds=None):
        self.obj_func=obj_func; self.n_agents=n_agents; self.max_iter=max_iter; self.bounds=bounds
    def optimize(self):
        dim=len(self.bounds)
        agents=np.random.uniform([b[0] for b in self.bounds],[b[1] for b in self.bounds],(self.n_agents,dim))
        fitness=np.array([self.obj_func(a) for a in agents])
        best_idx=np.argmin(fitness); best, best_f=agents[best_idx], fitness[best_idx]
        for t in range(self.max_iter):
            C=np.exp(-t/self.max_iter)
            for i in range(self.n_agents):
                r=np.random.rand(dim)
                if random.random()>0.5:
                    agents[i]+=C*(r*(best-agents[i]))
                else:
                    agents[i]-=C*(r*(best-agents[i]))
                agents[i]=np.clip(agents[i],[b[0] for b in self.bounds],[b[1] for b in self.bounds])
            fitness=np.array([self.obj_func(a) for a in agents])
            if np.min(fitness)<best_f:
                best_idx=np.argmin(fitness); best, best_f=agents[best_idx], fitness[best_idx]
            print(f"Iter {t+1}/{self.max_iter} | Best Fitness: {best_f:.4f}")
        return best, best_f
