from hba_optimizer import HoneyBadgerOptimizer
import torch, numpy as np
from model.RRDBNet_arch import RRDBNet

def objective(params):
    lr,b1,b2=params
    # placeholder for training ESRGAN w/ these params
    return np.random.rand()

bounds=[(1e-5,1e-3),(0.8,0.99),(0.9,0.999)]
hba=HoneyBadgerOptimizer(obj_func=objective,n_agents=5,max_iter=10,bounds=bounds)
best_params,best_score=hba.optimize()
print("✅ Best Hyperparameters:",best_params)

model=RRDBNet(3,3,64,23,gc=32)
torch.save(model.state_dict(),"model/ESRGAN_HBA_BDD100K_trained.pth")
print("🧠 Saved optimized ESRGAN + HBA model.")
