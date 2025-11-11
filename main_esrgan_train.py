import torch, os
from tqdm import tqdm
from torch import nn, optim
from torch.utils.data import DataLoader
from model.RRDBNet_arch import RRDBNet
from utils import ImagePairDataset
from config_paths import get_dataset_paths

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
paths=get_dataset_paths()
HR_PATH, LR_PATH=paths["train"], paths["train_lr"]

dataset=ImagePairDataset(LR_PATH,HR_PATH)
loader=DataLoader(dataset,batch_size=4,shuffle=True)

model=RRDBNet(3,3,64,23,gc=32).to(device)
criterion=nn.L1Loss()
optimizer=optim.Adam(model.parameters(),lr=1e-4)

print("🚀 Training ESRGAN on BDD100K subset...")
for epoch in range(2): # adjust as needed
    for lr,hr in tqdm(loader):
        lr,hr=lr.to(device),hr.to(device)
        optimizer.zero_grad(); sr=model(lr)
        loss=criterion(sr,hr); loss.backward(); optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(),"model/ESRGAN_BDD100K_trained.pth")
print("✅ Saved model/ESRGAN_BDD100K_trained.pth")
