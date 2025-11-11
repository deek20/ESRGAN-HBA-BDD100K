import os, torch, argparse
from PIL import Image
from torchvision import transforms
from model.RRDBNet_arch import RRDBNet
from utils import calculate_metrics
from config_paths import get_dataset_paths

parser=argparse.ArgumentParser()
parser.add_argument("--mode",type=str,default="esrgan",help="esrgan or hba")
args=parser.parse_args(); MODE=args.mode.lower()

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
paths=get_dataset_paths(); HR_PATH,LR_PATH=paths["val_hr"],paths["val_lr"]

model_path="model/ESRGAN_BDD100K_trained.pth" if MODE=="esrgan" else "model/ESRGAN_HBA_BDD100K_trained.pth"
OUTPUT_PATH=f"results/ESRGAN_HBA" if MODE=="hba" else "results/ESRGAN"
os.makedirs(OUTPUT_PATH,exist_ok=True)

model=RRDBNet(3,3,64,23,gc=32)
model.load_state_dict(torch.load(model_path,map_location=device))
model.eval().to(device)

to_tensor,to_pil=transforms.ToTensor(),transforms.ToPILImage()
print(f"🚀 Generating SR images using {MODE.upper()}...")

for fname in os.listdir(LR_PATH):
    if fname.lower().endswith(('.jpg','.png')):
        img=Image.open(os.path.join(LR_PATH,fname)).convert('RGB')
        lr=to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad(): sr=model(lr)
        to_pil(sr.squeeze().cpu()).save(os.path.join(OUTPUT_PATH,fname))

metrics_file=os.path.join(OUTPUT_PATH,"metrics.txt")
with open(metrics_file,"w") as f:
    for fname in os.listdir(OUTPUT_PATH):
        if not fname.lower().endswith(('.jpg','.png')): continue
        hr,sr=os.path.join(HR_PATH,fname),os.path.join(OUTPUT_PATH,fname)
        psnr,ssim=calculate_metrics(hr,sr); f.write(f"{fname}: PSNR={psnr:.2f}, SSIM={ssim:.4f}\n")
print(f"📊 Metrics saved → {metrics_file}")
