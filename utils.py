import os, cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class ImagePairDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_dir, self.hr_dir = lr_dir, hr_dir
        self.filenames = os.listdir(lr_dir)
        self.to_tensor = transforms.ToTensor()
    def __len__(self): return len(self.filenames)
    def __getitem__(self, idx):
        name = self.filenames[idx]
        lr = Image.open(os.path.join(self.lr_dir, name)).convert('RGB')
        hr = Image.open(os.path.join(self.hr_dir, name)).convert('RGB')
        return self.to_tensor(lr), self.to_tensor(hr)

def calculate_metrics(hr_path, sr_path):
    hr, sr = cv2.imread(hr_path), cv2.imread(sr_path)
    if hr is None or sr is None: return 0,0
    return peak_signal_noise_ratio(hr,sr), structural_similarity(hr,sr,channel_axis=2)
