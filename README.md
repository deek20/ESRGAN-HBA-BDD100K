# ESRGAN + HBA for BDD100K

Automatic pipeline for image super-resolution using ESRGAN optimized by the Honey Badger Algorithm (HBA).

## Features
- Auto-detects BDD100K dataset
- Generates LR images
- Trains ESRGAN baseline and HBA-optimized ESRGAN
- Computes PSNR/SSIM for both
- Exports comparison summary and zipped results

## Run
```bash
chmod +x run.sh
./run.sh

📦 Dataset Setup (BDD100K)

This project uses the BDD100K Dataset
 —
the largest and most diverse open driving video dataset developed by Berkeley DeepDrive.

🔗 Official Download Links

You can download the dataset directly from the official BDD100K site:

👉 https://bdd-data.berkeley.edu/

Or access the open mirrors:

Images (100K):
https://opendatalab.com/OpenDataLab/BDD100K-images/download

Videos (optional, not required for this project):
https://opendatalab.com/OpenDataLab/BDD100K-videos/download

📂 Expected Folder Structure

Once extracted, your folder should look like this:

BDD100K/
 └── bdd100k/
      └── images/
           ├── 100k/
           │   ├── train/
           │   ├── val/
           │   ├── train_LR/   ← created automatically by prepare_lr_images.py
           │   └── val_LR/     ← created automatically by prepare_lr_images.py

⚙️ Automatic Dataset Detection

You do not need to edit any dataset paths in the code.

The file config_paths.py automatically detects your dataset location across both Windows and Linux systems.

System	Example Path	Detection
🪟 Windows	D:\D Drive Data\deekshi\PhD\ESRGAN-HBA-BDD100K\BDD100K\bdd100k\images	✅ Auto-detected
🐧 Linux (Workstation)	/scratch/deekshi/BDD100K/bdd100k/images	✅ Auto-detected
⚠️ Note

Please do not upload the BDD100K dataset to GitHub — it’s very large (tens of GB) and protected by a license.

The repository is configured to use your local copy of the dataset automatically.

The LR folders (train_LR, val_LR) are created automatically the first time you run:

python prepare_lr_images.py

✅ Summary
Task	Command	Result
Generate LR datasets	python prepare_lr_images.py	Creates train_LR and val_LR
Train ESRGAN	python main_esrgan_train.py	Saves baseline model
Train ESRGAN + HBA	python main_esrgan_hba.py	Saves optimized model
Inference	python main_esrgan_infer.py --mode hba	Generates super-resolved images
Compare results	python compare_results.py	Saves PSNR/SSIM summary
