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
