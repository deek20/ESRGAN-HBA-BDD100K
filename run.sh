#!/bin/bash
set -e
echo "============================================"
echo "🚀 ESRGAN + HBA Auto Workflow"
echo "============================================"

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "🎞️ 1️⃣ Generating LR images..."
python prepare_lr_images.py

echo "🧠 2️⃣ Training baseline ESRGAN..."
python main_esrgan_train.py

echo "🎨 3️⃣ Inference for baseline ESRGAN..."
python main_esrgan_infer.py --mode esrgan

echo "🐝 4️⃣ Running HBA optimization..."
python main_esrgan_hba.py > results/hba_log.txt

echo "🎨 5️⃣ Inference for ESRGAN + HBA..."
python main_esrgan_infer.py --mode hba

echo "📊 6️⃣ Comparing ESRGAN vs ESRGAN+HBA..."
python compare_results.py

echo "📦 7️⃣ Zipping results..."
zip -r ESRGAN_HBA_Results.zip results/ model/
echo "✅ Workflow complete! Results → ESRGAN_HBA_Results.zip"
