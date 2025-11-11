import os, platform

def detect_bdd100k_root():
    possible_roots = ["/scratch", "/data", "/home", "D:\\", "E:\\"]
    for root in possible_roots:
        for subdir, _, _ in os.walk(root):
            if "bdd100k" in subdir.lower() and "images" in subdir.lower():
                print(f"✅ Detected dataset at: {subdir}")
                return os.path.abspath(subdir)
    print("⚠️ Could not auto-detect dataset. Set manually if needed.")
    return None

def get_dataset_paths():
    root = detect_bdd100k_root()
    if root is None:
        if platform.system() == "Windows":
            root = "D:\\D Drive Data\\deekshi\\PhD\\ESRGAN-HBA-BDD100K\\BDD100K\\bdd100k\\images"
        else:
            root = "/home/user/BDD100K/images"

    paths = {
        "train_hr": os.path.join(root, "100k", "train"),
        "train_lr": os.path.join(root, "100k", "train_LR"),
        "val_hr": os.path.join(root, "100k", "val"),
        "val_lr": os.path.join(root, "100k", "val_LR"),
    }

    for key, path in paths.items():
        if "lr" in key and not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
    return paths
