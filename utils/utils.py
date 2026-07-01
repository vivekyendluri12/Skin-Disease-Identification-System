import os, random, json
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type=="cuda" else ""))
    return device

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Convert numpy types for JSON serialization
    def convert(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=convert)

def load_json(path):
    with open(path) as f:
        return json.load(f)
