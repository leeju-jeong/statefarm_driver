import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.resnet import get_model_resnet50
from src.data.dataset import TestDataset, get_transforms

DATA_DIR = '/root/statefarm_driver_detection/data'
SAMPLE_SUBMISSION = '/root/statefarm_driver_detection/data/sample_submission.csv'

NUM_CLASSES = 10
BATCH_SIZE = 64
IMG_SIZE = 224
N_FOLDS = 5

CHECKPOINT_DIR = '/root/statefarm_driver_detection/checkpoints_resnet50_kfold'
OUTPUT_DIR = 'outputs/'

MODEL_PATHS = [
    os.path.join(CHECKPOINT_DIR, f'resnet50_fold{i}_best.pth')
    for i in range(N_FOLDS)
]


if __name__ == '__main__':
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'resnet50_submission_kfold_ensemble.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for path in MODEL_PATHS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
    
    test_transform = get_transforms(IMG_SIZE, mode='test')
    
    sample_sub = pd.read_csv(SAMPLE_SUBMISSION)
    img_list = sample_sub['img'].tolist()
    
    test_dataset = TestDataset(DATA_DIR, img_list, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )
    
    models = []
    for fold_idx, model_path in enumerate(MODEL_PATHS):
        model = get_model_resnet50(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
        
        checkpoint = torch.load(model_path, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        models.append(model)
    
    all_predictions = []
    
    for model in models:
        fold_predictions = []
        
        with torch.no_grad():
            for images, names in tqdm(test_loader, desc='Predicting', leave=False):
                images = images.to(DEVICE)
                outputs = model(images)
                probs = F.softmax(outputs, dim=1)
                fold_predictions.append(probs.cpu())
        
        fold_predictions = torch.cat(fold_predictions, dim=0).numpy()
        all_predictions.append(fold_predictions)
    
    ensemble_predictions = np.mean(all_predictions, axis=0)
    
    EPS = 1e-15
    ensemble_predictions = np.clip(ensemble_predictions, EPS, 1 - EPS)
    
    for i in range(NUM_CLASSES):
        sample_sub[f'c{i}'] = ensemble_predictions[:, i]
    
    sample_sub.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to: {OUTPUT_FILE}")
