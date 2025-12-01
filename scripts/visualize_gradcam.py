"""
GradCAM 시각화 스크립트
ResNet50 모델의 attention map을 시각화
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms as v2
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.models.resnet import get_model_resnet50
from src.data.dataset import get_transforms

# 설정
DATA_DIR = 'data/'
CSV_FILE = 'data/driver_imgs_list.csv'
CHECKPOINT_DIR = 'checkpoints_resnet50_kfold'
FOLD_NUM = 0
MODEL_PATH = os.path.join(CHECKPOINT_DIR, f'resnet50_fold{FOLD_NUM}_best.pth')
NUM_CLASSES = 10
IMG_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 클래스 이름
CLASS_NAMES = {
    0: 'normal driving',
    1: 'texting - right',
    2: 'talking on phone - right',
    3: 'texting - left',
    4: 'talking on phone - left',
    5: 'operating the radio',
    6: 'drinking',
    7: 'reaching behind',
    8: 'hair and makeup',
    9: 'talking to passenger'
}


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hook 등록
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def generate_cam(self, input_image, target_class=None):
        """GradCAM 생성"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Gradient와 activation 가중 평균
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global Average Pooling of gradients
        weights = torch.mean(gradients, dim=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.detach().cpu().numpy(), output


def get_sample_images(data_dir, csv_file, num_per_class=1):
    """클래스별 샘플 이미지들 로드"""
    df = pd.read_csv(csv_file)
    samples = []
    
    # 각 클래스별로 샘플 수집
    for class_id in range(10):
        classname = f'c{class_id}'
        class_df = df[df['classname'] == classname]
        
        for _, row in class_df.iterrows():
            img_path = os.path.join(data_dir, 'imgs', 'train', row['classname'], row['img'])
            if os.path.exists(img_path):
                samples.append((img_path, row['classname']))
                if len([s for s in samples if s[1] == classname]) >= num_per_class:
                    break
    
    return samples


def visualize_gradcam():
    """GradCAM 시각화"""
    print(f"Device: {DEVICE}")
    print(f"Loading model from: {MODEL_PATH}")
    
    # 모델 로드
    model = get_model_resnet50(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint: Fold {checkpoint.get('fold', FOLD_NUM)}, "
              f"Val Acc: {checkpoint.get('val_acc', 0.0):.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # ResNet50의 마지막 convolutional layer (layer4의 마지막 block)
    # ResNet50_MultiScaleHead는 layer4를 사용하므로 layer4의 마지막 conv layer를 타겟으로
    if hasattr(model.layer4[-1], 'conv3'):
        target_layer = model.layer4[-1].conv3  # ResNet50 bottleneck의 마지막 conv
    else:
        target_layer = model.layer4[-1].conv2  # ResNet50 basic block의 경우
    
    # GradCAM 객체 생성
    gradcam = GradCAM(model, target_layer)
    
    # Transform (validation용 - augmentation 없음)
    transform = get_transforms(IMG_SIZE, mode='val')
    
    # 샘플 이미지 로드 (클래스별 1개씩)
    samples = get_sample_images(DATA_DIR, CSV_FILE, num_per_class=1)
    
    print(f"\nProcessing {len(samples)} images...")
    
    # 출력 디렉토리 생성
    output_dir = f'gradcam_resnet50_fold{FOLD_NUM}'
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, (img_path, classname) in enumerate(samples):
        # 이미지 로드
        img = Image.open(img_path).convert('RGB')
        original_img = np.array(img)
        
        # Transform 적용
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)
        
        # 예측
        with torch.no_grad():
            output = model(input_tensor)
            probs = F.softmax(output, dim=1)
            pred_class = output.argmax(dim=1).item()
            pred_prob = probs[0, pred_class].item()
        
        # 실제 클래스
        true_class = int(classname[1])  # 'c0' -> 0
        
        # GradCAM 생성 (예측된 클래스 기준)
        cam, _ = gradcam.generate_cam(input_tensor, target_class=pred_class)
        
        # CAM을 원본 이미지 크기로 리사이즈
        from scipy.ndimage import zoom
        zoom_factor_h = original_img.shape[0] / cam.shape[0]
        zoom_factor_w = original_img.shape[1] / cam.shape[1]
        cam_resized = zoom(cam, (zoom_factor_h, zoom_factor_w), order=1)
        cam_resized = np.clip(cam_resized, 0, 1)
        
        # Heatmap 생성 (matplotlib colormap 사용)
        jet = plt.cm.get_cmap('jet')
        cam_colored = jet(cam_resized)[:, :, :3]  # RGB만
        cam_colored = (cam_colored * 255).astype(np.uint8)
        
        # 원본 이미지와 overlay
        overlay = (0.6 * original_img.astype(np.float32) + 0.4 * cam_colored.astype(np.float32)).astype(np.uint8)
        
        # 클래스별 개별 시각화
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_img)
        axes[0].set_title(f'Original\nTrue: {classname} ({CLASS_NAMES[true_class]})', 
                         fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title(f'GradCAM Heatmap\nPred: c{pred_class} ({CLASS_NAMES[pred_class]})\nProb: {pred_prob:.3f}', 
                        fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay\nAttention Map', 
                         fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # 클래스별 파일명으로 저장
        output_path = os.path.join(output_dir, f'gradcam_{classname}_{os.path.basename(img_path)}')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  [{idx+1}] {classname} ({CLASS_NAMES[true_class]}): "
              f"True={classname}, Pred=c{pred_class} ({pred_prob:.3f}) -> {output_path}")
    
    print(f"\n✅ GradCAM 시각화 저장 완료: {output_dir}/ 디렉토리")


if __name__ == '__main__':
    print("=" * 60)
    print("GradCAM 시각화 시작")
    print("=" * 60)
    visualize_gradcam()
    print("=" * 60)
    print("시각화 완료!")
    print("=" * 60)

