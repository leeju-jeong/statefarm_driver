import os
import matplotlib.pyplot as plt
from PIL import Image
import glob
import random


def visualize_crops(data_dir='data/', output_dir='outputs/visualizations/', 
                   samples_per_class=3, crop_size=480, random_seed=100):
    """
    데이터 크롭 시각화 함수
    
    Args:
        data_dir (str): 데이터 디렉토리
        output_dir (str): 출력 디렉토리
        samples_per_class (int): 클래스당 샘플 수
        crop_size (int): 크롭 크기
        random_seed (int): 랜덤 시드
    """
    train_dir = os.path.join(data_dir, 'imgs', 'train')
    
    random.seed(random_seed)
    os.makedirs(output_dir, exist_ok=True)
    
    # Crop 위치 정의
    crop_positions = {
        'left': (0, 0),
        'center_left': (40, 0),
        'center': (80, 0),
        'center_right': (120, 0),
        'right': (160, 0),
    }
    
    # 클래스별 이미지 수집
    class_names = {
        'c0': 'normal driving',
        'c1': 'texting - right',
        'c2': 'talking on phone - right',
        'c3': 'texting - left',
        'c4': 'talking on phone - left',
        'c5': 'operating the radio',
        'c6': 'drinking',
        'c7': 'reaching behind',
        'c8': 'hair and makeup',
        'c9': 'talking to passenger'
    }
    
    sample_images = []
    print("샘플링 중...")
    for class_id, class_desc in class_names.items():
        class_dir = os.path.join(train_dir, class_id)
        
        if os.path.exists(class_dir):
            all_images = glob.glob(os.path.join(class_dir, '*.jpg'))
            
            if len(all_images) >= samples_per_class:
                sampled = random.sample(all_images, samples_per_class)
            else:
                sampled = all_images
            
            sample_images.extend(sampled)
            print(f"  {class_id} ({class_desc}): {len(sampled)}개")
    
    print(f"\n총 {len(sample_images)}개 이미지 선택\n")
    
    # Comparison 이미지 생성
    for img_path in sample_images:
        if not os.path.exists(img_path):
            continue
        
        img = Image.open(img_path)
        img_name = os.path.basename(img_path)
        
        # Figure 생성 (1행 6열)
        fig, axes = plt.subplots(1, 6, figsize=(20, 4))
        fig.suptitle(f'{img_name}', fontsize=14)
        
        # 원본
        axes[0].imshow(img)
        axes[0].set_title('Original\n640x480', fontsize=10)
        axes[0].axis('off')
        
        # 5개 crop
        for idx, (pos_name, (left, top)) in enumerate(crop_positions.items()):
            cropped = img.crop((left, top, left + crop_size, top + crop_size))
            axes[idx + 1].imshow(cropped)
            axes[idx + 1].set_title(f'{pos_name}\n({left}, {top})', fontsize=10)
            axes[idx + 1].axis('off')
        
        # 저장
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{img_name[:-4]}_comparison.png')
        plt.savefig(output_path, dpi=120, bbox_inches='tight')
        plt.close()
        
        print(f"✓ {img_name}")
    
    print(f"\n✅ 완료! → {output_dir}")


if __name__ == '__main__':
    visualize_crops()


