import torch
import torch.nn as nn
import torchvision.models as models

def _split_vgg_features_into_blocks(features: nn.Sequential):
    """
    torchvision vgg16.features 를 MaxPool2d 기준으로 5개 conv block으로 분할
    반환: [block1, block2, block3, block4, block5]
    """
    blocks = []
    current_layers = []
    for layer in features:
        current_layers.append(layer)
        if isinstance(layer, nn.MaxPool2d):
            blocks.append(nn.Sequential(*current_layers))
            current_layers = []
    if current_layers:
        blocks.append(nn.Sequential(*current_layers))
    return blocks 


def _get_block_out_channels(block: nn.Sequential):
    """
    block의 마지막 Conv2d의 out_channels 반환
    """
    for m in reversed(list(block.modules())):
        if isinstance(m, nn.Conv2d):
            return m.out_channels
    raise RuntimeError("Conv2d not found in block")


class VGG16_ConcatPooling(nn.Module):
    def __init__(
        self,
        features: nn.Sequential,
        num_classes: int = 10,
    ):
        """
        Args:
            features: torchvision vgg16().features
            num_classes: 최종 클래스 수
        """
        super().__init__()

        blocks = _split_vgg_features_into_blocks(features)


        self.block1 = blocks[0]
        self.block2 = blocks[1]
        self.block3 = blocks[2]
        self.block4 = blocks[3]
        self.block5 = blocks[4]

        in_features = _get_block_out_channels(self.block5)

        # Head: Concat Pooling 
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        cat_features = in_features * 2
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(cat_features),  # 1024
            nn.Dropout(0.5),
            nn.Linear(cat_features, 512),
            nn.ReLU(True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Feature Extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        # Concat Pooling (Avg + Max)
        x_avg = self.avgpool(x)
        x_max = self.maxpool(x)
        
        # [Batch, 512, 1, 1] + [Batch, 512, 1, 1] -> [Batch, 1024, 1, 1]
        x = torch.cat([x_avg, x_max], dim=1)
        
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_model_vgg16(
    num_classes: int = 10,
    pretrained: bool = True,
):
    """
    Args:
        num_classes: 클래스 수
        pretrained: ImageNet 사전학습 사용 여부
    """
    if pretrained:
        # Weights 사용 방식이 최신 버전으로 권장됨
        backbone = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
    else:
        backbone = models.vgg16_bn(weights=None)

    model = VGG16_ConcatPooling(
        features=backbone.features,
        num_classes=num_classes,
    )
    return model


def print_model_structure(model: nn.Module):
    print("\n===== VGG16 + Concat Pooling 구조 요약 =====")
    print("Feature Blocks: 5 Blocks (Standard VGG16)")
    print("\n=== Classifier (Head) ===")
    print(model.classifier)
    print("==========================================\n")

