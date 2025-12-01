import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50_ConcatPooling(nn.Module):
    def __init__(
        self,
        backbone: models.ResNet,
        num_classes: int = 10,
    ):
        """
        Args:
            backbone: torchvision ResNet50 모델
            num_classes: 최종 클래스 수
        """
        super().__init__()
        
        # ResNet50 feature extractor
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        
        # ResNet50의 마지막 feature map 채널 수는 2048
        in_features = 2048
        
        # Head: Concat Pooling (Avg + Max)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool_head = nn.AdaptiveMaxPool2d((1, 1))
        cat_features = in_features * 2
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(cat_features),
            nn.Dropout(0.5),
            nn.Linear(cat_features, 512),
            nn.ReLU(True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Feature Extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Concat Pooling
        x_avg = self.avgpool(x)
        x_max = self.maxpool_head(x)
        x = torch.cat([x_avg, x_max], dim=1)
        
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class ResNet50_MultiScaleHead(nn.Module):
    def __init__(self, backbone: models.ResNet, num_classes: int = 10, feat_dim: int = 512):
        super().__init__()

        # stem
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        # backbone layers
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # layer3: 1024ch, layer4: 2048ch
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        in_features = 1024 + 2048  # concat(layer3, layer4) pooled
        self.fc = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(0.5),
            nn.Linear(in_features, feat_dim), #3072 -> 512
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(feat_dim),
            nn.Dropout(0.5),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x3 = self.layer3(x)   # (B, 1024, H3, W3)
        x4 = self.layer4(x3)  # (B, 2048, H4, W4)

        # Global AvgPool for each
        x3_p = self.avgpool(x3).flatten(1)  # (B, 1024)
        x4_p = self.avgpool(x4).flatten(1)  # (B, 2048)

        feat = torch.cat([x3_p, x4_p], dim=1)  # (B, 3072)
        out = self.fc(feat) # (B, num_classes)
        return out





def get_model_resnet50(
    num_classes: int = 10,
    pretrained: bool = True,
):
    """
    Args:
        num_classes: 클래스 수
        pretrained: ImageNet 사전학습 사용 여부
    """
    if pretrained:
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )
    else:
        backbone = models.resnet50(weights=None)

    model = ResNet50_MultiScaleHead(
        backbone=backbone,
        num_classes=num_classes,
    )
    return model


def print_model_structure(model: nn.Module):
    print("\n===== ResNet50 + Concat Pooling 구조 요약 =====")
    print("Feature Blocks: ResNet50 Layers")
    print("\n=== Classifier (Head) ===")
    print(model.classifier)
    print("==========================================\n")


if __name__ == "__main__":
    m = get_model_resnet50(num_classes=10, pretrained=True)
    x = torch.randn(2, 3, 224, 224)
    y = m(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print_model_structure(m)

