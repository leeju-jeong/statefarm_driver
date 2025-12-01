import torch
import torch.nn as nn
import torchvision.models as models
import warnings


class GoogLeNet_ConcatPooling(nn.Module):
    def __init__(
        self,
        backbone: models.GoogLeNet,
        num_classes: int = 10,
    ):
        """
        Args:
            backbone: torchvision GoogLeNet 모델
            num_classes: 최종 클래스 수
        """
        super().__init__()
        
        # GoogLeNet feature extractor
        self.conv1 = backbone.conv1
        self.maxpool1 = backbone.maxpool1
        self.conv2 = backbone.conv2
        self.conv3 = backbone.conv3
        self.maxpool2 = backbone.maxpool2
        
        self.inception3a = backbone.inception3a
        self.inception3b = backbone.inception3b
        self.maxpool3 = backbone.maxpool3
        
        self.inception4a = backbone.inception4a
        self.inception4b = backbone.inception4b
        self.inception4c = backbone.inception4c
        self.inception4d = backbone.inception4d
        self.inception4e = backbone.inception4e
        self.maxpool4 = backbone.maxpool4
        
        self.inception5a = backbone.inception5a
        self.inception5b = backbone.inception5b
        
        # Head: Concat Pooling (Avg + Max)
        in_features = 1024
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
        x = self.maxpool1(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)
        
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)
        
        x = self.inception5a(x)
        x = self.inception5b(x)
        
        # Concat Pooling
        x_avg = self.avgpool(x)
        x_max = self.maxpool(x)
        x = torch.cat([x_avg, x_max], dim=1)
        
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_model_googlenet(
    num_classes: int = 10,
    pretrained: bool = True,
):
    """
    Args:
        num_classes: 클래스 수
        pretrained: ImageNet 사전학습 사용 여부
    """
    if pretrained:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="auxiliary heads in the pretrained googlenet model")
            backbone = models.googlenet(
                weights=models.GoogLeNet_Weights.IMAGENET1K_V1,
                aux_logits=True,
                transform_input=False
            )
    else:
        backbone = models.googlenet(
            weights=None,
            aux_logits=False,
            transform_input=False
        )

    model = GoogLeNet_ConcatPooling(
        backbone=backbone,
        num_classes=num_classes,
    )
    return model


def print_model_structure(model: nn.Module):
    print("\n===== GoogLeNet + Concat Pooling 구조 요약 =====")
    print("Feature Blocks: GoogLeNet Inception Modules")
    print("\n=== Classifier (Head) ===")
    print(model.classifier)
    print("==========================================\n")


if __name__ == "__main__":
    m = get_model_googlenet(num_classes=10, pretrained=True)
    x = torch.randn(2, 3, 224, 224)
    y = m(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print_model_structure(m)

