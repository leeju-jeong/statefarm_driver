import torch
import torch.nn as nn
import torchvision.models as models


class MobileNetV2_Student(nn.Module):
    def __init__(self, backbone: models.MobileNetV2, num_classes: int = 10):
        super().__init__()
        self.backbone = backbone
        # torchvision MobileNetV2의 classifier[1]이 마지막 Linear
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


def get_model_mobilenet_v2(
    num_classes: int = 10,
    pretrained: bool = True,
):
    """
    Args:
        num_classes: 클래스 수 (예: 10)
        pretrained: ImageNet 사전학습 사용 여부
    """
    if pretrained:
        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
    else:
        backbone = models.mobilenet_v2(weights=None)

    model = MobileNetV2_Student(backbone=backbone, num_classes=num_classes)
    return model


def print_mobilenet_structure(model: MobileNetV2_Student):
    print("\n===== MobileNetV2 Student 구조 요약 =====")
    print(model.backbone)
    print("=================================\n")


if __name__ == "__main__":
    m = get_model_mobilenet_v2(num_classes=10, pretrained=True)
    x = torch.randn(2, 3, 224, 224)  # MobileNet 기본 입력 크기 224
    y = m(x)
    print("input:", x.shape)
    print("output:", y.shape)
    print_mobilenet_structure(m)
