import torch
import torch.nn as nn
import torchvision.models as models
import src.models.cbam as cbam


def _split_vgg_features_into_blocks(features: nn.Sequential):
    """
    torchvision vgg19.features 를 MaxPool2d 기준으로 5개 conv block으로 분할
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
    return blocks  # vgg19에서도 block은 5개


def _get_block_out_channels(block: nn.Sequential):
    """
    block의 마지막 Conv2d의 out_channels 반환
    """
    for m in reversed(list(block.modules())):
        if isinstance(m, nn.Conv2d):
            return m.out_channels
    raise RuntimeError("Conv2d not found in block")


class VGG19_CBAM_Blocks(nn.Module):
    def __init__(
        self,
        features: nn.Sequential,
        num_classes: int = 10,
        cbam_blocks=(False, False, False, False,False),
    ):
        """
        Args:
            features: torchvision vgg19().features
            num_classes: 최종 클래스 수
            cbam_blocks: 각 block 뒤 CBAM 적용 여부 (5개)
        """
        super().__init__()

        blocks = _split_vgg_features_into_blocks(features)
        assert len(blocks) >= 5, f"Expected 5 blocks, got {len(blocks)}"

        self.block1 = blocks[0]
        self.block2 = blocks[1]
        self.block3 = blocks[2]
        self.block4 = blocks[3]
        self.block5 = blocks[4]

        self.cbam_blocks = cbam_blocks
        self.cbam1 = cbam.CBAM(_get_block_out_channels(self.block1)) if cbam_blocks[0] else None
        self.cbam2 = cbam.CBAM(_get_block_out_channels(self.block2)) if cbam_blocks[1] else None
        self.cbam3 = cbam.CBAM(_get_block_out_channels(self.block3)) if cbam_blocks[2] else None
        self.cbam4 = cbam.CBAM(_get_block_out_channels(self.block4)) if cbam_blocks[3] else None
        self.cbam5 = cbam.CBAM(_get_block_out_channels(self.block5)) if cbam_blocks[4] else None

        # # VGG19 마지막 특성맵 채널은 512
        # self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # # # classifier는 VGG19와 같은 구조 유지
        # # self.classifier = nn.Sequential(
        # #     nn.Linear(512 * 7 * 7, 4096),
        # #     nn.ReLU(True),
        # #     nn.Dropout(),
        # #     nn.Linear(4096, 4096),
        # #     nn.ReLU(True),
        # #     nn.Dropout(),
        # #     nn.Linear(4096, num_classes),
        # # )

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256,),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Dropout(0.6),
            nn.Linear(256, num_classes),
        )
        

    def forward(self, x):
        x = self.block1(x)
        if self.cbam1 is not None:
            x = self.cbam1(x)

        x = self.block2(x)
        if self.cbam2 is not None:
            x = self.cbam2(x)

        x = self.block3(x)
        if self.cbam3 is not None:
            x = self.cbam3(x)

        x = self.block4(x)
        if self.cbam4 is not None:
            x = self.cbam4(x)

        x = self.block5(x)
        if self.cbam5 is not None:
            x = self.cbam5(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_model_vgg19(
    num_classes: int = 10,
    pretrained: bool = True,
    cbam_blocks=(False, False, False, False, False),
):
    """
    Args:
        num_classes: 클래스 수
        pretrained: ImageNet 사전학습 사용 여부
        cbam_blocks: 각 block 뒤 CBAM 적용 여부
    """
    if pretrained:
        backbone = models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1)
    else:
        backbone = models.vgg19_bn(weights=None)

    model = VGG19_CBAM_Blocks(
        features=backbone.features,
        num_classes=num_classes,
        cbam_blocks=cbam_blocks,
    )
    return model


def print_vgg_cbam_structure(model: VGG19_CBAM_Blocks):
    print("\n===== VGG19 + CBAM 구조 요약 =====")
    print(f"CBAM blocks flags (block1~5): {model.cbam_blocks}\n")

    for i in range(1, 6):
        block = getattr(model, f"block{i}")
        cbam_module = getattr(model, f"cbam{i}")
        print(f"[Block {i}]")
        print(block)
        print(f"  └─ CBAM: {'ON' if cbam_module is not None else 'OFF'}\n")

    print("=== Classifier ===")
    print(model.classifier)
    print("=================================\n")


if __name__ == "__main__":
    m = get_model_vgg19(num_classes=10, pretrained=True,
                  cbam_blocks=(False, False,False,False,False))
    x = torch.randn(2, 3, 480, 480)
    y = m(x)
    print("input:", x.shape)
    print("output:", y.shape)

    print_vgg_cbam_structure(m)
