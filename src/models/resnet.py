import timm
from torch import nn

from .base import Classifier

LUNIT_RESNET50 = "hf-hub:1aurent/resnet50.lunit_mocov2"


class ResNet50(Classifier):
    """ResNet-50 (He et al., 2016) pretrained with MoCo v2 on histology patches by Lunit
    (Kang et al., 2023), the timm port of 1aurent on Hugging Face. Frozen by default, so
    only the linear head is trained.

    Normalised with the mean/std of the port's timm config (ImageNet's); Lunit publishes none.
    timm's ResNet uses torchvision's layer names (conv1, bn1, layer1-4), so Grad-CAM hooks
    layer4 and the randomisation check finds its stages.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True, freeze: bool = True, head_hidden: int = 0):
        backbone = timm.create_model(LUNIT_RESNET50, pretrained=pretrained, num_classes=0)
        cfg = backbone.pretrained_cfg
        super().__init__(backbone, backbone.num_features, num_classes, cfg["mean"], cfg["std"], freeze, head_hidden)

    @property
    def cam_layer(self) -> nn.Module:
        return self.backbone.layer4
