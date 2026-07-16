import torch
from torch import nn

try:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
except ImportError:  # torchvision < 0.13
    MobileNet_V3_Small_Weights = None
    from torchvision.models import mobilenet_v3_small


class CornerNet(nn.Module):
    """Regress four normalized plate corners: LT, RT, RB, LB."""

    def __init__(self, pretrained_backbone=False, dropout=0.2):
        super().__init__()
        if MobileNet_V3_Small_Weights is None:
            backbone = mobilenet_v3_small(pretrained=pretrained_backbone)
        else:
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
            backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        # Preserve a small spatial grid. Global 1x1 pooling would discard the
        # position information required by coordinate regression.
        self.pool = nn.AdaptiveAvgPool2d((2, 5))
        self.fc = nn.Sequential(
            nn.Linear(576 * 2 * 5, 256),
            nn.Hardswish(),
            nn.Dropout(dropout),
            nn.Linear(256, 8),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
