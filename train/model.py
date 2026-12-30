"""Depthwise-separable CNN. Input (N, 1, 40 mels, 151 frames) -> [neg, pos] logits."""
from torch import nn


def conv_bn_relu(c_in, c_out, kernel, stride=1, padding=0, groups=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


class DSBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn_relu(c_in, c_in, 3, stride, 1, groups=c_in),
            conv_bn_relu(c_in, c_out, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DSCNN(nn.Module):
    # Widening channels give ~47K parameters.
    def __init__(self):
        super().__init__()
        self.stem = conv_bn_relu(1, 64, (10, 4), stride=(2, 2), padding=(5, 1))
        self.blocks = nn.Sequential(
            DSBlock(64, 64),
            DSBlock(64, 96, stride=2),
            DSBlock(96, 128),
            DSBlock(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        return self.head(self.pool(self.blocks(self.stem(x))).flatten(1))
