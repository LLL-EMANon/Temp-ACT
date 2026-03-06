import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


class CoordConv2d(nn.Conv2d):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=True,
            padding_mode='zeros'
    ):
        super().__init__(in_channels + 2, out_channels, kernel_size, stride,
                         padding, dilation, groups, bias, padding_mode)

    def forward(self, x):
        b, _, h, w = x.shape
        device, dtype = x.device, x.dtype

        # 生成归一化的坐标网格
        xs = torch.linspace(-1, 1, w, device=device, dtype=dtype)
        ys = torch.linspace(-1, 1, h, device=device, dtype=dtype)

        # 创建网格坐标编码
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        coord = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)

        # 将坐标通道拼接到输入张量上
        x = torch.cat([x, coord], dim=1)
        return super().forward(x)


class ResNet50Conv(nn.Module):
    def __init__(self, input_channel=3, pretrained=False, input_coord_conv=False):
        super().__init__()

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet50(weights=weights)

        # 如果使用 CoordConv2d，则替换第一层卷积；否则，如果输入通道数不是3，则替换为普通卷积
        if input_coord_conv:
            net.conv1 = CoordConv2d(input_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
        elif input_channel != 3:
            net.conv1 = nn.Conv2d(input_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 去掉最后的池化与全连接，只保留到 layer4 的特征图
        self.backbone = nn.Sequential(*list(net.children())[:-2])

    def forward(self, x):
        return self.backbone(x)
