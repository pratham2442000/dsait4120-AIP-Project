from torch import nn

class ChannelAttention(nn.Module):

    """"
    Applies channel-wise attention to a
    """

    def __init__(self, in_channels, reduction_ratio=2):
        super(ChannelAttention, self).__init__()
        self.channels = in_channels
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        # input shape: [B, C, H, W]
        pooled = nn.AdaptiveAvgPool2d(1)(x)
        pooled = pooled.view(pooled.size(0), pooled.size(1))

        fc1 = nn.Linear(self.channels, self.channels // self.reduction_ratio, bias=False)
        fc2 = nn.Linear(self.channels // self.reduction_ratio, self.channels, bias=False)

        result = fc1(pooled)
        result = nn.ReLU(inplace=True)(result)
        result = fc2(result)
        result = nn.ReLU(inplace=True)(result)
        result = nn.Sigmoid()(result)

        # final shape: [B, C, H, W]
        return x * result.view(result.shape[0], result.shape[1], 1, 1).expand_as(x)