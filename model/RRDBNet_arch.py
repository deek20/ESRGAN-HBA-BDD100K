import torch
import torch.nn as nn

class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(5):
            in_channels = nf + i * gc
            out_channels = gc if i < 4 else nf
            self.layers.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1))
            if i < 4:
                self.layers.append(nn.LeakyReLU(0.2, True))

    def forward(self, x):
        inputs = x
        for i in range(0, len(self.layers), 2):
            out = self.layers[i](x)
            if i < len(self.layers) - 1:
                out = self.layers[i+1](out)
            x = torch.cat((x, out), 1)
        return inputs + 0.2 * x

class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))

class RRDBNet(nn.Module):
    def __init__(self, in_nc, out_nc, nf, nb, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.RRDB_trunk = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk
        fea = self.lrelu(self.upconv1(torch.nn.functional.interpolate(fea, scale_factor=2)))
        fea = self.lrelu(self.upconv2(torch.nn.functional.interpolate(fea, scale_factor=2)))
        out = self.conv_last(fea)
        return out
