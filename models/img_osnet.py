from torch import nn
from torch.nn import init
from models.utils import pooling
from models.osnet import osnet_x1_0, osnet_x0_5

_VARIANTS = {'osnet_x1_0': osnet_x1_0, 'osnet_x0_5': osnet_x0_5}


class OSNetReID(nn.Module):
    """OSNet gövdesi + Simple-CCReID ile aynı havuzlama/BN başlığı."""
    def __init__(self, config, **kwargs):
        super().__init__()
        self.base = _VARIANTS[config.MODEL.NAME](num_classes=1000, pretrained=True)
        # Kullanılmayan katmanları kaldır (çoklu GPU eğitiminde hata vermesin)
        self.base.global_avgpool = nn.Identity()
        self.base.fc = nn.Identity()
        self.base.classifier = nn.Identity()

        name = config.MODEL.POOLING.NAME
        if name == 'avg':
            self.globalpooling = nn.AdaptiveAvgPool2d(1)
        elif name == 'max':
            self.globalpooling = nn.AdaptiveMaxPool2d(1)
        elif name == 'gem':
            self.globalpooling = pooling.GeMPooling(p=config.MODEL.POOLING.P)
        elif name == 'maxavg':
            self.globalpooling = pooling.MaxAvgPooling()
        else:
            raise KeyError("Invalid pooling: '{}'".format(name))

        self.bn = nn.BatchNorm1d(config.MODEL.FEATURE_DIM)
        init.normal_(self.bn.weight.data, 1.0, 0.02)
        init.constant_(self.bn.bias.data, 0.0)

    def forward(self, x):
        x = self.base.featuremaps(x)
        x = self.globalpooling(x)
        x = x.view(x.size(0), -1)
        return self.bn(x)
