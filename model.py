"""The two network designs: your original one and the improved one."""
from torch import nn


class MnistModel(nn.Module):
    """Same layers as in train.py, so your old checkpoint files still load."""

    def __init__(self, classes):
        super().__init__()
        self.conv1A = nn.Conv2d(1, 16, 5)
        self.conv1B = nn.Conv2d(16, 32, 5)
        self.pool1 = nn.MaxPool2d(2)
        self.act = nn.ReLU()
        self.do = nn.Dropout(0.25)
        self.conv2A = nn.Conv2d(32, 64, 3)
        self.conv2B = nn.Conv2d(64, 128, 3)
        self.pool2 = nn.MaxPool2d(2)
        self.dense3 = nn.Linear(128 * 3 * 3, 32)
        self.dense4 = nn.Linear(32, classes)

    def forward(self, x):
        x = self.do(self.pool1(self.act(self.conv1B(self.act(self.conv1A(x))))))
        x = self.do(self.pool2(self.act(self.conv2B(self.act(self.conv2A(x))))))
        x = self.do(self.act(self.dense3(x.flatten(1))))
        return nn.functional.log_softmax(self.dense4(x), dim=1)


class BetterModel(nn.Module):
    def __init__(self, classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU())

        self.conv1A = nn.Conv2d(1, 32, 5)
        self.body = nn.Sequential(
            nn.BatchNorm2d(32), nn.ReLU(), block(32, 32), nn.MaxPool2d(2),
            block(32, 64), block(64, 64), nn.MaxPool2d(2),
            block(64, 128), nn.MaxPool2d(2), nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, classes))

    def forward(self, x):
        return nn.functional.log_softmax(self.body(self.conv1A(x)), dim=1)
