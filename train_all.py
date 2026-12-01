"""
Train the improved digit and letter models.   Run:  python train_all.py
The datasets download automatically (internet needed the first time).
"""
import os

import numpy as np
import torch
from torch import nn
from torchvision import datasets

from model import BetterModel
from preprocess import prepare
from utils import random_seed

BASE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load(kind, train):
    root = os.path.join(BASE, 'data')
    if kind == 'digits':
        ds = datasets.MNIST(root, train=train, download=True)
        images, labels = ds.data.numpy(), ds.targets.clone()
    else:
        ds = datasets.EMNIST(root, split='letters', train=train, download=True)
        images = ds.data.numpy().transpose(0, 2, 1)     # EMNIST is stored sideways
        labels = ds.targets - 1                          # 1-26 -> 0-25
    print(f'  preparing {len(images)} images...')
    x = np.stack([prepare(np.ascontiguousarray(i)) for i in images])
    return torch.from_numpy(x).unsqueeze(1), labels.long()


def augment(x):
    """Random tilt, size, slant and shift, so the model copes with real handwriting."""
    n = len(x)

    def rand(limit):
        return (torch.rand(n, device=x.device) * 2 - 1) * limit

    angle, scale, shear = rand(0.22), 1 + rand(0.15), rand(0.2)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([cos, -sin + shear, rand(0.12), sin, cos, rand(0.12)], 1).view(n, 2, 3)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def train(kind, classes, epochs):
    print(f'\n=== {kind} ===')
    x, y = load(kind, True)
    tx, ty = load(kind, False)
    model = BetterModel(classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    steps = (len(x) + 127) // 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=epochs, steps_per_epoch=steps)
    best = 0.0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(128):
            loss = nn.functional.nll_loss(model(augment(x[idx].to(DEVICE))), y[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            right = sum((model(a.to(DEVICE)).argmax(1).cpu() == b).sum().item()
                        for a, b in zip(tx.split(512), ty.split(512)))
        acc = 100 * right / len(ty)
        print(f'epoch {epoch + 1}/{epochs}: test accuracy {acc:.2f}%')
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(BASE, 'checkpoint', f'{kind}_v2.pt'))
    print(f'saved checkpoint/{kind}_v2.pt  (best {best:.2f}%)')


if __name__ == '__main__':
    random_seed(42)
    os.makedirs(os.path.join(BASE, 'checkpoint'), exist_ok=True)
    train('digits', 10, 12)
    train('letters', 26, 12)
