"""Turns a drawing into the 28x28 images the model reads. Training and the website both use this."""
import numpy as np
from PIL import Image, ImageFilter

INK = 40            # pixel value above which something counts as ink
WORK = 200          # size of the working copy of one character
PEN = 26            # wanted line thickness at the working size
CHAR_GAP = 14       # empty columns (canvas pixels) that separate two characters
SPACE_GAP = 90      # a gap this wide means a space between words


def split_characters(arr):
    """Split the canvas left to right. Returns a list of (image, space_before)."""
    cols = np.flatnonzero((arr > INK).any(axis=0))
    if not len(cols):
        return []
    breaks = np.flatnonzero(np.diff(cols) > CHAR_GAP)
    starts = np.r_[cols[0], cols[breaks + 1]]
    ends = np.r_[cols[breaks], cols[-1]]
    parts, last_end = [], None
    for a, b in zip(starts, ends):
        piece = arr[:, a:b + 1]
        if (piece > INK).sum() < 150:        # accidental dot
            continue
        parts.append((piece, last_end is not None and a - last_end > SPACE_GAP))
        last_end = b
    return parts


def _line_width(mask):
    p = np.pad(mask, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    edge = mask.sum() - inner.sum()
    return 2.0 * mask.sum() / max(edge, 1)


def prepare(arr):
    """
    One character (white on black, uint8) -> 28x28 float array in 0-1.
    Crop, make the line thickness consistent, fit into 20x20,
    then centre by centre of mass (the way MNIST was built).
    """
    ys, xs = np.nonzero(arr > INK)
    out = np.zeros((28, 28), dtype=np.float32)
    if not len(ys):
        return out
    crop = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    scale = WORK / max(crop.size)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    big = crop.resize(size, Image.Resampling.BICUBIC).point(lambda v: 255 if v > 100 else 0)
    padded = Image.new('L', (big.width + 40, big.height + 40), 0)
    padded.paste(big, (20, 20))

    width = _line_width(np.array(padded) > 0)
    if width < PEN * 0.8:                    # too thin: thicken
        padded = padded.filter(ImageFilter.MaxFilter(2 * min(10, round((PEN - width) / 2)) + 1))
    elif width > PEN * 1.6:                  # too thick: thin a little
        padded = padded.filter(ImageFilter.MinFilter(2 * min(6, round((width - PEN) / 4)) + 1))

    padded = padded.crop(padded.getbbox())
    scale = 20 / max(padded.size)
    size = (max(1, round(padded.width * scale)), max(1, round(padded.height * scale)))
    small = np.array(padded.resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    h, w = small.shape
    total = small.sum()
    cy = (small.sum(axis=1) * np.arange(h)).sum() / total
    cx = (small.sum(axis=0) * np.arange(w)).sum() / total
    top = int(np.clip(round(13.5 - cy), 0, 28 - h))
    left = int(np.clip(round(13.5 - cx), 0, 28 - w))
    out[top:top + h, left:left + w] = small
    return out
