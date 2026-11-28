"""Pommes synthétiques pour les tests (aucune image réelle requise)."""
import numpy as np
import cv2


def apple(size=300, color=(190, 35, 40), spots=(), bg=(235, 235, 235), seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), bg, np.uint8)
    c = (size // 2, size // 2)
    r = int(size * 0.36)
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(xx - c[0], yy - c[1])
    m = d < r
    shade = 1.0 - 0.25 * (d / r) ** 2
    for ch in range(3):
        img[..., ch][m] = np.clip(color[ch] * shade[m] + rng.normal(0, 4, m.sum()), 0, 255)
    for dx, dy, rad, col in spots:
        sm = np.hypot(xx - (c[0] + dx), yy - (c[1] + dy)) < rad
        for ch in range(3):
            img[..., ch][sm & m] = col[ch]
    return cv2.GaussianBlur(img, (3, 3), 0)


def several(n=3, size=300):
    colors = [(190, 35, 40), (60, 160, 60), (200, 170, 40)]
    return np.hstack([apple(size, color=colors[i % 3], seed=i) for i in range(n)])
