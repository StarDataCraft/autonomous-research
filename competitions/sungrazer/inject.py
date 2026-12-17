"""Controlled injection into real JPEG backgrounds. Amplitudes are not magnitudes."""

from pathlib import Path
from point import read, time, contrast
from faint import rank
import sys, json
import numpy as np


def render(images, positions, amplitude):
    images = images.astype("f")
    for tracks in positions:
        for frame, (x, y) in zip(images, tracks):
            u, v = round(x), round(y)
            gy, gx = np.mgrid[v - 5 : v + 6, u - 5 : u + 6]
            frame[v - 5 : v + 6, u - 5 : u + 6] += amplitude * np.exp(
                -((gx - x) ** 2 + (gy - y) ** 2) / (2 * 1.2**2)
            )
    return np.rint(images).clip(0, 255).astype("uint8")


def run(root):
    paths = sorted((root / "c3").glob("*1024.jpg"))
    for i, start in enumerate([1, 54, 108, 162]):
        files = paths[start : start + 18]
        t = np.array([(time(p) - time(files[0])).total_seconds() / 3600 for p in files])
        raw = read(files[:14])
        angles = np.array([0.8, 2, 4.3]) + i * 0.16
        unit = np.column_stack([np.cos(angles), np.sin(angles)])
        positions = (
            512
            + (
                np.array([240, 285, 305])[:, None, None]
                - np.array([9, 11, 12])[:, None, None] * t[None, :, None]
            )
            * unit[:, None, :]
        )
        for amp in [0, 8, 16, 32]:
            train = render(raw, positions[:, :14], amp)
            out = rank(t, np.array([contrast(f) for f in train]))
            errors = np.array(
                [
                    np.median(
                        np.linalg.norm(positions[:, -4:] - xy[-4:], axis=2), axis=1
                    )
                    for _, xy in out
                ]
            )
            ranks = [
                next((k + 1 for k, e in enumerate(col) if e <= 5), None)
                for col in errors.T
            ]
            print(
                json.dumps(dict(start=files[0].name, amplitude=amp, top10_ranks=ranks)),
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
