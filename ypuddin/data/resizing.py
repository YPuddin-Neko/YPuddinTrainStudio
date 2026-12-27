"""RGB downsampling for training images, before padding or cropping."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _extrema(values: np.ndarray, axis: int, length: int, op: np.ufunc) -> np.ndarray:
    n = values.shape[axis]
    if n == length:
        return values
    edges = np.arange(length + 1, dtype=np.int64) * n
    starts = edges[:-1] // length
    # A fractional boundary shares its last pixel with the next interval.
    last = (edges[1:] - 1) // length
    reduced = op.reduceat(values, starts, axis=axis)
    return op(reduced, values.take(last, axis=axis), out=reduced)


def _lanczos_hq(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Keep both passes in float and halve overshoot outside the source footprint's range."""
    w, h = size
    result = np.empty((h, w, 3), dtype=np.uint8)
    for c in range(3):
        band = image.getchannel(c)
        source = np.asarray(band)
        filtered = np.asarray(band.convert("F").resize(size, Image.Resampling.LANCZOS))
        low = _extrema(_extrema(source, 1, w, np.minimum), 0, h, np.minimum)
        high = _extrema(_extrema(source, 1, w, np.maximum), 0, h, np.maximum)
        limited = filtered.clip(low, high)
        limited += filtered
        limited *= 0.5
        result[:, :, c] = np.rint(limited.clip(0, 255))
    return Image.fromarray(result)


def _overlaps(source: int, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect the two pixel grids using integer coordinates, including partial pixels."""
    edges = np.union1d(
        np.arange(source + 1, dtype=np.int64) * target, np.arange(target + 1, dtype=np.int64) * source
    )
    return edges[:-1] // target, edges[:-1] // source, np.diff(edges).astype(np.float64)


def _local_mean(values: np.ndarray) -> np.ndarray:
    """Separable [1, 2, 1] filter normalized over the available neighbors."""
    for axis in (0, 1):
        rows = values.swapaxes(0, axis)
        sums = 2 * rows
        sums[1:] += rows[:-1]
        sums[:-1] += rows[1:]
        norm = np.full(len(rows), 4)
        norm[0] -= 1
        norm[-1] -= 1
        sums /= norm[:, None, None]
        values = sums.swapaxes(0, axis)
    return values


def _dpid(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Weber et al., Rapid, Detail-Preserving Image Downscaling (2016), lambda = 1."""
    w, h = size
    sx, dx, wx = _overlaps(image.width, w)
    sy, dy, wy = _overlaps(image.height, h)
    source = np.asarray(image)
    result = np.empty((h, w, 3), dtype=np.uint8)
    # Bound the working set by processing strips with a one-row halo for the local mean.
    rows = max(1, 262_144 * h // (len(sx) * len(sy)))
    for top in range(0, h, rows):
        bottom = min(top + rows, h)
        first, end = max(0, top - 1), min(h, bottom + 1)
        span = slice(*np.searchsorted(dy, (first, end)))
        pixels = source[sy[span, None], sx].reshape(-1, 3)
        bins = ((dy[span, None] - first) * w + dx).ravel()
        area = (wy[span, None] * wx).ravel()

        totals = np.bincount(bins, area)
        mean = np.stack([np.bincount(bins, area * c) / totals for c in pixels.T], axis=1)
        guide = _local_mean(mean.reshape(-1, w, 3)).reshape(-1, 3)
        delta = pixels - guide[bins]
        weights = area * np.sqrt(np.einsum("ij,ij->i", delta, delta))
        totals = np.bincount(bins, weights)
        # Flat regions have zero distance and keep their original color.
        for channel, values in zip(mean.T, pixels.T, strict=True):
            np.divide(np.bincount(bins, weights * values), totals, out=channel, where=totals > 0)
        strip = mean.reshape(-1, w, 3)[top - first:bottom - first]
        result[top:bottom] = np.floor(strip + 0.5)
    return Image.fromarray(result)


def resize(image: Image.Image, size: tuple[int, int], resample: Image.Resampling | str) -> Image.Image:
    if size == image.size:
        return image
    if not isinstance(resample, str):
        return image.resize(size, resample=resample)
    if resample == "lanczos" or size[0] > image.width or size[1] > image.height:
        return image.resize(size, Image.Resampling.LANCZOS)
    if resample == "lanczos_hq":
        return _lanczos_hq(image, size)
    if resample == "dpid":
        return _dpid(image, size)
    raise ValueError(f"Unknown resize algorithm: {resample}")
