"""Post-tone-map approximation of a camera pipeline; geometry stays fixed."""

import cv2
import numpy as np


def process(rgb, valid, reference, seed):
    rng = np.random.default_rng(seed)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    current, peak = np.percentile(lum[330:870, 530:1390], [50, 95])
    low, mid, high = reference["values"]
    target = rng.triangular(low[0], mid[0], high[0])
    gain = float(np.clip(target / max(current, 1), 0.68, 1.18))
    target_peak = rng.triangular(low[1], mid[1], high[1])
    # Compress highlights around the exposure pivot, preserving black and hue.
    slope = float(
        np.clip(
            (target_peak - current * gain) / max(peak - current, 1),
            0.4 * gain,
            1.1 * gain,
        )
    )
    warmth = rng.uniform(-0.055, 0.055)
    vignette = rng.uniform(0.08, 0.24)
    blur = rng.uniform(0.45, 0.95)
    noise = rng.uniform(low[2], high[2])
    motion = int(rng.choice([1, 1, 1, 3, 5]))
    quality = int(rng.integers(85, 96))
    y, x = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    radius2 = ((x - 960) ** 2 + (y - 600) ** 2) / 960**2
    frame = rgb.astype("f")
    levels = np.arange(256, dtype="f")
    curve = gain + (slope - gain) * np.maximum(levels - current, 0) / np.maximum(
        levels, 1
    )
    frame *= curve[lum, None]
    frame *= np.array([1 + warmth, 1.0, 1 - warmth])
    frame *= (1 - vignette * radius2**2)[:, :, None]
    frame = cv2.GaussianBlur(frame, (5, 5), blur)
    if motion > 1:
        # Symmetric point spread avoids moving the nominal mask boundary.
        frame = cv2.blur(frame, (motion, 1))
    frame += rng.standard_normal(frame.shape, dtype="f") * np.sqrt(
        noise**2 + 0.016 * frame
    )
    frame[~valid] = 0
    return np.clip(frame, 0, 255).astype("uint8"), dict(
        gain=gain,
        highlight_slope=slope,
        warmth=warmth,
        vignette=vignette,
        blur_sigma=blur,
        read_noise=noise,
        motion_width=motion,
        jpeg_quality=quality,
        seed=seed,
    )
