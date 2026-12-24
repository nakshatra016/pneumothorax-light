import numpy as np


def rle_decode(rle: str, height: int = 1024, width: int = 1024) -> np.ndarray:
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle, str) or rle.strip() in ("", "-1"):
        return mask.reshape((height, width))
    parts = list(map(int, rle.strip().split()))
    starts = parts[0::2]
    lengths = parts[1::2]
    current_position = 0
    for start, length in zip(starts, lengths):
        current_position += start
        mask[current_position : current_position + length] = 1
        current_position += length
    return mask.reshape((height, width)).T
