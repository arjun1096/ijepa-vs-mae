"""Shared code: cover part of a prepared 224x224 photo with one solid grey block."""
import numpy as np

SEED = 0
GREY = 128
# Block width and height in pixels. 112x112 is exactly 25% of the photo;
# 158x159 is 50.07%, the closest near-square block to half.
BLOCKS = {0: None, 25: (112, 112), 50: (158, 159)}


def block_positions(n):
    """Two random numbers in [0, 1) per photo, fixed by SEED: across and down."""
    return np.random.default_rng(SEED).random((n, 2))


def cover(photo, percent, position):
    """photo: 224x224x3 uint8 array. The same position is used for 25% and 50%,
    which makes the 50% block always contain the 25% block."""
    if BLOCKS[percent] is None:
        return photo
    width, height = BLOCKS[percent]
    left = round(position[0] * (photo.shape[1] - width))
    top = round(position[1] * (photo.shape[0] - height))
    covered = photo.copy()
    covered[top : top + height, left : left + width] = GREY
    return covered
