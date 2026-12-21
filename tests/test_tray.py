import numpy as np

from robot_data_quality.tray import count_parts, tray_mask


def _scene(n_parts: int) -> np.ndarray:
    """Cream background, a black tray with n bright parts in a row, a bright
    spot on the background and a small dark 'arm' with a bright spot on it,
    joined to the tray by a thin dark line."""
    img = np.full((224, 224), 200.0)
    img[100:200, 90:220] = 25  # tray
    for k in range(n_parts):
        cy, cx = 185, 100 + 9 * k
        yy, xx = np.ogrid[:224, :224]
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= 9] = 220
    img[60:66, 40:46] = 230  # bright, on cream: not a part
    img[170:190, 20:40] = 20  # arm, too thin to be tray core
    img[180:182, 40:90] = 20  # thin dark link to the tray
    img[178:183, 28:33] = 230  # shiny spot on the arm
    return np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8)


def test_count_parts_counts_only_parts_on_the_tray():
    for n in (0, 1, 5, 12):
        assert count_parts(_scene(n)) == n


def test_tray_mask_excludes_arm_and_background():
    mask = tray_mask(_scene(3).mean(axis=2))
    assert mask[150, 150] and mask[185, 100]
    assert not mask[180, 30] and not mask[63, 43]
