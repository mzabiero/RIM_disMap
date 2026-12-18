import cv2
import matplotlib.pyplot as plt
import numpy as np

def load_img():
    left = cv2.imread("in/imgL.png", cv2.IMREAD_GRAYSCALE)
    right = cv2.imread("in/imgR.png", cv2.IMREAD_GRAYSCALE)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(left, cmap="gray")   # cmap="gray" jest kluczowe!
    axes[0].set_title("Lewy")
    axes[1].imshow(right, cmap="gray")
    axes[1].set_title("Prawy")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def compute_census(img):
    k = 5 # kernel size
    r = int(k/2)
    H, W = img.shape
    census = np.zeros((H, W), dtype = np.uint32)
    mask = np.empty((H, W), dtype=np.bool_)
    padded = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=0)

    kernel_range = (-r, r+1)
    for dy in range(*kernel_range):
        y0 = r + dy
        y1 = r + dy + H
        for dx in range(*kernel_range):
            if dy == 0 and dx == 0:
                continue

            
            neighbor = padded[y0:y1, r + dx : r + dx + W]
            np.less(neighbor, img, out=mask)
            census <<= 1
            census |= mask

    return census

def compute_cost(left_img, right_img, D):
    assert left_img.shape == right_img.shape, 'left image and right image must have the same shape!'
    H, W = left_img.shape
    assert 0 < D <= W, 'max disparity cannot be greater than image width!'
    left_census = compute_census(left_img)
    right_census = compute_census(right_img)
    max_cost = 24
    left_cost = np.full((H, W, D), max_cost, dtype=np.uint8)
    right_cost = np.full((H, W, D), max_cost, dtype=np.uint8)

    for d in range(D):
        xor_val = left_census[:, d:] ^ right_census[:, :W - d]
        dist = np.bitwise_count(xor_val)

        left_cost[:, d:, d] = dist
        right_cost[:, :W - d, d] = dist

    return left_cost, right_cost