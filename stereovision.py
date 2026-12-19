import time
import cv2
import numpy as np

def get_depth_map(left_img, right_img,
                  focal_px, 
                  baseline_m, 
                  D, P1, P2,
                  tau=1,
                  doffs=0.0):

    t_start = time.perf_counter()

    left_cost, right_cost = compute_cost(left_img, right_img, D=D)

    S_left = aggregate_sgm(left_cost, P1=P1, P2=P2)
    S_right = aggregate_sgm(right_cost, P1=P1, P2=P2)

    disp_left = np.argmin(S_left, axis=2).astype(np.float32)
    disp_right = np.argmin(S_right, axis=2).astype(np.float32)

    disp_left = cv2.medianBlur(disp_left, 3)
    disp_right = cv2.medianBlur(disp_right, 3)

    disp_final = crossvalidation(disp_left, disp_right, tau=tau, invalid_val=-1)

    depth_map = disparity_to_depth(disp_final, focal_px, baseline_m, doffs)

    elapsed_s = time.perf_counter() - t_start
    return depth_map, elapsed_s

def disparity_to_depth(disp, focal_px, baseline_m, doffs = 0.0):
    depth = np.full(disp.shape, np.nan, dtype=np.float32)
    valid = (disp >= 0) & ((disp + doffs) > 0)
    depth[valid] = (focal_px * baseline_m) / (disp[valid].astype(np.float32) + doffs)
    return depth
    

def evaluate_depth(pred_depth, gt_depth, max_depth = 10.0):
    valid = np.isfinite(pred_depth) & (gt_depth > 0.0) & (gt_depth < max_depth)
    diff = pred_depth[valid] - gt_depth[valid]
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    coverage = 100.0 * np.mean(valid)
    return mse, rmse, coverage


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

def sgm_step(curr_cost, prev_L, P1, P2):

    min_prev = np.min(prev_L, axis=1, keepdims=True)
    best_prev = np.minimum(prev_L, min_prev + P2)
    np.minimum(best_prev[:, 1:], prev_L[:, :-1] + P1, out=best_prev[:, 1:])
    np.minimum(best_prev[:, :-1], prev_L[:, 1:] + P1, out=best_prev[:, :-1])
    best_prev += curr_cost
    best_prev -= min_prev

    return best_prev

def aggregate_sgm(cost, P1 = 5, P2 = 30):

    H, W, D = cost.shape

    S = np.zeros((H, W, D), dtype=np.uint16)

    # left/right update
    for x_start, x_range in ((0, range(1, W)), (W - 1, range(W - 2, -1, -1))):
        L = cost[:, x_start, :].astype(np.int32)
        S[:, x_start, :] += L.astype(np.uint16)

        for x in x_range:
            L = sgm_step(cost[:, x, :], L, P1, P2)
            S[:, x, :] += L.astype(np.uint16)

    buf_r = np.empty((W, D), dtype=np.int32)
    buf_l = np.empty((W, D), dtype=np.int32)

    for y_start, y_range in ((0, range(1, H)), (H - 1, range(H - 2, -1, -1))):
        L_v = cost[y_start, :, :].astype(np.int32)
        L_r = L_v.copy()
        L_l = L_v.copy()
        S[y_start, :, :] += (L_v + L_r + L_l).astype(np.uint16)

        for y in y_range:
            # up/down update
            L_v = sgm_step(cost[y, :, :], L_v, P1, P2)

            # diagonals update
            buf_r[0, :] = cost[y, 0, :]
            buf_r[1:, :] = sgm_step(cost[y, 1:, :], L_r[:-1, :], P1, P2)
            L_r, buf_r = buf_r, L_r

            buf_l[-1, :] = cost[y, -1, :]
            buf_l[:-1, :] = sgm_step(cost[y, :-1, :], L_l[1:, :], P1, P2)
            L_l, buf_l = buf_l, L_l

            S[y, :, :] += (L_v + L_r + L_l).astype(np.uint16)

    return S

def crossvalidation(d_l, d_r, tau = 1, invalid_val = -1):
    H, W = d_l.shape
    y_idx = np.arange(H)[:, None]
    x_idx = np.arange(W)[None, :]

    d_l = d_l.astype(np.int32)
    d_r = d_r.astype(np.int32)

    x_r = x_idx - d_l
    in_bounds = x_r >= 0

    x_r_safe = np.clip(x_r, 0, W - 1)
    matched_d_r = d_r[y_idx, x_r_safe]

    valid = in_bounds & (np.abs(d_l - matched_d_r) <= tau)
    return np.where(valid, d_l, invalid_val)





