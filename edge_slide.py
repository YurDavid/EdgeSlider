# multi_scale_edge_template.py
import cv2
import numpy as np
import os
import time

start = time.time()

test_directory = r"C:\Users\David\projects\New folder (2)\tests"
upload_path = r"C:\Users\David\projects\New folder (2)\uploaded\upload.jpg"

def edges(img, blur_ksize=3, low=50, high=150):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (blur_ksize, blur_ksize), 0)
    return cv2.Canny(g, low, high)

upload = cv2.imread(upload_path)
upload_edges = edges(upload)

best = {"file": None, "score": -1, "loc": None, "scale": None}

for fname in os.listdir(test_directory):
    test_path = os.path.join(test_directory, fname)
    test_img = cv2.imread(test_path)
    if test_img is None:
        continue
    test_edges = edges(test_img)

    # try multiple scales (scale test image down/up)
    scales = [0.5, 0.75, 1.0, 1.25]  # tweak or add more
    for s in scales:
        h = int(test_edges.shape[0] * s)
        w = int(test_edges.shape[1] * s)
        if h < upload_edges.shape[0] or w < upload_edges.shape[1]:
            # if scaled test is smaller than upload, skip this scale
            continue
        resized = cv2.resize(test_edges, (w, h))
        res = cv2.matchTemplate(resized, upload_edges, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best["score"]:
            best.update({"file": fname, "score": float(max_val), "loc": max_loc, "scale": s})

print("Best (template on edges):", best)
end = time.time()

print(f"Edge method took {end - start:.3f} seconds")