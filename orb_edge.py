# orb_edge_match.py
import cv2
import numpy as np
import os
import time

start = time.time()

test_directory = r"C:\Users\David\projects\New folder (2)\tests"
upload_path = r"C:\Users\David\projects\New folder (2)\uploaded\upload.jpg"

def edges_gray(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    return cv2.Canny(gray, 50, 150), img

upload_edges, _ = edges_gray(upload_path)

orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(upload_edges, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

best = {"file": None, "good_matches": 0, "total_matches": 0}

for fname in os.listdir(test_directory):
    test_path = os.path.join(test_directory, fname)
    test_edges, _ = edges_gray(test_path)
    kp2, des2 = orb.detectAndCompute(test_edges, None)
    if des2 is None or des1 is None:
        continue
    matches = bf.knnMatch(des1, des2, k=2)
    # ratio test (Lowe's)
    good = []
    for m,n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) > best["good_matches"]:
        best.update({"file": fname, "good_matches": len(good), "total_matches": len(matches)})

print("Best (ORB on edges):", best)

# e.g. edge_based_comparison()
end = time.time()

print(f"Edge method took {end - start:.3f} seconds")
