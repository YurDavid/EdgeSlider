import cv2
import numpy as np
import os
import time

start = time.time()

test_directory = r"C:\Users\David\projects\New folder (2)\tests"
upload_path = r"C:\Users\David\projects\New folder (2)\uploaded\upload.jpg"

# Load upload image and compute its edges
upload = cv2.imread(upload_path, cv2.IMREAD_GRAYSCALE)
upload_edges = cv2.Canny(upload, 100, 200)

# Function to compare edges between two images
def edge_similarity(img1_edges, img2_edges):
    # Resize to match shapes
    h, w = img1_edges.shape
    img2_edges = cv2.resize(img2_edges, (w, h))
    
    # Compute pixel-wise difference
    diff = cv2.absdiff(img1_edges, img2_edges)
    score = 1 - (np.sum(diff) / (255 * w * h))  # 1 = perfect match, 0 = very different
    return score

best_match = None
best_score = 0

# Compare with all test images
for file in os.listdir(test_directory):
    test_img_path = os.path.join(test_directory, file)
    test_img = cv2.imread(test_img_path, cv2.IMREAD_GRAYSCALE)
    
    # Skip if unreadable
    if test_img is None:
        continue
    
    test_edges = cv2.Canny(test_img, 100, 200)
    
    score = edge_similarity(upload_edges, test_edges)
    print(f"{file} → similarity: {score:.3f}")
    
    if score > best_score:
        best_score = score
        best_match = file

print(f"\n✅ Best match: {best_match} (score={best_score:.3f})")
# e.g. edge_based_comparison()
end = time.time()

print(f"Edge method took {end - start:.3f} seconds")