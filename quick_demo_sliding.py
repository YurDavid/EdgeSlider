from PIL import Image
import imagehash
import os

test_directory = r"C:\Users\David\projects\New folder (2)\tests"
upload_path = r"C:\Users\David\projects\New folder (2)\uploaded\upload.jpg"

# Gather all test images
test_images = []
for dirpath, dirnames, files in os.walk(test_directory):
    for file in files:
        test_images.append(os.path.join(dirpath, file))

# Compute hash for uploaded image
upload = Image.open(upload_path)
upload_hash = imagehash.average_hash(upload)

# Compute hashes for all test images
print("without  sliding approach")

hashs = {}
for image in test_images:
    hashs[image] = imagehash.average_hash(Image.open(image))

# Find best match (smallest hash difference)
Best_Match = min(hashs.keys(), key=lambda x: hashs[x] - upload_hash)

print("Best match:", Best_Match)
print("Difference:", hashs[Best_Match] - upload_hash)


#using the sliding approach now

# Load upload image and hash
print("now with sliding approach")
step_size = 20

# Loop through test images
for image_path in os.listdir(test_directory):
    image = Image.open(os.path.join(test_directory, image_path))
    print(f"\nScanning {image_path} ...")
    found = False

    for i in range(0, image.width - upload.width + 1, step_size):
        for j in range(0, image.height - upload.height + 1, step_size):
            cropped = image.crop((i, j, i + upload.width, j + upload.height))
            cropped_hash = imagehash.average_hash(cropped)

            diff = upload_hash - cropped_hash
            if diff < 11:
                print(f"Possible match found at ({i},{j}) with diff={diff}")
                cropped.save(f"best_match_{i}x{j}.jpg")
                found = True
                break  # break inner loop
        if found:
            break  # break outer loop too

    if not found:
        print(f"{image_path} has a big difference of {diff}")
