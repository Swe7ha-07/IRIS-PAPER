import cv2
import os
import hashlib

folders = [
    ("experiment/original", "Tomato late blight"),
    ("experiment/apple_scab", "Apple scab")
]

images = []

for folder, label in folders:
    for filename in os.listdir(folder):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path = os.path.join(folder, filename)

        image = cv2.imread(path)

        if image is None:
            continue

        # Hash the actual image pixels
        image_bytes = image.tobytes()
        image_hash = hashlib.md5(image_bytes).hexdigest()

        images.append((image_hash, label, filename))


# Group images with identical pixel data
groups = {}

for image_hash, label, filename in images:
    groups.setdefault(image_hash, []).append((label, filename))


duplicates = [
    group for group in groups.values()
    if len(group) > 1
]

print("\n========== DUPLICATE CHECK ==========")
print("Total images checked:", len(images))
print("Unique images:", len(groups))
print("Duplicate groups:", len(duplicates))

if duplicates:
    print("\nPotential exact duplicates:\n")

    for i, group in enumerate(duplicates, 1):
        print("Group", i)

        for label, filename in group:
            print(" ", label, "->", filename)

        print()

else:
    print("\nNo exact duplicate images found.")