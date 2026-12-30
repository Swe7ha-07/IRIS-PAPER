import cv2
import os
import numpy as np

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

        # Resize every image to the same small size
        image = cv2.resize(image, (32, 32))

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Normalize so brightness differences matter less
        gray = gray.astype(np.float32)
        gray = (gray - gray.mean()) / (gray.std() + 1e-8)

        images.append((gray, label, filename))


# Compare every image with every other image
near_duplicates = []

for i in range(len(images)):
    for j in range(i + 1, len(images)):

        image1 = images[i][0]
        image2 = images[j][0]

        # Mean absolute difference
        difference = np.mean(np.abs(image1 - image2))

        # Very small difference = potentially similar image
        if difference < 0.10:
            near_duplicates.append(
                (
                    difference,
                    images[i][1],
                    images[i][2],
                    images[j][1],
                    images[j][2]
                )
            )


near_duplicates.sort()

print("\n========== NEAR-DUPLICATE CHECK ==========")
print("Total images checked:", len(images))
print("Potential near-duplicate pairs:", len(near_duplicates))

if near_duplicates:

    print("\nClosest pairs:\n")

    for difference, label1, file1, label2, file2 in near_duplicates[:30]:

        print(
            "Difference:", round(difference, 4),
            "|", label1, "->", file1,
            "|", label2, "->", file2
        )

else:
    print("\nNo strong near-duplicate pairs found.")