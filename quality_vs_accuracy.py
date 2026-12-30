import cv2
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim

# Same folders used in the final robustness experiment
folders = [
    ("experiment/original", 0),       # Tomato late blight
    ("experiment/apple_scab", 1)      # Apple scab
]

noise_levels = [10, 25, 50]
filter_sizes = [3, 5, 7]

# Store results
results = {}

for noise_level in noise_levels:
    results[noise_level] = {}

    for filter_size in filter_sizes:
        results[noise_level][filter_size] = {
            "mse": [],
            "psnr": [],
            "ssim": []
        }

# Process every image
for folder, label in folders:

    for filename in os.listdir(folder):

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path = os.path.join(folder, filename)
        image = cv2.imread(path)

        if image is None:
            continue

        original_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        for noise_level in noise_levels:

            # Fixed seed so results are reproducible
            np.random.seed(42 + noise_level)

            noise = np.random.normal(
                0,
                noise_level,
                image.shape
            )

            noisy_image = image.astype(float) + noise
            noisy_image = np.clip(
                noisy_image,
                0,
                255
            ).astype(np.uint8)

            for filter_size in filter_sizes:

                filtered_image = cv2.medianBlur(
                    noisy_image,
                    filter_size
                )

                filtered_gray = cv2.cvtColor(
                    filtered_image,
                    cv2.COLOR_BGR2GRAY
                )

                # MSE
                mse = np.mean(
                    (original_gray.astype(float)
                     - filtered_gray.astype(float)) ** 2
                )

                # PSNR
                psnr = cv2.PSNR(
                    original_gray,
                    filtered_gray
                )

                # SSIM
                similarity = ssim(
                    original_gray,
                    filtered_gray,
                    data_range=255
                )

                results[noise_level][filter_size]["mse"].append(mse)
                results[noise_level][filter_size]["psnr"].append(psnr)
                results[noise_level][filter_size]["ssim"].append(similarity)


# Print averages
print("\n========== QUALITY VS PREPROCESSING ==========")

for noise_level in noise_levels:

    print("\nNoise level:", noise_level)

    for filter_size in filter_sizes:

        mse = np.mean(
            results[noise_level][filter_size]["mse"]
        )

        psnr = np.mean(
            results[noise_level][filter_size]["psnr"]
        )

        similarity = np.mean(
            results[noise_level][filter_size]["ssim"]
        )

        print(
            filter_size,
            "x",
            filter_size,
            "| MSE:",
            round(mse, 2),
            "| PSNR:",
            round(psnr, 2),
            "| SSIM:",
            round(similarity, 4)
        )