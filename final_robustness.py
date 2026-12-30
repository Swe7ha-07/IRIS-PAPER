import cv2
import numpy as np
import os
import torch
from torchvision import models, transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

tomato_folder = "experiment/original"
apple_folder = "experiment/apple_scab"

images = []
labels = []

for folder, label in [
    (tomato_folder, "Tomato Late Blight"),
    (apple_folder, "Apple Scab")
]:

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(folder, filename)

            image = cv2.imread(path)

            if image is not None:

                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                images.append(image)
                labels.append(label)


print("Total images:", len(images))


# ==========================================
# 2. LOAD PRETRAINED RESNET-18
# ==========================================

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

model.fc = torch.nn.Identity()

model.eval()


# ==========================================
# 3. RESNET PREPROCESSING
# ==========================================

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. FIXED TRAIN / TEST SPLIT
# ==========================================

indices = np.arange(len(images))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.3,
    random_state=42,
    stratify=labels
)

y = np.array(labels)

y_train = y[train_indices]
y_test = y[test_indices]

print("Training images:", len(train_indices))
print("Test images:", len(test_indices))


# ==========================================
# 5. FEATURE EXTRACTION
# ==========================================

def get_features(image_list):

    features = []

    with torch.no_grad():

        for image in image_list:

            tensor = preprocess(image)

            tensor = tensor.unsqueeze(0)

            feature = model(tensor)

            features.append(
                feature.squeeze().numpy()
            )

    return np.array(features)


# ==========================================
# 6. TRAIN ONLY ON CLEAN IMAGES
# ==========================================

print("\nExtracting clean training features...")

train_images = [
    images[i]
    for i in train_indices
]

train_features = get_features(
    train_images
)


classifier = KNeighborsClassifier(
    n_neighbors=3
)

classifier.fit(
    train_features,
    y_train
)


# ==========================================
# 7. FUNCTION TO TEST IMAGES
# ==========================================

def evaluate(test_images):

    features = get_features(test_images)

    predictions = classifier.predict(
        features
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return accuracy


# ==========================================
# 8. CLEAN TEST BASELINE
# ==========================================

print("\n========== CLEAN BASELINE ==========")

clean_test_images = [
    images[i]
    for i in test_indices
]

clean_accuracy = evaluate(
    clean_test_images
)

print(
    "Clean test accuracy:",
    round(clean_accuracy * 100, 2),
    "%"
)


# ==========================================
# 9. NOISE ROBUSTNESS
# ==========================================

noise_levels = [10, 25, 50]

filter_sizes = [3, 5, 7]

seeds = [1, 2, 3, 4, 5]

noise_results = {}


print("\n========== NOISE ROBUSTNESS ==========")


for noise_level in noise_levels:

    noise_results[noise_level] = {}

    for filter_size in filter_sizes:

        accuracies = []

        print(
            "\nNoise:",
            noise_level,
            "| Filter:",
            filter_size,
            "x",
            filter_size
        )


        for seed in seeds:

            np.random.seed(seed)

            processed_images = []


            # Only TEST images are degraded
            for image in clean_test_images:

                noise = np.random.normal(
                    0,
                    noise_level,
                    image.shape
                )

                noisy = image.astype(float) + noise

                noisy = np.clip(
                    noisy,
                    0,
                    255
                ).astype(np.uint8)


                filtered = cv2.medianBlur(
                    noisy,
                    filter_size
                )

                processed_images.append(
                    filtered
                )


            accuracy = evaluate(
                processed_images
            )

            accuracies.append(
                accuracy
            )

            print(
                "Seed",
                seed,
                "→",
                round(accuracy * 100, 2),
                "%"
            )


        mean_accuracy = np.mean(
            accuracies
        )

        std_accuracy = np.std(
            accuracies
        )

        noise_results[
            noise_level
        ][
            filter_size
        ] = (
            mean_accuracy,
            std_accuracy
        )


        print(
            "MEAN:",
            round(mean_accuracy * 100, 2),
            "%",
            "| STD:",
            round(std_accuracy * 100, 2),
            "%"
        )


# ==========================================
# 10. BLUR ROBUSTNESS
# ==========================================

blur_levels = [3, 7, 11]

sharpen_strengths = [0, 1, 2]

blur_results = {}


print("\n========== BLUR ROBUSTNESS ==========")


for blur_size in blur_levels:

    blur_results[blur_size] = {}

    for sharpen_strength in sharpen_strengths:

        processed_images = []


        for image in clean_test_images:

            blurred = cv2.GaussianBlur(
                image,
                (blur_size, blur_size),
                0
            )


            if sharpen_strength == 0:

                processed = blurred

            else:

                smooth = cv2.GaussianBlur(
                    blurred,
                    (0, 0),
                    3
                )

                processed = cv2.addWeighted(
                    blurred,
                    1 + sharpen_strength,
                    smooth,
                    -sharpen_strength,
                    0
                )


            processed_images.append(
                processed
            )


        accuracy = evaluate(
            processed_images
        )

        blur_results[
            blur_size
        ][
            sharpen_strength
        ] = accuracy


        if sharpen_strength == 0:
            name = "No sharpening"

        elif sharpen_strength == 1:
            name = "Mild sharpening"

        else:
            name = "Strong sharpening"


        print(
            "Blur:",
            blur_size,
            "x",
            blur_size,
            "|",
            name,
            "→",
            round(accuracy * 100, 2),
            "%"
        )


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("FINAL ROBUSTNESS SUMMARY")
print("==========================================")

print(
    "\nClean test accuracy:",
    round(clean_accuracy * 100, 2),
    "%"
)


print("\n--- NOISE ---")

for noise_level in noise_levels:

    print(
        "\nNoise level:",
        noise_level
    )

    for filter_size in filter_sizes:

        mean_accuracy, std_accuracy = noise_results[
            noise_level
        ][
            filter_size
        ]

        print(
            filter_size,
            "x",
            filter_size,
            "| Mean:",
            round(mean_accuracy * 100, 2),
            "%",
            "| Std:",
            round(std_accuracy * 100, 2),
            "%"
        )


print("\n--- BLUR ---")

for blur_size in blur_levels:

    print(
        "\nBlur level:",
        blur_size,
        "x",
        blur_size
    )

    for sharpen_strength in sharpen_strengths:

        accuracy = blur_results[
            blur_size
        ][
            sharpen_strength
        ]

        if sharpen_strength == 0:
            name = "No sharpening"

        elif sharpen_strength == 1:
            name = "Mild sharpening"

        else:
            name = "Strong sharpening"

        print(
            name,
            "| Accuracy:",
            round(accuracy * 100, 2),
            "%"
        )