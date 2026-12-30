import cv2
import numpy as np
import os
import torch
from torchvision import models, transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


tomato_folder = "experiment/original"
apple_folder = "experiment/apple_scab"

images = []
labels = []


# -----------------------------
# LOAD IMAGES
# -----------------------------

for folder, label in [
    (tomato_folder, "Tomato Late Blight"),
    (apple_folder, "Apple Scab")
]:

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(folder, filename)
            image = cv2.imread(path)

            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images.append(image)
                labels.append(label)


print("Total images:", len(images))


# -----------------------------
# LOAD RESNET-18
# -----------------------------

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = torch.nn.Identity()
model.eval()


# -----------------------------
# PREPROCESSING
# -----------------------------

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------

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


# -----------------------------
# FEATURE EXTRACTION
# -----------------------------

def get_features(image_list):

    features = []

    with torch.no_grad():

        for image in image_list:

            tensor = preprocess(image)
            tensor = tensor.unsqueeze(0)

            feature = model(tensor)

            features.append(feature.squeeze().numpy())

    return np.array(features)


# -----------------------------
# CLEAN BASELINE
# -----------------------------

print("\nExtracting clean features...")

clean_features = get_features(images)

classifier = KNeighborsClassifier(n_neighbors=3)

classifier.fit(
    clean_features[train_indices],
    y_train
)

predictions = classifier.predict(
    clean_features[test_indices]
)

clean_accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    "Clean accuracy:",
    round(clean_accuracy * 100, 2),
    "%"
)


# -----------------------------
# REPEATED NOISE EXPERIMENT
# -----------------------------

noise_levels = [10, 25, 50]
filter_sizes = [3, 5, 7]
seeds = [1, 2, 3, 4, 5]

all_results = {}


print("\n========== REPEATED FILTER EXPERIMENT ==========")


for noise_level in noise_levels:

    all_results[noise_level] = {}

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

            noisy_images = []

            # Add controlled Gaussian noise
            for image in images:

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

                noisy_images.append(noisy_image)


            # Apply median filter
            filtered_images = []

            for image in noisy_images:

                filtered = cv2.medianBlur(
                    image,
                    filter_size
                )

                filtered_images.append(filtered)


            # Extract ResNet features
            filtered_features = get_features(
                filtered_images
            )


            # Train classifier
            classifier = KNeighborsClassifier(
                n_neighbors=3
            )

            classifier.fit(
                filtered_features[train_indices],
                y_train
            )


            # Predict
            predictions = classifier.predict(
                filtered_features[test_indices]
            )


            accuracy = accuracy_score(
                y_test,
                predictions
            )

            accuracies.append(accuracy)

            print(
                "Seed",
                seed,
                "→",
                round(accuracy * 100, 2),
                "%"
            )


        # Store results
        all_results[noise_level][filter_size] = accuracies

        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)

        print(
            "MEAN:",
            round(mean_accuracy * 100, 2),
            "%",
            "| STD:",
            round(std_accuracy * 100, 2),
            "%"
        )


# -----------------------------
# FINAL SUMMARY
# -----------------------------

print("\n========== FINAL SUMMARY ==========")

print(
    "Clean accuracy:",
    round(clean_accuracy * 100, 2),
    "%"
)


for noise_level in noise_levels:

    print("\nNoise level:", noise_level)

    for filter_size in filter_sizes:

        accuracies = all_results[
            noise_level
        ][
            filter_size
        ]

        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)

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