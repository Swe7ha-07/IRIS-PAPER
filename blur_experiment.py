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
# PREPROCESSING FOR RESNET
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
# BLUR EXPERIMENT
# -----------------------------

# Gaussian blur kernel sizes
blur_levels = [3, 7, 11]

# Sharpening strengths
sharpen_strengths = [0, 1, 2]

seeds = [1, 2, 3, 4, 5]

all_results = {}


print("\n========== BLUR EXPERIMENT ==========")


for blur_size in blur_levels:

    all_results[blur_size] = {}

    for sharpen_strength in sharpen_strengths:

        accuracies = []

        print(
            "\nBlur:",
            blur_size,
            "x",
            blur_size,
            "| Sharpen strength:",
            sharpen_strength
        )


        for seed in seeds:

            np.random.seed(seed)

            processed_images = []


            # -----------------------------
            # APPLY BLUR
            # -----------------------------

            for image in images:

                blurred = cv2.GaussianBlur(
                    image,
                    (blur_size, blur_size),
                    0
                )


                # -----------------------------
                # OPTIONAL SHARPENING
                # -----------------------------

                if sharpen_strength == 0:

                    processed = blurred

                else:

                    # Unsharp masking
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


                processed_images.append(processed)


            # -----------------------------
            # EXTRACT FEATURES
            # -----------------------------

            processed_features = get_features(
                processed_images
            )


            # -----------------------------
            # TRAIN CLASSIFIER
            # -----------------------------

            classifier = KNeighborsClassifier(
                n_neighbors=3
            )

            classifier.fit(
                processed_features[train_indices],
                y_train
            )


            # -----------------------------
            # TEST
            # -----------------------------

            predictions = classifier.predict(
                processed_features[test_indices]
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


        # -----------------------------
        # AVERAGE RESULTS
        # -----------------------------

        all_results[blur_size][
            sharpen_strength
        ] = accuracies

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


for blur_size in blur_levels:

    print(
        "\nBlur level:",
        blur_size,
        "x",
        blur_size
    )

    for sharpen_strength in sharpen_strengths:

        accuracies = all_results[
            blur_size
        ][
            sharpen_strength
        ]

        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)

        if sharpen_strength == 0:
            label = "No sharpening"
        elif sharpen_strength == 1:
            label = "Mild sharpening"
        else:
            label = "Strong sharpening"

        print(
            label,
            "| Mean:",
            round(mean_accuracy * 100, 2),
            "%",
            "| Std:",
            round(std_accuracy * 100, 2),
            "%"
        )