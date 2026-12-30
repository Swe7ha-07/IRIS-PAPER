import cv2
import numpy as np
import os
import torch

from PIL import Image
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


# ============================================================
# 1. LOAD DATA
# ============================================================

folders = [
    ("experiment/original", 0),       # Tomato late blight
    ("experiment/apple_scab", 1)      # Apple scab
]

images = []
labels = []

for folder, label in folders:

    for filename in os.listdir(folder):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        path = os.path.join(folder, filename)

        image = cv2.imread(path)

        if image is None:
            continue

        images.append(path)
        labels.append(label)


images = np.array(images)
labels = np.array(labels)

print("Total images:", len(images))


# ============================================================
# 2. DUPLICATE-AWARE GROUPS
# ============================================================

# Images belonging to the same underlying photograph
# must stay in the same train/test split.

duplicate_groups = [

    [
        "experiment/original/20150619d.jpg",
        "experiment/original/IMG_5360.jpg"
    ],

    [
        "experiment/original/924977LateBlightLeaf.jpg",
        "experiment/original/LateBlightLeaf.jpg"
    ],

    [
        "experiment/apple_scab/Apple-Scab1.jpg",
        "experiment/apple_scab/applescab.jpg"
    ]
]


# Start with one group ID per image
group_id = np.arange(len(images))


# Assign the same group ID to duplicate images
for group_number, group in enumerate(duplicate_groups):

    for filename in group:

        matches = np.where(images == filename)[0]

        if len(matches) > 0:

            group_id[matches[0]] = -(group_number + 1)


# Give every normal image its own unique group
next_group = 10000

for i in range(len(group_id)):

    if group_id[i] >= 0:

        group_id[i] = next_group
        next_group += 1


# ============================================================
# 3. DUPLICATE-AWARE TRAIN / TEST SPLIT
# ============================================================

unique_groups = np.unique(group_id)

group_labels = []

for group in unique_groups:

    index = np.where(group_id == group)[0][0]

    group_labels.append(
        labels[index]
    )


group_labels = np.array(group_labels)


train_groups, test_groups = train_test_split(
    unique_groups,
    test_size=0.30,
    random_state=42,
    stratify=group_labels
)


train_indices = [
    i for i in range(len(images))
    if group_id[i] in train_groups
]


test_indices = [
    i for i in range(len(images))
    if group_id[i] in test_groups
]


print("Training images:", len(train_indices))
print("Testing images:", len(test_indices))


# ============================================================
# 4. LOAD PRETRAINED RESNET-18
# ============================================================

print("\nLoading pretrained ResNet-18...")

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(
    weights=weights
)

# Remove classification layer
# so ResNet produces visual features
model.fc = torch.nn.Identity()

model.eval()

preprocess = weights.transforms()


# ============================================================
# 5. FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_features(image):

    # OpenCV uses BGR
    # Convert to RGB
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Convert NumPy array to PIL image
    image_pil = Image.fromarray(
        image_rgb
    )

    # ResNet preprocessing
    tensor = preprocess(
        image_pil
    )

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    # Extract features
    with torch.no_grad():

        feature = model(
            tensor
        )

    return feature.numpy().flatten()


# ============================================================
# 6. EXTRACT CLEAN TRAINING FEATURES
# ============================================================

print("\nExtracting clean training features...")

X_train = []
y_train = []


for index in train_indices:

    image = cv2.imread(
        images[index]
    )

    feature = extract_features(
        image
    )

    X_train.append(feature)

    y_train.append(
        labels[index]
    )


X_train = np.array(X_train)
y_train = np.array(y_train)


print(
    "Features per image:",
    X_train.shape[1]
)


# ============================================================
# 7. TRAIN KNN CLASSIFIER
# ============================================================

print("\nTraining KNN classifier...")

classifier = KNeighborsClassifier(
    n_neighbors=3
)

classifier.fit(
    X_train,
    y_train
)


# ============================================================
# 8. SINGLE IMAGE PREDICTION
# ============================================================

def predict_image(image):

    feature = extract_features(
        image
    )

    prediction = classifier.predict(
        feature.reshape(1, -1)
    )

    return prediction[0]


# ============================================================
# 9. ACCURACY FUNCTION
# ============================================================

def calculate_accuracy(test_images):

    correct = 0

    for image, true_label in test_images:

        prediction = predict_image(
            image
        )

        if prediction == true_label:

            correct += 1


    accuracy = (
        100 * correct / len(test_images)
    )

    return accuracy


# ============================================================
# 10. CLEAN TEST BASELINE
# ============================================================

print("\n========== CLEAN BASELINE ==========")

clean_test_images = []


for index in test_indices:

    image = cv2.imread(
        images[index]
    )

    clean_test_images.append(
        (
            image,
            labels[index]
        )
    )


clean_accuracy = calculate_accuracy(
    clean_test_images
)


print(
    "Clean test accuracy:",
    round(clean_accuracy, 2),
    "%"
)


# ============================================================
# 11. NOISE ROBUSTNESS
# ============================================================

noise_levels = [10, 25, 50]

filter_sizes = [3, 5, 7]

seeds = [1, 2, 3, 4, 5]


print("\n========== NOISE ROBUSTNESS ==========")


for noise_level in noise_levels:

    for filter_size in filter_sizes:

        accuracies = []


        for seed in seeds:

            np.random.seed(
                seed
            )

            test_images = []


            # IMPORTANT:
            # Only TEST images are degraded.
            # Training images remain clean.

            for index in test_indices:

                image = cv2.imread(
                    images[index]
                )


                # Add Gaussian noise
                noise = np.random.normal(
                    0,
                    noise_level,
                    image.shape
                )


                noisy_image = (
                    image.astype(float)
                    + noise
                )


                noisy_image = np.clip(
                    noisy_image,
                    0,
                    255
                ).astype(np.uint8)


                # Median filtering
                filtered_image = cv2.medianBlur(
                    noisy_image,
                    filter_size
                )


                test_images.append(
                    (
                        filtered_image,
                        labels[index]
                    )
                )


            accuracy = calculate_accuracy(
                test_images
            )

            accuracies.append(
                accuracy
            )


        mean_accuracy = np.mean(
            accuracies
        )

        std_accuracy = np.std(
            accuracies
        )


        print(
            "Noise σ =",
            noise_level,
            "|",
            filter_size,
            "x",
            filter_size,
            "|",
            round(mean_accuracy, 2),
            "±",
            round(std_accuracy, 2),
            "%"
        )


# ============================================================
# 12. BLUR ROBUSTNESS
# ============================================================

blur_sizes = [3, 7, 11]

sharpening_strengths = [0, 1, 2]


print("\n========== BLUR ROBUSTNESS ==========")


for blur_size in blur_sizes:

    for strength in sharpening_strengths:

        test_images = []


        for index in test_indices:

            image = cv2.imread(
                images[index]
            )


            # Gaussian blur
            blurred = cv2.GaussianBlur(
                image,
                (
                    blur_size,
                    blur_size
                ),
                0
            )


            # ------------------------------------
            # No sharpening
            # ------------------------------------

            if strength == 0:

                processed = blurred


            # ------------------------------------
            # Sharpening
            # ------------------------------------

            else:

                blurred_float = (
                    blurred.astype(
                        np.float32
                    )
                )


                smooth = cv2.GaussianBlur(
                    blurred,
                    (3, 3),
                    0
                ).astype(
                    np.float32
                )


                amount = (
                    0.5 * strength
                )


                sharpened = (
                    blurred_float
                    +
                    amount *
                    (
                        blurred_float
                        -
                        smooth
                    )
                )


                processed = np.clip(
                    sharpened,
                    0,
                    255
                ).astype(
                    np.uint8
                )


            test_images.append(
                (
                    processed,
                    labels[index]
                )
            )


        accuracy = calculate_accuracy(
            test_images
        )


        if strength == 0:

            label = "No sharpening"

        elif strength == 1:

            label = "Mild sharpening"

        else:

            label = "Strong sharpening"


        print(
            "Blur",
            blur_size,
            "x",
            blur_size,
            "|",
            label,
            "|",
            round(accuracy, 2),
            "%"
        )