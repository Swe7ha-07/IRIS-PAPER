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


# Load images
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


# Load pretrained ResNet-18
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Remove final classification layer
model.fc = torch.nn.Identity()

model.eval()


# Image preprocessing
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Extract features
features = []

print("Extracting visual features...")

with torch.no_grad():

    for image in images:

        tensor = preprocess(image)
        tensor = tensor.unsqueeze(0)

        feature = model(tensor)

        features.append(feature.squeeze().numpy())


X = np.array(features)
y = np.array(labels)


print("Features per image:", X.shape[1])


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# KNN classifier
classifier = KNeighborsClassifier(n_neighbors=3)

classifier.fit(X_train, y_train)

predictions = classifier.predict(X_test)


accuracy = accuracy_score(y_test, predictions)

print("Test images:", len(X_test))
print("Baseline accuracy:", round(accuracy * 100, 2), "%")