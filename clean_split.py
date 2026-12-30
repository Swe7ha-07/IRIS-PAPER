import os
import numpy as np
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# DATASET
# --------------------------------------------------

folders = [
    ("experiment/original", 0),       # Tomato late blight
    ("experiment/apple_scab", 1)       # Apple scab
]

images = []
labels = []

for folder, label in folders:

    for filename in os.listdir(folder):

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        images.append(os.path.join(folder, filename))
        labels.append(label)


images = np.array(images)
labels = np.array(labels)

print("Total images:", len(images))


# --------------------------------------------------
# DUPLICATE GROUPS
# --------------------------------------------------

# Each group contains images that come from the
# same underlying photograph.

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


# --------------------------------------------------
# CREATE GROUP IDs
# --------------------------------------------------

group_id = np.arange(len(images))

for group_number, group in enumerate(duplicate_groups):

    for filename in group:

        matches = np.where(images == filename)[0]

        if len(matches) > 0:
            group_id[matches[0]] = -(group_number + 1)


# Give every normal image its own positive group ID
next_group = 1

for i in range(len(group_id)):

    if group_id[i] >= 0:
        group_id[i] = 10000 + next_group
        next_group += 1


# --------------------------------------------------
# GROUP-LEVEL STRATIFIED SPLIT
# --------------------------------------------------

unique_groups = np.unique(group_id)

group_labels = []

for group in unique_groups:

    index = np.where(group_id == group)[0][0]
    group_labels.append(labels[index])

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


# --------------------------------------------------
# CHECK FOR LEAKAGE
# --------------------------------------------------

train_set = set(train_groups)
test_set = set(test_groups)

overlap = train_set.intersection(test_set)


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n========== CLEAN DATA SPLIT ==========")

print("Training images:", len(train_indices))
print("Testing images:", len(test_indices))

print("Training groups:", len(train_groups))
print("Testing groups:", len(test_groups))

print("Group overlap:", len(overlap))


print("\nTraining class distribution:")

for label in [0, 1]:
    count = sum(labels[i] == label for i in train_indices)
    print("Class", label, ":", count)


print("\nTesting class distribution:")

for label in [0, 1]:
    count = sum(labels[i] == label for i in test_indices)
    print("Class", label, ":", count)


print("\nDuplicate groups kept together: YES")

if len(overlap) == 0:
    print("Leakage between groups: NONE")
else:
    print("WARNING: group overlap detected!")