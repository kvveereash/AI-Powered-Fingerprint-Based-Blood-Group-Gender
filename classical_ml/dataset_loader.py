import os

def load_dataset(base_path):
    paths = []
    labels = []

    for label in os.listdir(base_path):
        class_dir = os.path.join(base_path, label)
        if not os.path.isdir(class_dir):
            continue

        for img in os.listdir(class_dir):
            paths.append(os.path.join(class_dir, img))
            labels.append(label)

    return paths, labels
