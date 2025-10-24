import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = (128, 128)  # resize all images to 128x128

def load_dataset(dataset_dir):
    images = []
    labels = []
    classes = {"with_mask": 0, "without_mask": 1}
    
    for cls_name, label in classes.items():
        cls_path = os.path.join(dataset_dir, cls_name)
        if not os.path.exists(cls_path):
            print(f"Warning: Folder not found: {cls_path}")
            continue
        for fname in os.listdir(cls_path):
            fpath = os.path.join(cls_path, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                img = img.resize(IMG_SIZE)
                img_arr = np.array(img) / 255.0
                images.append(img_arr)
                labels.append(label)
            except Exception as e:
                print(f"Skipping {fpath}: {e}")
    
    X = np.array(images, dtype='float32')
    y = np.array(labels, dtype='int32')
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test
