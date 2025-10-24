import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # ensures src folder is in Python path

import cv2
import random
import numpy as np
from preprocess import load_dataset  # this will now work

# Path to your dataset folder
DATA_DIR = "../dataset"  # adjust if needed
IMG_SIZE = (128, 128)

def main():
    # Load dataset
    X_train, X_test, y_train, y_test = load_dataset(DATA_DIR)

    # Print basic info
    print(f"Training images: {len(X_train)}, Testing images: {len(X_test)}")
    print("First 10 train labels:", y_train[:10])
    
    label_map = {0: "With Mask", 1: "Without Mask"}

    # Show 5 random sample images with labels
    for i in random.sample(range(len(X_train)), 5):
        img = (X_train[i] * 255).astype(np.uint8)  # convert back to 0-255
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # convert RGB to BGR for OpenCV display
        label = label_map[y_train[i]]
        cv2.putText(img, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Sample Image", img)
        cv2.waitKey(1000)  # show each image for 1 second

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
