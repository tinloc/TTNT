"""
Data processing module for product recognition and reconciliation
"""
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path


class DataProcessor:
    """Process product images and data"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        
    def load_image(self, image_path, target_size=(224, 224)):
        """Load and preprocess image"""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img / 255.0  # Normalize to [0, 1]
        
        return img
    
    def load_batch(self, image_paths, target_size=(224, 224)):
        """Load batch of images"""
        images = []
        for path in image_paths:
            img = self.load_image(path, target_size)
            images.append(img)
        return np.array(images)
    
    def load_csv_data(self, csv_path):
        """Load product data from CSV"""
        return pd.read_csv(csv_path)
    
    def augment_image(self, image):
        """Basic image augmentation"""
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
        if np.random.random() > 0.5:
            angle = np.random.randint(-15, 15)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h))
        
        return image


if __name__ == "__main__":
    processor = DataProcessor()
    print("DataProcessor initialized successfully")
