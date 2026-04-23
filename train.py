"""
Huấn luyện mô hình nhận diện sản phẩm
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_processor import DataProcessor
from src.model import ProductRecognitionModel
from src.evaluator import ModelEvaluator

def main():
    print("=" * 70)
    print("HUẤN LUYỆN MÔ HÌNH NHẬN DIỆN SẢN PHẨM")
    print("=" * 70)
    
    # 1. Load dữ liệu
    print("\n[1/5] Đang tải dữ liệu...")
    processor = DataProcessor('data')
    df = processor.load_csv_data('data/products.csv')
    print(f"    ✓ Tải {len(df)} sản phẩm")
    print(f"    ✓ Các category: {df['category'].unique()}")
    
    # 2. Chuẩn bị dữ liệu
    print("\n[2/5] Chuẩn bị dữ liệu...")
    categories = df['category'].unique()
    n_classes = len(categories)
    print(f"    ✓ Số lớp: {n_classes}")
    
    # Load ảnh
    valid_images = []
    valid_labels = []
    
    for idx, row in df.iterrows():
        img_path = row['image_path']
        if os.path.exists(img_path):
            try:
                img = processor.load_image(img_path)
                label = np.where(categories == row['category'])[0][0]
                valid_images.append(img)
                valid_labels.append(label)
            except Exception as e:
                print(f"    ⚠ Lỗi load ảnh {img_path}: {e}")
    
    X = np.array(valid_images)
    y = np.eye(n_classes)[valid_labels]  # One-hot encoding
    
    print(f"    ✓ Tải {len(X)} ảnh thành công")
    print(f"    ✓ Shape: {X.shape}")
    
    # 3. Chia train/test
    print("\n[3/5] Chia dữ liệu train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"    ✓ Train: {len(X_train)} mẫu")
    print(f"    ✓ Test: {len(X_test)} mẫu")
    
    # 4. Xây dựng & huấn luyện mô hình
    print("\n[4/5] Xây dựng và huấn luyện mô hình...")
    model_builder = ProductRecognitionModel(num_classes=n_classes)
    model_builder.build_model(use_pretrained=True)
    model_builder.compile_model(learning_rate=0.001)
    
    history = model_builder.train(
        X_train, y_train,
        epochs=5,
        batch_size=8,
        validation_split=0.2
    )
    print("    ✓ Huấn luyện xong!")
    
    # 5. Đánh giá mô hình
    print("\n[5/5] Đánh giá mô hình...")
    evaluator = ModelEvaluator()
    results = model_builder.evaluate(X_test, y_test)
    print(f"    ✓ Loss: {results['loss']:.4f}")
    print(f"    ✓ Accuracy: {results['accuracy']:.4f}")
    
    # Lưu mô hình
    model_path = 'models/product_model.h5'
    model_builder.save(model_path)
    print(f"    ✓ Mô hình đã lưu: {model_path}")
    
    print("\n" + "=" * 70)
    print("✓ HOÀN THÀNH!")
    print("=" * 70)
    
    return model_builder, evaluator

if __name__ == "__main__":
    model, evaluator = main()
