"""
Dự đoán sản phẩm từ ảnh
"""
import os
import numpy as np
import pandas as pd
from src.data_processor import DataProcessor
from src.model import ProductRecognitionModel

def predict_products():
    """Dự đoán category cho ảnh"""
    
    print("=" * 70)
    print("DỰ ĐOÁN CATEGORY SẢN PHẨM")
    print("=" * 70)
    
    # Load CSV để biết categories
    df = pd.read_csv('data/products.csv')
    categories = np.array(df['category'].unique())
    
    # Load mô hình
    print("\n[1/3] Load mô hình...")
    model_builder = ProductRecognitionModel(num_classes=len(categories))
    model_path = 'models/product_model.h5'
    
    if not os.path.exists(model_path):
        print(f"    ✗ Mô hình không tìm thấy: {model_path}")
        print("    ⚠ Chạy train.py trước!")
        return
    
    model_builder.load(model_path)
    print(f"    ✓ Load mô hình từ: {model_path}")
    
    # Load ảnh test
    print("\n[2/3] Load ảnh test...")
    processor = DataProcessor('data')
    
    test_images = []
    test_paths = []
    
    for category in categories:
        cat_dir = f'data/images/{category}'
        if os.path.exists(cat_dir):
            images = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')][:2]
            for img_file in images:
                img_path = os.path.join(cat_dir, img_file)
                img = processor.load_image(img_path)
                test_images.append(img)
                test_paths.append(img_path)
    
    print(f"    ✓ Load {len(test_images)} ảnh test")
    
    # Dự đoán
    print("\n[3/3] Dự đoán...")
    X_test = np.array(test_images)
    predictions = model_builder.predict(X_test)
    
    print("\n" + "-" * 70)
    print("KẾT QUẢ DỰ ĐOÁN")
    print("-" * 70)
    
    for i, (path, pred) in enumerate(zip(test_paths, predictions), 1):
        pred_idx = np.argmax(pred)
        pred_category = categories[pred_idx]
        confidence = pred[pred_idx] * 100
        
        print(f"\n{i}. {os.path.basename(path)}")
        print(f"   Dự đoán: {pred_category} ({confidence:.2f}%)")
        print(f"   Đường dẫn: {path}")
        print(f"   Top 3 khả năng:")
        
        top_3_idx = np.argsort(pred)[-3:][::-1]
        for rank, idx in enumerate(top_3_idx, 1):
            print(f"      {rank}. {categories[idx]}: {pred[idx]*100:.2f}%")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    predict_products()
