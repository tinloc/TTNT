"""
Tạo dữ liệu mẫu để test
"""
import os
import numpy as np
import pandas as pd
from PIL import Image

def create_sample_data():
    """Tạo dữ liệu sản phẩm mẫu"""
    
    # Thư mục
    data_dir = 'data'
    img_dir = os.path.join(data_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)
    
    print("=" * 60)
    print("TẠO DỮ LIỆU MẪU")
    print("=" * 60)
    
    # 1. Tạo ảnh mẫu (ngẫu nhiên)
    print("\n1. Tạo ảnh sản phẩm mẫu...")
    product_categories = ['Phone', 'Laptop', 'Tablet', 'Headphone', 'Camera']  # English names
    vietnamese_names = ['Điện thoại', 'Laptop', 'Tablet', 'Headphone', 'Camera']  # For display
    n_images_per_class = 10
    
    image_data = []
    
    for cat_idx, category in enumerate(product_categories):
        cat_dir = os.path.join(img_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        
        for i in range(n_images_per_class):
            # Tạo ảnh ngẫu nhiên (224x224x3)
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            img_name = f"{category}_{i:03d}.jpg"
            img_path = os.path.join(cat_dir, img_name)
            img.save(img_path)
            
            image_data.append({
                'image_path': f'data/images/{category}/{img_name}',
                'product_name': f'{vietnamese_names[cat_idx]} #{i+1}',
                'category': vietnamese_names[cat_idx],  # Vietnamese in CSV
                'price': np.random.randint(1000000, 50000000),  # VNĐ
                'stock': np.random.randint(0, 100)
            })
        
        print(f"   ✓ {vietnamese_names[cat_idx]}: {n_images_per_class} ảnh")
    
    # 2. Tạo CSV
    print("\n2. Tạo file CSV...")
    df = pd.DataFrame(image_data)
    csv_path = os.path.join(data_dir, 'products.csv')
    df.to_csv(csv_path, index=False)
    print(f"   ✓ Lưu: {csv_path}")
    print(f"   ✓ Tổng: {len(df)} sản phẩm")
    
    print("\n" + "=" * 60)
    print("✓ DỮ LIỆU MẪU ĐÃ TẠO!")
    print("=" * 60)
    print("\nCấu trúc dữ liệu:")
    print(df.head(10))
    
    return df

if __name__ == "__main__":
    create_sample_data()
