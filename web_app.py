"""
Web Interface cho hệ thống nhận diện sản phẩm
Sử dụng Flask để tạo demo web
"""
import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import io
import base64

# Import các module của project
from src.data_processor import DataProcessor
from src.model import ProductRecognitionModel

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Đảm bảo thư mục upload tồn tại
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model và data
try:
    model = ProductRecognitionModel(num_classes=5)
    model.load('models/product_model.h5')
    processor = DataProcessor('data')
    df = pd.read_csv('data/products.csv')
    categories = df['category'].unique()
    print("✅ Model và data đã load thành công")
except Exception as e:
    print(f"❌ Lỗi load model: {e}")
    model = None
    categories = ['Điện thoại', 'Laptop', 'Tablet', 'Headphone', 'Camera']

def allowed_file(filename):
    """Kiểm tra file được phép upload"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif'}

def image_to_base64(image_path):
    """Convert image to base64 string"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

@app.route('/')
def home():
    """Trang chủ"""
    return render_template('index.html',
                         title="Hệ thống Nhận diện Sản phẩm",
                         categories=categories)

@app.route('/predict', methods=['POST'])
def predict():
    """API dự đoán sản phẩm"""
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file được upload'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Không có file được chọn'})

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Load và preprocess ảnh
            img = processor.load_image(filepath)

            # Dự đoán
            prediction = model.predict(np.array([img]))[0]
            pred_idx = np.argmax(prediction)
            pred_category = categories[pred_idx]
            confidence = float(prediction[pred_idx] * 100)

            # Top 3 predictions
            top_3_idx = np.argsort(prediction)[-3:][::-1]
            top_3 = []
            for idx in top_3_idx:
                top_3.append({
                    'category': categories[idx],
                    'confidence': float(prediction[idx] * 100)
                })

            # Convert uploaded image to base64
            img_base64 = image_to_base64(filepath)

            return jsonify({
                'success': True,
                'prediction': pred_category,
                'confidence': confidence,
                'top_3': top_3,
                'image': img_base64
            })

        except Exception as e:
            return jsonify({'error': f'Lỗi xử lý: {str(e)}'})
        finally:
            # Xóa file tạm
            if os.path.exists(filepath):
                os.remove(filepath)

    return jsonify({'error': 'File không hợp lệ'})

@app.route('/stats')
def stats():
    """Trang thống kê"""
    try:
        df = pd.read_csv('data/products.csv')

        stats = {
            'total_products': len(df),
            'categories': df['category'].value_counts().to_dict(),
            'avg_price': float(df['price'].mean()),
            'avg_stock': float(df['stock'].mean()),
            'price_range': {
                'min': float(df['price'].min()),
                'max': float(df['price'].max())
            }
        }

        return render_template('stats.html',
                             title="Thống kê Dataset",
                             stats=stats)

    except Exception as e:
        return f"Lỗi: {e}"

@app.route('/demo')
def demo():
    """Trang demo với ảnh mẫu"""
    try:
        # Lấy một số ảnh mẫu từ mỗi category
        sample_images = []
        for cat in categories[:3]:  # Chỉ lấy 3 categories đầu
            cat_name = cat.replace("Điện thoại", "Phone").replace(" ", "")
            cat_dir = f'data/images/{cat_name}'
            if os.path.exists(cat_dir):
                images = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')][:2]
                for img_file in images:
                    img_path = os.path.join(cat_dir, img_file)
                    sample_images.append({
                        'path': img_path,
                        'category': cat,
                        'base64': image_to_base64(img_path)
                    })

        return render_template('demo.html',
                             title="Demo Dự đoán",
                             sample_images=sample_images)

    except Exception as e:
        return f"Lỗi: {e}"

if __name__ == '__main__':
    print("🚀 Khởi động Web Server...")
    print("📱 Truy cập: http://localhost:5000")
    print("❌ Dừng server: Ctrl+C")
    app.run(debug=True, host='0.0.0.0', port=5000)
