"""
Demo Hệ thống Nhận diện và Đối soát Thông tin Sản phẩm
Hiển thị kết quả một cách trực quan và chuyên nghiệp
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from src.data_processor import DataProcessor
from src.model import ProductRecognitionModel
from src.evaluator import ModelEvaluator

def print_header():
    """In header đẹp mắt"""
    print("\n" + "="*80)
    print("🎯 HỆ THỐNG NHẬN DIỆN VÀ ĐỐI SOÁT THÔNG TIN SẢN PHẨM")
    print("   Ứng dụng Deep Learning trong Thương mại Điện tử")
    print("="*80)

def show_project_overview():
    """Hiển thị tổng quan dự án"""
    print("\n📋 TỔNG QUAN DỰ ÁN")
    print("-" * 50)

    print("🎯 MỤC TIÊU:")
    print("   • Nhận diện category sản phẩm từ hình ảnh")
    print("   • Đối soát thông tin sản phẩm tự động")
    print("   • Hỗ trợ thương mại điện tử và quản lý kho")

    print("\n🛠️ CÔNG NGHỆ SỬ DỤNG:")
    print("   • Deep Learning: TensorFlow 2.21.0 + Keras")
    print("   • Computer Vision: OpenCV 4.13.0")
    print("   • Transfer Learning: MobileNetV2")
    print("   • Data Processing: NumPy, Pandas")

    print("\n📊 HIỆN TRẠNG:")
    print("   • Mô hình: Đã huấn luyện với 5 epochs")
    print("   • Dataset: 50 ảnh mẫu (5 categories)")
    print("   • Accuracy: ~35% (có thể cải thiện với dữ liệu thật)")

def show_data_statistics():
    """Hiển thị thống kê dữ liệu"""
    print("\n📊 THỐNG KÊ DỮ LIỆU")
    print("-" * 50)

    try:
        df = pd.read_csv('data/products.csv')
        print(f"📁 Tổng số sản phẩm: {len(df)}")

        print("\n📂 Phân bố theo category:")
        category_stats = df['category'].value_counts()
        for cat, count in category_stats.items():
            print(f"   • {cat}: {count} sản phẩm")

        print("\n💰 Thống kê giá:")
        print(f"   • Trung bình: {df['price'].mean():.2f} VND")
        print(f"   • Tối đa: {df['price'].max():.2f} VND")
        print(f"   • Tối thiểu: {df['price'].min():.2f} VND")

        print("\n📦 Thống kê tồn kho:")
        print(f"   • Trung bình: {df['stock'].mean():.1f} sản phẩm")
        print(f"   • Tối đa: {df['stock'].max()} sản phẩm")
        print(f"   • Tối thiểu: {df['stock'].min()} sản phẩm")

    except FileNotFoundError:
        print("❌ Không tìm thấy file data/products.csv")
        print("💡 Chạy 'python create_sample_data.py' để tạo dữ liệu mẫu")

def show_model_performance():
    """Hiển thị hiệu suất mô hình"""
    print("\n🤖 HIỆU SUẤT MÔ HÌNH")
    print("-" * 50)

    model_path = 'models/product_model.h5'
    if not os.path.exists(model_path):
        print("❌ Chưa có mô hình đã huấn luyện")
        print("💡 Chạy 'python train.py' để huấn luyện mô hình")
        return

    try:
        # Load model
        model = ProductRecognitionModel(num_classes=5)
        model.load(model_path)
        print("✅ Mô hình đã load thành công")

        # Load test data
        processor = DataProcessor('data')
        df = pd.read_csv('data/products.csv')
        categories = df['category'].unique()

        # Load một số ảnh test
        test_images = []
        test_labels = []

        for cat in categories:
            cat_dir = f'data/images/{cat.replace("Điện thoại", "Phone").replace(" ", "")}'
            if os.path.exists(cat_dir):
                images = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')][:2]
                for img_file in images:
                    img_path = os.path.join(cat_dir, img_file)
                    img = processor.load_image(img_path)
                    test_images.append(img)
                    test_labels.append(cat)
                    if len(test_images) >= 10:  # Chỉ test 10 ảnh
                        break
                if len(test_images) >= 10:
                    break

        if test_images:
            X_test = np.array(test_images)
            predictions = model.predict(X_test)

            print(f"\n🧪 Kết quả test trên {len(test_images)} ảnh:")

            correct = 0
            for i, (pred, true_label) in enumerate(zip(predictions, test_labels)):
                pred_idx = np.argmax(pred)
                pred_cat = categories[pred_idx]
                confidence = pred[pred_idx] * 100

                is_correct = pred_cat == true_label
                if is_correct:
                    correct += 1

                status = "✅" if is_correct else "❌"
                print(f"   {status} {img_file}: Dự đoán '{predicted}' - Thực tế '{actual}'")

            accuracy = correct / len(test_images) * 100
            print(f"\n🎯 Độ chính xác trên tập test: {accuracy:.1f}%")
    except Exception as e:
        print(f"❌ Lỗi khi kiểm tra mô hình: {e}")

def show_prediction_demo():
    """Demo dự đoán sản phẩm"""
    print("\n🔮 DEMO DỰ ĐOÁN SẢN PHẨM")
    print("-" * 50)

    model_path = 'models/product_model.h5'
    if not os.path.exists(model_path):
        print("❌ Chưa có mô hình để demo")
        return

    try:
        # Load model và data
        model = ProductRecognitionModel(num_classes=5)
        model.load(model_path)

        processor = DataProcessor('data')
        df = pd.read_csv('data/products.csv')
        categories = df['category'].unique()

        # Chọn ngẫu nhiên một số ảnh để demo
        demo_images = []
        demo_paths = []

        for cat in categories[:3]:  # Chỉ demo 3 categories đầu
            cat_name = cat.replace("Điện thoại", "Phone").replace(" ", "")
            cat_dir = f'data/images/{cat_name}'
            if os.path.exists(cat_dir):
                images = [f for f in os.listdir(cat_dir) if f.endswith('.jpg')][:1]
                for img_file in images:
                    img_path = os.path.join(cat_dir, img_file)
                    img = processor.load_image(img_path)
                    demo_images.append(img)
                    demo_paths.append((img_path, cat))

        if demo_images:
            print("🖼️ Dự đoán cho các sản phẩm mẫu:")
            print("-" * 50)

            X_demo = np.array(demo_images)
            predictions = model.predict(X_demo)

            for i, (pred, (img_path, true_cat)) in enumerate(zip(predictions, demo_paths)):
                pred_idx = np.argmax(pred)
                pred_cat = categories[pred_idx]
                confidence = pred[pred_idx] * 100

                print(f"\n{i+1}. {os.path.basename(img_path)}")
                print(f"   Thực tế: {true_cat}")
                print(f"   Dự đoán: {pred_cat} (độ tin cậy: {confidence:.2f})")
                print("   Top 3 dự đoán:")
                top_3_idx = np.argsort(pred)[-3:][::-1]
                for rank, idx in enumerate(top_3_idx, 1):
                    print(f"      {rank}. {categories[idx]} ({pred[idx]:.2f})")

    except Exception as e:
        print(f"❌ Lỗi trong demo: {e}")

def show_next_steps():
    """Hiển thị các bước tiếp theo"""
    print("\n🚀 CÁC BƯỚC TIẾP THEO")
    print("-" * 50)

    print("📈 CẢI THIỆN MÔ HÌNH:")
    print("   • Thêm dữ liệu thật thay vì ảnh ngẫu nhiên")
    print("   • Tăng số epochs (hiện tại: 5)")
    print("   • Thêm data augmentation")
    print("   • Fine-tune các layers của MobileNetV2")

    print("\n🌐 PHÁT TRIỂN ỨNG DỤNG:")
    print("   • Tạo web interface với Flask/Django")
    print("   • API REST cho mobile app")
    print("   • Batch processing cho nhiều sản phẩm")
    print("   • Real-time prediction")

    print("\n📊 MỞ RỘNG TÍNH NĂNG:")
    print("   • OCR để đọc text trên sản phẩm")
    print("   • Object detection (YOLO, SSD)")
    print("   • Recommendation system")
    print("   • Price comparison")

def create_visual_report():
    """Tạo báo cáo trực quan"""
    print("\n📊 TẠO BÁO CÁO TRỰC QUAN")
    print("-" * 50)

    try:
        df = pd.read_csv('data/products.csv')

        # Plot 1: Phân bố categories
        plt.figure(figsize=(12, 8))

        plt.subplot(2, 2, 1)
        category_counts = df['category'].value_counts()
        plt.bar(category_counts.index, category_counts.values)
        plt.title('Phân bố sản phẩm theo category')
        plt.xticks(rotation=45)
        plt.ylabel('Số lượng')

        # Plot 2: Phân bố giá
        plt.subplot(2, 2, 2)
        plt.hist(df['price'], bins=20, edgecolor='black')
        plt.title('Phân bố giá sản phẩm')
        plt.xlabel('Giá (VNĐ)')
        plt.ylabel('Số lượng')

        # Plot 3: Scatter plot giá vs tồn kho
        plt.subplot(2, 2, 3)
        plt.scatter(df['price'], df['stock'], alpha=0.6)
        plt.title('Giá vs Tồn kho')
        plt.xlabel('Giá (VNĐ)')
        plt.ylabel('Tồn kho')

        # Plot 4: Box plot giá theo category
        plt.subplot(2, 2, 4)
        df.boxplot(column='price', by='category', figsize=(8, 6))
        plt.title('Phân bố giá theo category')
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig('results/data_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("✅ Đã tạo báo cáo: results/data_analysis.png")

    except Exception as e:
        print(f"❌ Lỗi tạo báo cáo: {e}")

def main():
    """Main demo function"""
    print_header()
    show_project_overview()
    show_data_statistics()
    show_model_performance()
    show_prediction_demo()
    show_next_steps()
    create_visual_report()

    print("\n" + "="*80)
    print("🎉 DEMO HOÀN THÀNH!")
    print("   Dự án Deep Learning cho nhận diện sản phẩm đã sẵn sàng!")
    print("="*80)

if __name__ == "__main__":
    main()
