# 🎯 Hệ thống Nhận diện và Đối soát Thông tin Sản phẩm
## Ứng dụng Deep Learning trong Thương mại Điện tử

[![Python](https://img.shields.io/badge/Python-3.13.1-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-lightgrey.svg)](https://flask.palletsprojects.com/)

## 📋 Mục lục
- [🎯 Tổng quan](#-tổng-quan)
- [🛠️ Cài đặt](#️-cài-đặt)
- [🚀 Sử dụng](#-sử-dụng)
- [📊 Demo](#-demo)
- [🌐 Web Interface](#-web-interface)
- [📈 Cải thiện mô hình](#-cải-thiện-mô-hình)
- [📁 Cấu trúc dự án](#-cấu-trúc-dự-án)
- [🤝 Đóng góp](#-đóng-góp)

## 🎯 Tổng quan

Dự án này phát triển một hệ thống nhận diện và đối soát thông tin sản phẩm sử dụng Deep Learning, nhằm hỗ trợ thương mại điện tử và quản lý kho hàng tự động.

### ✨ Tính năng chính
- 🔍 **Nhận diện category sản phẩm** từ hình ảnh
- 📊 **Đối soát thông tin** sản phẩm tự động
- 🌐 **Web interface** thân thiện với người dùng
- 📈 **Thống kê và báo cáo** chi tiết
- 🔄 **Batch processing** cho nhiều sản phẩm

### 🛠️ Công nghệ sử dụng
- **Deep Learning**: TensorFlow 2.21.0 + Keras
- **Computer Vision**: OpenCV 4.13.0
- **Transfer Learning**: MobileNetV2
- **Web Framework**: Flask 3.0.0
- **Data Processing**: NumPy, Pandas, Scikit-learn

## 🛠️ Cài đặt

### 1. Clone repository
```bash
git clone <repository-url>
cd TTNT
```

### 2. Tạo virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

### 3. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 4. Chuẩn bị dữ liệu
```bash
python create_sample_data.py
```

### 5. Huấn luyện mô hình
```bash
python train.py
```

## 🚀 Sử dụng

### Menu chính
Chạy ứng dụng với menu tương tác:
```bash
python main.py
```

### Các chức năng:
1. **Test môi trường** - Kiểm tra các thư viện đã cài đặt
2. **Tạo dữ liệu mẫu** - Tạo ảnh và thông tin sản phẩm mẫu
3. **Huấn luyện mô hình** - Train mô hình Deep Learning
4. **Dự đoán sản phẩm** - Nhận diện sản phẩm từ ảnh
5. **Demo hệ thống** - Hiển thị tổng quan và thống kê
6. **Web interface** - Chạy ứng dụng web

## 📊 Demo

Chạy demo để xem tổng quan hệ thống:
```bash
python demo.py
```

Demo sẽ hiển thị:
- 📋 Tổng quan dự án
- 📊 Thống kê dữ liệu
- 🤖 Hiệu suất mô hình
- 🔮 Dự đoán mẫu
- 📈 Đề xuất cải thiện

## 🌐 Web Interface

### Khởi động web app
```bash
python web_app.py
```

Truy cập: http://localhost:5000

### Tính năng web:
- 📤 **Upload ảnh** sản phẩm
- 🔍 **Nhận diện real-time**
- 📊 **Thống kê chi tiết**
- 🎯 **Demo với ảnh mẫu**
- 📈 **Biểu đồ trực quan**

## 📈 Cải thiện mô hình

### Dữ liệu
- Thêm dữ liệu thật thay vì ảnh ngẫu nhiên
- Thu thập ảnh chất lượng cao từ nhiều góc độ
- Đa dạng hóa dataset (khác màu sắc, kích thước)

### Huấn luyện
- Tăng số epochs (hiện tại: 5 → 20-50)
- Thêm data augmentation
- Fine-tune các layers của MobileNetV2
- Sử dụng learning rate scheduling

### Kiến trúc
- Thử nghiệm các pre-trained models khác (ResNet, EfficientNet)
- Thêm regularization (Dropout, Batch Normalization)
- Implement ensemble learning

## 📁 Cấu trúc dự án

```
TTNT/
├── 📂 src/                    # Source code
│   ├── __init__.py
│   ├── data_processor.py     # Xử lý dữ liệu và ảnh
│   ├── model.py             # Mô hình Deep Learning
│   └── evaluator.py         # Đánh giá và metrics
├── 📂 data/                  # Dữ liệu
│   ├── images/              # Ảnh sản phẩm
│   └── products.csv         # Thông tin sản phẩm
├── 📂 models/                # Mô hình đã train
├── 📂 templates/            # HTML templates
│   ├── index.html          # Trang upload
│   ├── demo.html           # Trang demo
│   └── stats.html          # Trang thống kê
├── 📂 static/               # Static files (CSS, JS)
├── 📄 main.py              # Menu chính
├── 📄 demo.py              # Demo script
├── 📄 train.py             # Training script
├── 📄 predict.py           # Prediction script
├── 📄 web_app.py           # Flask web app
├── 📄 test_env.py          # Test environment
├── 📄 create_sample_data.py # Tạo dữ liệu mẫu
├── 📄 requirements.txt     # Dependencies
└── 📄 README.md            # Documentation
```

## 🤝 Đóng góp

Chúng tôi hoan nghênh mọi đóng góp! Vui lòng:

1. Fork dự án
2. Tạo feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

## 📄 License

Dự án này được phân phối dưới giấy phép MIT. Xem file `LICENSE` để biết thêm chi tiết.

## 📞 Liên hệ

- **Email**: your-email@example.com
- **GitHub**: [@your-username](https://github.com/your-username)
- **LinkedIn**: [Your LinkedIn](https://linkedin.com/in/your-profile)

---

⭐ **Nếu bạn thấy dự án này hữu ích, hãy cho chúng tôi một ngôi sao!**
```python
from src.data_processor import DataProcessor
from src.model import ProductRecognitionModel
from src.evaluator import ModelEvaluator

# Initialize components
processor = DataProcessor('data')
model = ProductRecognitionModel(num_classes=10)
evaluator = ModelEvaluator()

# Build and compile model
model.build_model(use_pretrained=True)
model.compile_model()
```

## Main Components

### DataProcessor
- Load and preprocess product images
- Image augmentation
- Batch processing
- CSV data loading

### ProductRecognitionModel
- Transfer learning with MobileNetV2
- Custom CNN option
- Model training and evaluation
- Prediction

### ModelEvaluator
- Classification metrics
- Reconciliation scoring
- Confusion matrix visualization
- Performance reporting

## Key Libraries
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Image processing
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning metrics
- **Matplotlib**: Visualization

## Next Steps
1. Add training data to `data/` folder
2. Create Jupyter notebook for experimentation
3. Train model with your product dataset
4. Evaluate reconciliation accuracy
5. Deploy trained model

## Notes
- This setup uses transfer learning with pre-trained MobileNetV2
- GPU support available if CUDA is installed
- Modify model architecture in `src/model.py` as needed
