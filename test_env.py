"""
Test environment - Kiểm tra xem các thư viện đã cài đặt chưa
"""
import sys
print("=" * 60)
print("KIỂM TRA MÔIT TRƯỜNG PYTHON")
print("=" * 60)

print(f"\nPython Version: {sys.version}")
print(f"Python Path: {sys.executable}")

# Test các thư viện chính
libraries = {
    'TensorFlow': 'tensorflow',
    'OpenCV': 'cv2',
    'NumPy': 'numpy',
    'Pandas': 'pandas',
    'Matplotlib': 'matplotlib',
    'Scikit-learn': 'sklearn'
}

print("\n" + "=" * 60)
print("KIỂM TRA CÁC THƯ VIỆN")
print("=" * 60)

failed = []
for name, module in libraries.items():
    try:
        lib = __import__(module)
        version = getattr(lib, '__version__', 'N/A')
        print(f"✓ {name:20} - Version: {version}")
    except ImportError:
        print(f"✗ {name:20} - CHƯA CÀI ĐẶT")
        failed.append(name)

print("\n" + "=" * 60)
if not failed:
    print("✓ TẤT CẢ THƯ VIỆN ĐÃ CÀI ĐẶT - SẴN SÀNG BẮTĐẦU!")
else:
    print(f"⚠ Còn {len(failed)} thư viện chưa cài đặt:")
    for lib in failed:
        print(f"  - {lib}")
    print("\nChạy lệnh: pip install -r requirements.txt")
print("=" * 60)
