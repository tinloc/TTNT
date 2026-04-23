#!/usr/bin/env python3
"""
Script để chạy web app một cách dễ dàng
"""
import os
import sys
import subprocess

def main():
    """Chạy web application"""
    print("🚀 Khởi động Web Application...")
    print("=" * 50)

    # Kiểm tra file web_app.py
    if not os.path.exists('web_app.py'):
        print("❌ Không tìm thấy file web_app.py")
        return

    # Kiểm tra Flask
    try:
        import flask
        print(f"✅ Flask {flask.__version__} đã sẵn sàng")
    except ImportError:
        print("❌ Flask chưa được cài đặt")
        print("💡 Chạy: pip install flask werkzeug")
        return

    # Khởi động web app
    try:
        print("🌐 Khởi động server tại http://localhost:5000")
        print("📤 Upload ảnh để nhận diện sản phẩm")
        print("🎯 Truy cập /demo để xem demo với ảnh mẫu")
        print("📊 Truy cập /stats để xem thống kê")
        print("\n🛑 Nhấn Ctrl+C để dừng server\n")

        # Chạy web app
        subprocess.run([sys.executable, 'web_app.py'], check=True)

    except KeyboardInterrupt:
        print("\n\n👋 Đã dừng web server")
    except subprocess.CalledProcessError as e:
        print(f"❌ Lỗi khi chạy web app: {e}")
    except Exception as e:
        print(f"❌ Lỗi không xác định: {e}")

if __name__ == "__main__":
    main()