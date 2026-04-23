"""
Script chính - Chạy từng bước
"""
import os
import subprocess
import sys

def run_command(cmd, description):
    """Chạy lệnh và in thông báo"""
    print("\n" + "=" * 70)
    print(f"▶ {description}")
    print("=" * 70)
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
        if result.returncode == 0:
            print(f"✓ Hoàn thành: {description}")
        else:
            print(f"✗ Lỗi: {description}")
        return result.returncode == 0
    except Exception as e:
        print(f"✗ Lỗi khi chạy: {e}")
        return False

def main():
    print("\n" + "=" * 70)
    print("HỆ THỐNG NHẬN DIỆN VÀ ĐỐI SOÁT THÔNG TIN SẢN PHẨM")
    print("=" * 70)
    
    # Menu
    menu = """
    Chọn tác vụ:
    1. Kiểm tra môi trường
    2. Tạo dữ liệu mẫu
    3. Huấn luyện mô hình
    4. Dự đoán sản phẩm
    5. Chạy tất cả (1→2→3→4)
    0. Thoát
    
    Nhập lựa chọn (0-5): """
    
    while True:
        choice = input(menu).strip()
        
        if choice == '1':
            run_command(f"{sys.executable} test_env.py", "Kiểm tra môi trường")
        
        elif choice == '2':
            run_command(f"{sys.executable} create_sample_data.py", "Tạo dữ liệu mẫu")
        
        elif choice == '3':
            run_command(f"{sys.executable} train.py", "Huấn luyện mô hình")
        
        elif choice == '4':
            run_command(f"{sys.executable} predict.py", "Dự đoán sản phẩm")
        
        elif choice == '5':
            print("\n▶ Chạy toàn bộ quy trình...")
            run_command(f"{sys.executable} test_env.py", "Kiểm tra môi trường")
            run_command(f"{sys.executable} create_sample_data.py", "Tạo dữ liệu mẫu")
            run_command(f"{sys.executable} train.py", "Huấn luyện mô hình")
            run_command(f"{sys.executable} predict.py", "Dự đoán sản phẩm")
            print("\n" + "=" * 70)
            print("✓ TẤT CẢ BƯỚC ĐÃ HOÀN THÀNH!")
            print("=" * 70)
        
        elif choice == '0':
            print("Tạm biệt! 👋")
            break
        
        else:
            print("✗ Lựa chọn không hợp lệ!")

if __name__ == "__main__":
    main()
