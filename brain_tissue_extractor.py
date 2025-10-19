import cv2
import numpy as np
from pathlib import Path
import os
import shutil
from datetime import datetime

def extract_brain_tissue(image):
    """
    Tách mô não từ CT scan, loại bỏ xương sọ và cấu trúc xung quanh
    Trả về chỉ phần mô não mềm như trong ảnh minh họa
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    h, w = gray.shape
    
    # Bước 1: Phân tích histogram để xác định ngưỡng mô não
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    
    # Tìm peak chính (thường là mô não)
    # Mô não có intensity trung bình (khoảng 30-120 trong CT)
    brain_range_start = 20
    brain_range_end = 150
    
    # Tìm ngưỡng tối ưu cho mô não
    brain_hist = hist[brain_range_start:brain_range_end]
    if len(brain_hist) > 0:
        peak_idx = np.argmax(brain_hist) + brain_range_start
        # Sử dụng Otsu trong vùng mô não
        brain_region = np.where((gray >= brain_range_start) & (gray <= brain_range_end), gray, 0)
        _, brain_thresh = cv2.threshold(brain_region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # Fallback: sử dụng ngưỡng cố định
        _, brain_thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
    
    # Bước 2: Loại bỏ xương sọ (có intensity cao)
    # Xương sọ thường có intensity > 150-200
    skull_mask = gray > 180
    brain_thresh[skull_mask] = 0
    
    # Bước 3: Loại bỏ nền và noise
    # Áp dụng morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    
    # Loại bỏ noise nhỏ
    brain_clean = cv2.morphologyEx(brain_thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Điền lỗ nhỏ
    brain_filled = cv2.morphologyEx(brain_clean, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # Bước 4: Tìm vùng mô não chính (largest connected component)
    contours, _ = cv2.findContours(brain_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, None
    
    # Lọc contours theo diện tích và hình dạng
    valid_contours = []
    min_area = (h * w) * 0.01  # Tối thiểu 1% diện tích ảnh
    max_area = (h * w) * 0.8   # Tối đa 80% diện tích ảnh
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Kiểm tra tỷ lệ khung hình (não thường gần tròn)
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = cw / ch if ch > 0 else 0
            if 0.5 < aspect_ratio < 2.0:  # Tỷ lệ hợp lý
                valid_contours.append((contour, area))
    
    if not valid_contours:
        return None, None
    
    # Chọn contour lớn nhất (mô não chính)
    main_contour = max(valid_contours, key=lambda x: x[1])[0]
    
    # Bước 5: Tạo mask cuối cùng cho mô não
    brain_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(brain_mask, [main_contour], 255)
    
    # Bước 6: Áp dụng mask để tách mô não
    brain_tissue = np.zeros_like(image)
    if len(image.shape) == 3:
        for c in range(3):
            brain_tissue[:,:,c] = np.where(brain_mask > 0, image[:,:,c], 0)
    else:
        brain_tissue = np.where(brain_mask > 0, image, 0)
    
    # Bước 7: Tìm bounding box chính xác của mô não
    coords = np.where(brain_mask > 0)
    if len(coords[0]) == 0:
        return None, None
        
    y1, y2 = coords[0].min(), coords[0].max()
    x1, x2 = coords[1].min(), coords[1].max()
    
    # Thêm margin nhỏ
    margin = 5
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(w, x2 + margin)
    y2 = min(h, y2 + margin)
    
    return brain_tissue, (x1, y1, x2, y2)

def process_brain_tissue_224x224(image):
    """
    Xử lý hoàn chỉnh: tách mô não và chuẩn hóa về 224x224
    """
    brain_tissue, bbox = extract_brain_tissue(image)
    
    if brain_tissue is None or bbox is None:
        return None
    
    x1, y1, x2, y2 = bbox
    
    # Cắt vùng mô não
    cropped_brain = brain_tissue[y1:y2, x1:x2]
    
    # Tạo hình vuông
    h, w = cropped_brain.shape[:2]
    max_dim = max(h, w)
    
    # Tạo canvas vuông với nền đen
    if len(cropped_brain.shape) == 3:
        square_brain = np.zeros((max_dim, max_dim, 3), dtype=cropped_brain.dtype)
    else:
        square_brain = np.zeros((max_dim, max_dim), dtype=cropped_brain.dtype)
    
    # Căn giữa mô não trong canvas vuông
    start_y = (max_dim - h) // 2
    start_x = (max_dim - w) // 2
    
    if len(cropped_brain.shape) == 3:
        square_brain[start_y:start_y+h, start_x:start_x+w] = cropped_brain
    else:
        square_brain[start_y:start_y+h, start_x:start_x+w] = cropped_brain
    
    # Resize về 224x224
    brain_224 = cv2.resize(square_brain, (224, 224), interpolation=cv2.INTER_AREA)
    
    return brain_224

def main():
    """
    Xử lý tất cả ảnh trong thư mục với thuật toán tách mô não mới
    """
    input_dir = "Unqualified_PNG"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"Brain_Tissue_Results_{timestamp}"
    
    # Tạo thư mục đầu ra
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Tạo các thư mục con
    os.makedirs(os.path.join(output_dir, "brain_tissue_224x224"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "failed_extractions"), exist_ok=True)
    
    # Lấy danh sách ảnh
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    print(f"Tìm thấy {len(image_files)} ảnh để xử lý")
    
    successful = 0
    failed = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"Đang xử lý {i}/{len(image_files)}: {image_path.name}")
        
        try:
            # Đọc ảnh
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  ❌ Không thể đọc ảnh")
                failed += 1
                continue
            
            # Tách mô não và chuẩn hóa về 224x224
            brain_224 = process_brain_tissue_224x224(image)
            
            if brain_224 is not None:
                # Lưu ảnh mô não 224x224
                output_path = os.path.join(output_dir, "brain_tissue_224x224", f"{image_path.stem}_brain.png")
                cv2.imwrite(output_path, brain_224)
                print(f"  ✅ Tách mô não thành công")
                successful += 1
            else:
                # Lưu ảnh thất bại
                failed_path = os.path.join(output_dir, "failed_extractions", f"{image_path.stem}_failed.png")
                cv2.imwrite(failed_path, image)
                print(f"  ❌ Không tách được mô não")
                failed += 1
                
        except Exception as e:
            print(f"  ❌ Lỗi xử lý: {e}")
            failed += 1
    
    print(f"\n=== KẾT QUẢ TÁCH MÔ NÃO ===")
    print(f"Tổng số ảnh: {len(image_files)}")
    print(f"Tách thành công: {successful}")
    print(f"Thất bại: {failed}")
    print(f"Tỷ lệ thành công: {successful/len(image_files)*100:.1f}%")
    print(f"\n📁 Kết quả được lưu tại: {output_dir}")
    print(f"  - Mô não 224x224: {output_dir}/brain_tissue_224x224/")
    print(f"  - Ảnh thất bại: {output_dir}/failed_extractions/")

if __name__ == "__main__":
    main()
