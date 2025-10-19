"""
Xử lý ảnh siêu âm thai nhi - Tách vùng đầu thai nhi chính xác và chuẩn hóa 224x224
Chuyên biệt cho ảnh ultrasound thai nhi, không phải CT scan sọ não
"""

import os
import cv2
import numpy as np
from pathlib import Path
import shutil
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def detect_fetal_head_ultrasound(image):
    """
    Thuật toán chuyên biệt phát hiện đầu thai nhi trong ảnh siêu âm
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    h, w = gray.shape
    
    # Bước 1: Tiền xử lý đặc biệt cho ultrasound
    # Ultrasound có đặc điểm: vùng thai nhi sáng, nền tối, có nhiễu speckle
    
    # Giảm nhiễu speckle đặc trưng của ultrasound
    denoised = cv2.medianBlur(gray, 5)
    
    # Tăng contrast cho vùng thai nhi
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(denoised)
    
    # Bước 2: Phát hiện vùng sáng (thai nhi) trong ultrasound
    # Sử dụng threshold để tách vùng thai nhi
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Bước 3: Morphological operations để làm sạch
    # Loại bỏ nhiễu nhỏ
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=2)
    
    # Kết nối các vùng gần nhau
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium, iterations=3)
    
    # Bước 4: Tìm contours và lọc theo đặc điểm thai nhi
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Bước 5: Đánh giá contours theo đặc điểm đầu thai nhi
    best_contour = None
    best_score = 0
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Lọc theo diện tích (đầu thai nhi chiếm 10-60% ảnh ultrasound)
        min_area = (w * h) * 0.1
        max_area = (w * h) * 0.6
        
        if area < min_area or area > max_area:
            continue
        
        # Tính các đặc trưng hình học
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        # Độ tròn - đầu thai nhi có hình oval/tròn
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # Convexity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0
        
        # Aspect ratio
        x, y, cw, ch = cv2.boundingRect(contour)
        aspect_ratio = float(cw) / ch
        
        # Vị trí - đầu thai nhi thường ở trung tâm ảnh ultrasound
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            center_dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
            max_dist = np.sqrt((w/2)**2 + (h/2)**2)
            center_score = 1.0 - (center_dist / max_dist)
        else:
            center_score = 0
        
        # Scoring đặc biệt cho thai nhi
        score = (area * 0.3 +                      # Kích thước
                circularity * 2000 * 0.25 +        # Độ tròn
                convexity * 1500 * 0.2 +            # Độ lồi
                center_score * 1000 * 0.15 +        # Vị trí trung tâm
                (1.0 - abs(1.0 - aspect_ratio)) * 800 * 0.1)  # Tỷ lệ gần 1:1
        
        # Điều kiện chất lượng cho thai nhi
        if (circularity > 0.4 and convexity > 0.7 and
            0.7 <= aspect_ratio <= 1.4 and center_score > 0.3 and
            score > best_score):
            best_score = score
            best_contour = contour
    
    if best_contour is None:
        return None
    
    # Bước 6: Tinh chỉnh contour cuối cùng
    epsilon = 0.005 * cv2.arcLength(best_contour, True)
    refined_contour = cv2.approxPolyDP(best_contour, epsilon, True)
    
    return {
        'contour': refined_contour,
        'method': 'FetalHeadUltrasound',
        'score': best_score,
        'binary_image': closed
    }

def advanced_fetal_head_detection(image):
    """
    Thuật toán nâng cao cho phát hiện đầu thai nhi với độ chính xác cao
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    h, w = gray.shape
    
    # Bước 1: Tiền xử lý chuyên sâu cho ultrasound
    # Bilateral filter để giữ biên sắc nét
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Giảm speckle noise đặc trưng ultrasound
    denoised = cv2.medianBlur(bilateral, 5)
    
    # CLAHE mạnh để tăng contrast vùng thai nhi
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(6,6))
    enhanced = clahe.apply(denoised)
    
    # Bước 2: Multi-threshold approach
    candidates = []
    
    # Otsu threshold
    _, otsu_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(("Otsu", otsu_thresh))
    
    # Adaptive threshold cho vùng cục bộ
    adaptive_thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 15, 5)
    candidates.append(("Adaptive", adaptive_thresh))
    
    # Fixed thresholds cho ultrasound (vùng sáng)
    for thresh_val in [60, 80, 100, 120]:
        _, fixed_thresh = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
        candidates.append((f"Fixed_{thresh_val}", fixed_thresh))
    
    # Bước 3: Phân tích từng candidate
    best_result = None
    best_score = 0
    
    for method_name, binary_image in candidates:
        # Morphological operations
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        
        # Làm sạch nhiễu
        cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel_small, iterations=1)
        
        # Kết nối vùng thai nhi
        closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
        
        # Làm mịn biên
        smoothed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel_large, iterations=1)
        
        # Tìm contours
        contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue
        
        for contour in contours:
            score = evaluate_fetal_head_contour(contour, w, h, enhanced)
            
            if score > best_score:
                best_score = score
                best_result = {
                    'contour': contour,
                    'method': f'Advanced_{method_name}',
                    'score': score,
                    'binary_image': smoothed
                }
    
    return best_result

def evaluate_fetal_head_contour(contour, w, h, gray_image):
    """
    Đánh giá contour có phải là đầu thai nhi không
    """
    area = cv2.contourArea(contour)
    
    # Kiểm tra kích thước cho thai nhi
    min_area = (w * h) * 0.08  # 8% diện tích ảnh
    max_area = (w * h) * 0.65  # 65% diện tích ảnh
    
    if area < min_area or area > max_area:
        return 0
    
    # Tính đặc trưng hình học
    x, y, cw, ch = cv2.boundingRect(contour)
    aspect_ratio = float(cw) / ch
    
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    convexity = area / hull_area if hull_area > 0 else 0
    
    # Vị trí trung tâm
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        center_dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
        max_dist = np.sqrt((w/2)**2 + (h/2)**2)
        center_score = 1.0 - (center_dist / max_dist)
    else:
        center_score = 0
    
    # Phân tích intensity bên trong contour
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [contour], 255)
    inner_pixels = gray_image[mask > 0]
    
    if len(inner_pixels) == 0:
        return 0
    
    inner_mean = np.mean(inner_pixels)
    inner_std = np.std(inner_pixels)
    
    # Scoring cho thai nhi
    score = 0
    
    # 1. Aspect ratio (thai nhi gần tròn/oval)
    if 0.75 <= aspect_ratio <= 1.35:
        score += 35
    elif 0.65 <= aspect_ratio <= 1.5:
        score += 25
    elif 0.55 <= aspect_ratio <= 1.7:
        score += 15
    
    # 2. Circularity (quan trọng nhất)
    if circularity > 0.5:
        score += 40
    elif circularity > 0.4:
        score += 30
    elif circularity > 0.3:
        score += 20
    
    # 3. Convexity
    if convexity > 0.85:
        score += 25
    elif convexity > 0.75:
        score += 20
    elif convexity > 0.65:
        score += 15
    
    # 4. Kích thước
    size_ratio = area / (w * h)
    if 0.15 <= size_ratio <= 0.45:
        score += 25
    elif 0.1 <= size_ratio <= 0.6:
        score += 20
    
    # 5. Vị trí trung tâm
    if center_score > 0.6:
        score += 20
    elif center_score > 0.4:
        score += 15
    elif center_score > 0.2:
        score += 10
    
    # 6. Intensity (thai nhi sáng hơn nền)
    if inner_mean > 120:
        score += 15
    elif inner_mean > 90:
        score += 10
    elif inner_mean > 60:
        score += 5
    
    # 7. Độ đồng nhất intensity
    if inner_std < 30:
        score += 10
    elif inner_std < 45:
        score += 6
    
    return score

def extract_fetal_head_centered_224x224(image):
    """
    Tách đầu thai nhi với sọ não nằm chính giữa ảnh 224x224 - theo ảnh mẫu
    Cắt sát biên sọ não và loại bỏ vùng nền không cần thiết
    """
    # Thử các thuật toán theo thứ tự ưu tiên
    algorithms = [
        advanced_fetal_head_detection,
        detect_fetal_head_ultrasound
    ]

    for algorithm in algorithms:
        try:
            result = algorithm(image)
            if result and result.get('contour') is not None:
                contour = result['contour']
                h, w = image.shape[:2]

                # Bước 1: Tạo mask chính xác từ contour
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [contour], 255)

                # Bước 2: Phân tích mật độ để tìm vùng cắt tối ưu
                # Tìm bounding box thực tế từ mask
                coords = np.where(mask > 0)
                if len(coords[0]) == 0:
                    continue

                y_min, y_max = coords[0].min(), coords[0].max()
                x_min, x_max = coords[1].min(), coords[1].max()

                # Bước 3: Phân tích mật độ để co rút biên thông minh
                density_threshold = 0.05  # 5% mật độ tối thiểu

                # Co rút từ trái
                for x in range(x_min, x_max):
                    col_density = np.sum(mask[y_min:y_max+1, x]) / ((y_max - y_min + 1) * 255)
                    if col_density > density_threshold:
                        x_min = x
                        break

                # Co rút từ phải
                for x in range(x_max, x_min, -1):
                    col_density = np.sum(mask[y_min:y_max+1, x]) / ((y_max - y_min + 1) * 255)
                    if col_density > density_threshold:
                        x_max = x
                        break

                # Co rút từ trên
                for y in range(y_min, y_max):
                    row_density = np.sum(mask[y, x_min:x_max+1]) / ((x_max - x_min + 1) * 255)
                    if row_density > density_threshold:
                        y_min = y
                        break

                # Co rút từ dưới
                for y in range(y_max, y_min, -1):
                    row_density = np.sum(mask[y, x_min:x_max+1]) / ((x_max - x_min + 1) * 255)
                    if row_density > density_threshold:
                        y_max = y
                        break

                # Bước 4: Tìm trung tâm thực của sọ não trong vùng đã co rút
                roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
                M = cv2.moments(roi_mask)

                if M["m00"] != 0:
                    # Trung tâm tương đối trong ROI
                    rel_center_x = int(M["m10"] / M["m00"])
                    rel_center_y = int(M["m01"] / M["m00"])

                    # Chuyển về tọa độ tuyệt đối
                    brain_center_x = x_min + rel_center_x
                    brain_center_y = y_min + rel_center_y
                else:
                    # Fallback: dùng center của vùng co rút
                    brain_center_x = (x_min + x_max) // 2
                    brain_center_y = (y_min + y_max) // 2

                # Bước 5: Tính kích thước tối ưu - cắt sát hơn
                brain_width = x_max - x_min + 1
                brain_height = y_max - y_min + 1

                # Lấy kích thước lớn nhất và thêm margin nhỏ (chỉ 8%)
                max_dim = max(brain_width, brain_height)
                safe_radius = int(max_dim * 0.54)  # 54% thay vì 57.5% để cắt sát hơn

                # Bước 6: Tạo vùng cắt vuông với sọ não ở trung tâm
                crop_size = safe_radius * 2

                # Tính tọa độ góc trái trên
                crop_x1 = brain_center_x - safe_radius
                crop_y1 = brain_center_y - safe_radius
                crop_x2 = brain_center_x + safe_radius
                crop_y2 = brain_center_y + safe_radius

                # Bước 7: Xử lý trường hợp vượt biên ảnh
                # Tính offset cần thiết
                offset_x = 0
                offset_y = 0

                if crop_x1 < 0:
                    offset_x = -crop_x1
                    crop_x1 = 0
                    crop_x2 = min(w, crop_x2 + offset_x)

                if crop_y1 < 0:
                    offset_y = -crop_y1
                    crop_y1 = 0
                    crop_y2 = min(h, crop_y2 + offset_y)

                if crop_x2 >= w:
                    offset_x = crop_x2 - w + 1
                    crop_x2 = w - 1
                    crop_x1 = max(0, crop_x1 - offset_x)

                if crop_y2 >= h:
                    offset_y = crop_y2 - h + 1
                    crop_y2 = h - 1
                    crop_y1 = max(0, crop_y1 - offset_y)

                # Bước 8: Đảm bảo vùng cắt là hình vuông hoàn hảo
                actual_w = crop_x2 - crop_x1
                actual_h = crop_y2 - crop_y1

                if actual_w != actual_h:
                    # Điều chỉnh về hình vuông
                    min_dim = min(actual_w, actual_h)

                    # Tính lại từ trung tâm sọ não
                    half_dim = min_dim // 2
                    crop_x1 = max(0, min(w - min_dim, brain_center_x - half_dim))
                    crop_y1 = max(0, min(h - min_dim, brain_center_y - half_dim))
                    crop_x2 = crop_x1 + min_dim
                    crop_y2 = crop_y1 + min_dim

                # Bước 9: Tạo ảnh với nền đen và sọ não ở trung tâm
                cropped_region = image[crop_y1:crop_y2, crop_x1:crop_x2]
                cropped_mask = mask[crop_y1:crop_y2, crop_x1:crop_x2]

                # Tạo ảnh với nền đen, chỉ giữ vùng sọ não
                clean_cropped = np.zeros_like(cropped_region)
                if len(image.shape) == 3:
                    for c in range(3):
                        clean_cropped[:,:,c] = np.where(cropped_mask > 0, cropped_region[:,:,c], 0)
                else:
                    clean_cropped = np.where(cropped_mask > 0, cropped_region, 0)

                # Bước 10: Resize về 224x224 với interpolation tốt nhất
                if clean_cropped.shape[0] > 0 and clean_cropped.shape[1] > 0:
                    # Sử dụng INTER_AREA cho downscaling, INTER_CUBIC cho upscaling
                    if clean_cropped.shape[0] > 224:
                        interpolation = cv2.INTER_AREA
                    else:
                        interpolation = cv2.INTER_CUBIC

                    standardized_head = cv2.resize(clean_cropped, (224, 224), interpolation=interpolation)

                    return standardized_head, (crop_x1, crop_y1, crop_x2, crop_y2), result['method']

        except Exception as e:
            continue

    return None, None, None

def extract_fetal_head_224x224(image):
    """
    Wrapper function để tương thích với code cũ
    """
    return extract_fetal_head_centered_224x224(image)

def process_ultrasound_images():
    """
    Xử lý tất cả ảnh ultrasound trong folder Unqualified_PNG
    """
    # Tạo folder kết quả
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"Processed_Ultrasound_Results_{timestamp}"
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Tạo các thư mục con
    os.makedirs(os.path.join(output_dir, "cropped_heads_224x224"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "detection_visualizations"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "failed_detections"), exist_ok=True)
    
    # Đường dẫn folder ảnh
    input_folder = "Unqualified_PNG"
    
    if not os.path.exists(input_folder):
        print(f"Không tìm thấy folder: {input_folder}")
        return
    
    # Xử lý từng ảnh
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    success_count = 0
    total_count = len(image_files)
    
    print(f"Bắt đầu xử lý {total_count} ảnh ultrasound...")
    
    for i, filename in enumerate(image_files):
        try:
            # Đọc ảnh
            image_path = os.path.join(input_folder, filename)
            image = cv2.imread(image_path)
            
            if image is None:
                print(f"Không thể đọc ảnh: {filename}")
                continue
            
            # Tách đầu thai nhi
            cropped_head, bbox, method = extract_fetal_head_224x224(image)
            
            if cropped_head is not None:
                # Lưu ảnh đã cắt 224x224
                base_name = os.path.splitext(filename)[0]
                output_path = os.path.join(output_dir, "cropped_heads_224x224", f"{base_name}_head_224x224.png")
                cv2.imwrite(output_path, cropped_head)
                
                # Tạo ảnh visualization
                vis_image = image.copy()
                x1, y1, x2, y2 = bbox
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis_image, f"Method: {method}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                vis_path = os.path.join(output_dir, "detection_visualizations", f"{base_name}_detection.png")
                cv2.imwrite(vis_path, vis_image)
                
                success_count += 1
                print(f"✓ [{i+1}/{total_count}] {filename} - Thành công ({method})")
            else:
                # Lưu ảnh thất bại
                failed_path = os.path.join(output_dir, "failed_detections", filename)
                cv2.imwrite(failed_path, image)
                print(f"✗ [{i+1}/{total_count}] {filename} - Thất bại")
                
        except Exception as e:
            print(f"✗ [{i+1}/{total_count}] {filename} - Lỗi: {str(e)}")
    
    print(f"\n=== KẾT QUẢ ===")
    print(f"Tổng số ảnh: {total_count}")
    print(f"Thành công: {success_count}")
    print(f"Thất bại: {total_count - success_count}")
    print(f"Tỷ lệ thành công: {success_count/total_count*100:.1f}%")
    print(f"Kết quả lưu tại: {output_dir}")

if __name__ == "__main__":
    process_ultrasound_images()
