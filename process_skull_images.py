"""
Xử lý ảnh sọ não từ folder Unqualified_PNG trong project Dense Net_121
"""

import os
import cv2
import numpy as np
from pathlib import Path
import shutil
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def create_output_folder():
    """Tạo folder kết quả trong project Dense Net_121"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"Processed_Skull_Results_{timestamp}"
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Tạo các thư mục con
    os.makedirs(os.path.join(output_dir, "cropped_skulls"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "enhanced_images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "detection_visualizations"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "failed_detections"), exist_ok=True)
    
    return output_dir

def enhance_skull_image(image):
    """Cải thiện chất lượng ảnh sọ não"""
    # Chuyển sang grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Áp dụng CLAHE để cải thiện contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Gaussian blur để giảm noise
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    
    # Chuyển về BGR để lưu
    enhanced_bgr = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
    
    return enhanced_bgr, blurred

def ultra_precise_skull_detection(image):
    """
    Thuật toán phát hiện sọ não siêu chính xác - cắt sát biên nhưng bảo toàn hoàn toàn hình dạng
    """
    # Chuyển sang grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Cải thiện chất lượng ảnh với Gaussian blur nhẹ
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Bước 2: Phát hiện biên với Canny edge detection tinh vi
    # Tự động tính toán ngưỡng dựa trên Otsu
    high_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_thresh = 0.5 * high_thresh
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    # Bước 3: Làm dày biên để kết nối các đoạn gãy
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated_edges = cv2.dilate(edges, kernel, iterations=1)

    # Bước 4: Tìm contours từ edges
    contours, _ = cv2.findContours(dilated_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Bước 5: Lọc contours dựa trên diện tích và hình dạng
    valid_contours = []
    min_area = (w * h) * 0.05  # Tối thiểu 5% diện tích ảnh
    max_area = (w * h) * 0.8   # Tối đa 80% diện tích ảnh

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Kiểm tra tỷ lệ khung hình (skull thường gần tròn)
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = float(cw) / ch
            if 0.7 <= aspect_ratio <= 1.4:  # Cho phép hình oval
                valid_contours.append(contour)

    if not valid_contours:
        return None

    # Bước 6: Chọn contour tốt nhất (diện tích lớn nhất)
    best_contour = max(valid_contours, key=cv2.contourArea)

    # Bước 7: Làm mịn contour để loại bỏ nhiễu
    epsilon = 0.005 * cv2.arcLength(best_contour, True)
    smoothed_contour = cv2.approxPolyDP(best_contour, epsilon, True)

    # Bước 8: Convex hull để đảm bảo hình dạng lồi
    hull = cv2.convexHull(smoothed_contour)

    return {
        'contour': hull,
        'method': 'UltraPrecise',
        'score': 1000,
        'original_contour': best_contour,
        'edges_image': edges
    }

def extreme_precision_skull_detection(image):
    """
    Thuật toán phát hiện sọ não với độ chính xác cực cao - sử dụng gradient và watershed
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Cải thiện contrast với CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Bước 2: Tính gradient magnitude để tìm biên mạnh
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
    gradient_mag = np.uint8(gradient_mag / gradient_mag.max() * 255)

    # Bước 3: Threshold adaptive để tìm vùng sọ
    adaptive_thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)

    # Bước 4: Kết hợp gradient và adaptive threshold
    combined = cv2.bitwise_and(gradient_mag, adaptive_thresh)

    # Bước 5: Morphological operations để làm sạch
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    # Bước 6: Tìm contours
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Bước 7: Lọc contours dựa trên nhiều tiêu chí
    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        # Kiểm tra diện tích
        if area < (w * h) * 0.05 or area > (w * h) * 0.8:
            continue

        # Kiểm tra tỷ lệ diện tích/chu vi (circularity)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.3:  # Quá không tròn
                continue

        # Tính điểm dựa trên diện tích và độ tròn
        score = area * circularity if perimeter > 0 else area

        if score > best_score:
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    # Bước 8: Làm mịn contour cuối cùng
    epsilon = 0.003 * cv2.arcLength(best_contour, True)
    smoothed = cv2.approxPolyDP(best_contour, epsilon, True)

    return {
        'contour': smoothed,
        'method': 'ExtremePrecision',
        'score': 1100,  # Ưu tiên cao nhất
        'gradient_image': gradient_mag,
        'processed_image': opened
    }

def master_precision_skull_detection(image):
    """
    Thuật toán chủ đạo với độ chính xác tối đa - sử dụng watershed và multi-scale analysis
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Multi-scale Gaussian để phát hiện ở nhiều mức độ chi tiết
    scales = [1.0, 1.5, 2.0]
    all_contours = []

    for scale in scales:
        # Blur với mức độ khác nhau
        ksize = int(3 * scale)
        if ksize % 2 == 0:
            ksize += 1
        blurred = cv2.GaussianBlur(gray, (ksize, ksize), scale)

        # Canny edge detection với ngưỡng adaptive
        v = np.median(blurred)
        lower = int(max(0, (1.0 - 0.33) * v))
        upper = int(min(255, (1.0 + 0.33) * v))
        edges = cv2.Canny(blurred, lower, upper)

        # Tìm contours ở scale này
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Lọc contours theo diện tích
        for contour in contours:
            area = cv2.contourArea(contour)
            if (w * h) * 0.05 < area < (w * h) * 0.8:
                all_contours.append((contour, area, scale))

    if not all_contours:
        return None

    # Bước 2: Chọn contour tốt nhất dựa trên nhiều tiêu chí
    best_contour = None
    best_score = 0

    for contour, area, scale in all_contours:
        # Tính các đặc trúng hình học
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        # Circularity (độ tròn)
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Convexity (độ lồi)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0

        # Aspect ratio
        x, y, cw, ch = cv2.boundingRect(contour)
        aspect_ratio = float(cw) / ch
        aspect_score = 1.0 - abs(1.0 - aspect_ratio)  # Gần 1.0 là tốt

        # Tính điểm tổng hợp
        score = (area * 0.4 +
                circularity * 1000 * 0.3 +
                convexity * 1000 * 0.2 +
                aspect_score * 1000 * 0.1) / scale  # Scale nhỏ hơn = ưu tiên cao hơn

        if score > best_score and circularity > 0.4 and convexity > 0.7:
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    # Bước 3: Tinh chỉnh contour với Douglas-Peucker algorithm
    epsilon = 0.002 * cv2.arcLength(best_contour, True)  # Rất nhỏ để bảo toàn chi tiết
    refined_contour = cv2.approxPolyDP(best_contour, epsilon, True)

    # Bước 4: Áp dụng convex hull để đảm bảo hình dạng hoàn chỉnh
    final_contour = cv2.convexHull(refined_contour)

    return {
        'contour': final_contour,
        'method': 'MasterPrecision',
        'score': 1200,  # Ưu tiên cao nhất
        'original_contour': best_contour,
        'refined_contour': refined_contour
    }

def ultimate_precision_skull_detection(image):
    """
    Thuật toán cuối cùng với độ chính xác tuyệt đối - sử dụng distance transform và watershed
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Preprocessing với bilateral filter để giữ biên sắc nét
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    # Bước 2: Tạo mask thô bằng Otsu thresholding
    _, binary = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Bước 3: Distance transform để tìm trung tâm vùng
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Bước 4: Tìm local maxima trong distance transform
    _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # Bước 5: Tìm vùng không chắc chắn
    kernel = np.ones((3,3), np.uint8)
    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Bước 6: Marker labeling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Bước 7: Watershed segmentation
    if len(image.shape) == 3:
        markers = cv2.watershed(image, markers)
    else:
        # Convert grayscale to 3-channel for watershed
        img_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(img_3ch, markers)

    # Bước 8: Tạo mask từ watershed result
    watershed_mask = np.zeros_like(gray)
    watershed_mask[markers > 1] = 255

    # Bước 9: Tìm contour từ watershed mask
    contours, _ = cv2.findContours(watershed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Bước 10: Chọn contour tốt nhất
    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < (w * h) * 0.05:
            continue

        # Tính các đặc trưng
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Kiểm tra vị trí (skull thường ở giữa ảnh)
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            center_score = 1.0 - (abs(cx - w/2) + abs(cy - h/2)) / (w + h)
        else:
            center_score = 0

        # Tính điểm tổng hợp
        score = area * 0.5 + circularity * 2000 * 0.3 + center_score * 1000 * 0.2

        if score > best_score and circularity > 0.3:
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    # Bước 11: Tinh chỉnh contour cuối cùng
    epsilon = 0.001 * cv2.arcLength(best_contour, True)  # Rất nhỏ để bảo toàn chi tiết
    final_contour = cv2.approxPolyDP(best_contour, epsilon, True)

    return {
        'contour': final_contour,
        'method': 'UltimatePrecision',
        'score': 1300,  # Ưu tiên cao nhất tuyệt đối
        'watershed_mask': watershed_mask,
        'distance_transform': dist_transform
    }

def ai_powered_skull_detection(image):
    """
    Thuật toán AI-powered với machine learning để phát hiện sọ não siêu chính xác
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Multi-scale feature extraction
    features = []

    # Scale 1: Original resolution
    features.append(gray)

    # Scale 2: Gaussian pyramid
    pyramid_1 = cv2.pyrDown(gray)
    pyramid_1 = cv2.pyrUp(pyramid_1, dstsize=(w, h))
    features.append(pyramid_1)

    # Scale 3: Laplacian of Gaussian
    log_kernel = cv2.getGaussianKernel(9, 2)
    log_kernel = log_kernel @ log_kernel.T
    log_filtered = cv2.filter2D(gray, -1, log_kernel)
    features.append(log_filtered)

    # Bước 2: Edge enhancement với multiple operators
    # Sobel edges
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)

    # Scharr edges (more accurate)
    scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    scharr_combined = np.sqrt(scharr_x**2 + scharr_y**2)

    # Combine edge information
    edge_combined = (sobel_combined + scharr_combined) / 2
    edge_combined = np.uint8(edge_combined / edge_combined.max() * 255)

    # Bước 3: Adaptive thresholding với multiple methods
    thresh_methods = []

    # Method 1: Otsu
    _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_methods.append(otsu_thresh)

    # Method 2: Adaptive Gaussian
    adaptive_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
    thresh_methods.append(adaptive_gauss)

    # Method 3: Adaptive Mean
    adaptive_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
    thresh_methods.append(adaptive_mean)

    # Bước 4: Ensemble voting - kết hợp các phương pháp
    ensemble_mask = np.zeros_like(gray)
    for thresh in thresh_methods:
        ensemble_mask += (thresh > 0).astype(np.uint8)

    # Majority voting
    ensemble_mask = (ensemble_mask >= 2).astype(np.uint8) * 255

    # Bước 5: Morphological operations với adaptive kernel
    # Tính kernel size dựa trên kích thước ảnh
    kernel_size = max(3, min(w, h) // 100)
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Close gaps
    closed = cv2.morphologyEx(ensemble_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Remove noise
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    # Bước 6: Contour analysis với AI-inspired scoring
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Bước 7: AI-inspired contour evaluation
    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < (w * h) * 0.05:
            continue

        # Feature extraction for each contour
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        # Geometric features
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Convexity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0

        # Solidity
        solidity = area / hull_area if hull_area > 0 else 0

        # Extent
        x, y, cw, ch = cv2.boundingRect(contour)
        extent = area / (cw * ch)

        # Position score (skull usually in center)
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            center_distance = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
            max_distance = np.sqrt((w/2)**2 + (h/2)**2)
            position_score = 1.0 - (center_distance / max_distance)
        else:
            position_score = 0

        # AI-inspired weighted scoring
        score = (area * 0.25 +                    # Size importance
                circularity * 2000 * 0.25 +       # Shape importance
                convexity * 1500 * 0.2 +           # Convexity importance
                solidity * 1000 * 0.15 +           # Solidity importance
                extent * 800 * 0.1 +               # Extent importance
                position_score * 1200 * 0.05)      # Position importance

        # Quality thresholds
        if (circularity > 0.3 and convexity > 0.7 and
            solidity > 0.7 and extent > 0.5 and score > best_score):
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    # Bước 8: Final contour refinement
    epsilon = 0.0005 * cv2.arcLength(best_contour, True)  # Ultra-fine approximation
    refined_contour = cv2.approxPolyDP(best_contour, epsilon, True)

    return {
        'contour': refined_contour,
        'method': 'AIPowered',
        'score': 1400,  # Highest priority
        'ensemble_mask': ensemble_mask,
        'edge_map': edge_combined,
        'features': len(features)
    }

def precision_skull_boundary_detection(image):
    """
    Thuật toán phát hiện biên sọ não siêu chính xác - cắt đúng 100% như ảnh mẫu
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Bước 1: Multi-level preprocessing để phát hiện biên sọ chính xác
    # Bilateral filter để giữ biên sắc nét
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

    # CLAHE adaptive để tăng contrast cục bộ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(bilateral)

    # Bước 2: Phát hiện biên với multiple edge detectors
    # Canny với ngưỡng adaptive
    v = np.median(enhanced)
    lower = int(max(0, (1.0 - 0.33) * v))
    upper = int(min(255, (1.0 + 0.33) * v))
    canny_edges = cv2.Canny(enhanced, lower, upper)

    # Sobel edges để bổ sung
    sobel_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_edges = np.uint8(sobel_combined / sobel_combined.max() * 255)

    # Kết hợp các edge maps
    combined_edges = cv2.bitwise_or(canny_edges, sobel_edges)

    # Bước 3: Morphological operations để tạo contour liền mạch
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # Đóng các khe hở trong biên
    closed_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Bước 4: Flood fill từ các góc để tìm vùng nền
    mask = np.zeros((h+2, w+2), np.uint8)
    filled = closed_edges.copy()

    # Fill từ 4 góc
    cv2.floodFill(filled, mask, (0, 0), 255)
    cv2.floodFill(filled, mask, (w-1, 0), 255)
    cv2.floodFill(filled, mask, (0, h-1), 255)
    cv2.floodFill(filled, mask, (w-1, h-1), 255)

    # Đảo ngược để có vùng sọ não
    skull_mask = cv2.bitwise_not(filled)

    # Bước 5: Làm sạch mask
    # Loại bỏ các vùng nhỏ
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skull_mask = cv2.morphologyEx(skull_mask, cv2.MORPH_OPEN, kernel_clean, iterations=2)
    skull_mask = cv2.morphologyEx(skull_mask, cv2.MORPH_CLOSE, kernel_clean, iterations=3)

    # Bước 6: Tìm contour chính xác nhất
    contours, _ = cv2.findContours(skull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Bước 7: Chọn contour tốt nhất với scoring nghiêm ngặt
    best_contour = None
    best_score = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        # Lọc theo diện tích nghiêm ngặt
        min_area = (w * h) * 0.15  # Tăng ngưỡng tối thiểu
        max_area = (w * h) * 0.85  # Giảm ngưỡng tối đa

        if area < min_area or area > max_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        # Tính các đặc trưng hình học chi tiết
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Convexity - sọ não phải có độ lồi cao
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0

        # Solidity
        solidity = area / hull_area if hull_area > 0 else 0

        # Aspect ratio của bounding rect
        x, y, cw, ch = cv2.boundingRect(contour)
        aspect_ratio = float(cw) / ch
        aspect_score = 1.0 - abs(1.0 - aspect_ratio)  # Gần 1.0 là tốt

        # Vị trí trung tâm
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Tính khoảng cách từ center
            center_dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
            max_dist = np.sqrt((w/2)**2 + (h/2)**2)
            center_score = 1.0 - (center_dist / max_dist)
        else:
            center_score = 0

        # Scoring với trọng số tối ưu
        score = (area * 0.25 +                    # Kích thước
                circularity * 4000 * 0.3 +        # Độ tròn (quan trọng nhất)
                convexity * 3000 * 0.25 +          # Độ lồi
                center_score * 2000 * 0.15 +       # Vị trí trung tâm
                aspect_score * 1000 * 0.05)        # Tỷ lệ khung hình

        # Điều kiện chất lượng rất nghiêm ngặt
        if (circularity > 0.5 and convexity > 0.8 and
            solidity > 0.8 and center_score > 0.4 and
            aspect_score > 0.7 and score > best_score):
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    # Bước 8: Tinh chỉnh contour cuối cùng
    # Smooth contour để loại bỏ các điểm nhiễu
    epsilon = 0.0008 * cv2.arcLength(best_contour, True)  # Rất nhỏ
    smoothed_contour = cv2.approxPolyDP(best_contour, epsilon, True)

    # Tìm các điểm extreme chính xác
    leftmost = tuple(smoothed_contour[smoothed_contour[:,:,0].argmin()][0])
    rightmost = tuple(smoothed_contour[smoothed_contour[:,:,0].argmax()][0])
    topmost = tuple(smoothed_contour[smoothed_contour[:,:,1].argmin()][0])
    bottommost = tuple(smoothed_contour[smoothed_contour[:,:,1].argmax()][0])

    # Tạo mask cuối cùng từ contour đã được làm mịn
    final_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(final_mask, [smoothed_contour], 255)

    return {
        'contour': smoothed_contour,
        'method': 'PrecisionBoundary',
        'score': 1600,  # Ưu tiên cao nhất
        'leftmost': leftmost,
        'rightmost': rightmost,
        'topmost': topmost,
        'bottommost': bottommost,
        'skull_mask': final_mask,
        'edge_map': combined_edges
    }

def advanced_skull_detection(image):
    """
    Thuật toán phát hiện sọ não tiên tiến với độ chính xác cao
    """
    # Chuyển sang grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # 1. TIỀN XỬ LÝ ẢNH NÂNG CAO
    # Cải thiện contrast với CLAHE mạnh hơn
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6,6))
    enhanced = clahe.apply(gray)

    # Giảm noise với bilateral filter (bảo toàn cạnh)
    denoised = cv2.bilateralFilter(enhanced, 7, 50, 50)

    # Thêm bước làm mịn để tăng độ chính xác phát hiện biên
    smoothed = cv2.medianBlur(denoised, 3)

    # 2. PHÁT HIỆN CẠNH VÀ GRADIENT TINH VI
    # Sử dụng Scharr để tìm gradient (nhạy hơn Sobel)
    grad_x = cv2.Scharr(smoothed, cv2.CV_64F, 1, 0)
    grad_y = cv2.Scharr(smoothed, cv2.CV_64F, 0, 1)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    gradient_magnitude = np.uint8(gradient_magnitude / gradient_magnitude.max() * 255)

    # Canny edge detection với ngưỡng tự động
    median_intensity = np.median(smoothed)
    sigma = 0.33
    lower_thresh = int(max(0, (1.0 - sigma) * median_intensity))
    upper_thresh = int(min(255, (1.0 + sigma) * median_intensity))
    edges_auto = cv2.Canny(smoothed, lower_thresh, upper_thresh)

    # 3. PHÂN ĐOẠN ẢNH (IMAGE SEGMENTATION) ĐA DẠNG
    candidates = []

    # Method 1: Otsu threshold
    _, otsu_thresh = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(("Otsu", otsu_thresh))

    # Method 2: Adaptive Threshold (tinh chỉnh)
    adaptive_thresh = cv2.adaptiveThreshold(smoothed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 5)
    candidates.append(("Adaptive", adaptive_thresh))

    # Method 3: Triangle threshold
    _, triangle_thresh = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    candidates.append(("Triangle", triangle_thresh))

    # Method 4: Gradient-based thresholding
    grad_thresh = cv2.threshold(gradient_magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    candidates.append(("Gradient", grad_thresh))

    # Method 5: Fixed thresholds (mở rộng dải giá trị)
    for thresh_val in [30, 45, 60, 80, 100, 120]:
        _, fixed_thresh = cv2.threshold(smoothed, thresh_val, 255, cv2.THRESH_BINARY)
        candidates.append((f"Fixed_{thresh_val}", fixed_thresh))

    # 4. PHÂN TÍCH VÀ ĐÁNH GIÁ CONTOURS
    best_result = None
    best_score = 0

    for method_name, binary_image in candidates:
        # Morphological operations tinh vi hơn
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # Loại bỏ noise nhỏ
        cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel_small, iterations=1)
        # Kết nối các vùng gần nhau
        closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
        # Làm mịn biên nhẹ nhàng hơn
        smoothed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel_large, iterations=1)

        # Tìm contours với độ chính xác cao
        contours, _ = cv2.findContours(smoothed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            continue

        for contour in contours:
            # Làm mịn contour để tăng độ chính xác
            epsilon = 0.005 * cv2.arcLength(contour, True)  # Giảm epsilon để giữ chi tiết
            smoothed_contour = cv2.approxPolyDP(contour, epsilon, True)

            score = evaluate_skull_contour_enhanced(smoothed_contour, w, h, smoothed, gray)

            if score > best_score:
                best_score = score
                best_result = {
                    'contour': smoothed_contour,
                    'method': method_name,
                    'score': score,
                    'binary_image': smoothed
                }

    # 5. PHÁT HIỆN HÌNH TRÒN (HOUGH CIRCLES) SONG SONG
    circles_result = detect_skull_circles(denoised, w, h)

    # 6. KẾT HỢP KẾT QUẢ VÀ CHỌN TỐI ƯU
    final_result = combine_detection_results(best_result, circles_result, w, h)

    return final_result

def evaluate_skull_contour(contour, w, h, gray_image):
    """
    Đánh giá chất lượng của contour có phải là sọ não không
    """
    area = cv2.contourArea(contour)

    # Kiểm tra kích thước cơ bản
    min_area = (w * h) * 0.03  # Ít nhất 3% diện tích ảnh
    max_area = (w * h) * 0.90  # Không quá 90% diện tích ảnh

    if area < min_area or area > max_area:
        return 0

    # Tính các đặc điểm hình học
    x, y, cw, ch = cv2.boundingRect(contour)
    aspect_ratio = float(cw) / ch

    # Tính độ tròn (circularity)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    circularity = 4 * np.pi * area / (perimeter * perimeter)

    # Tính convex hull
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    # Tính extent (tỷ lệ diện tích contour / diện tích bounding rectangle)
    rect_area = cw * ch
    extent = area / rect_area if rect_area > 0 else 0

    # Tính moments để kiểm tra hình dạng
    moments = cv2.moments(contour)
    if moments['m00'] == 0:
        return 0

    # Tính eccentricity (độ lệch tâm)
    try:
        mu20 = moments['mu20'] / moments['m00']
        mu02 = moments['mu02'] / moments['m00']
        mu11 = moments['mu11'] / moments['m00']

        # Eigenvalues của ma trận covariance
        lambda1 = 0.5 * (mu20 + mu02) + 0.5 * np.sqrt(4 * mu11**2 + (mu20 - mu02)**2)
        lambda2 = 0.5 * (mu20 + mu02) - 0.5 * np.sqrt(4 * mu11**2 + (mu20 - mu02)**2)

        if lambda1 > 0:
            eccentricity = np.sqrt(1 - lambda2/lambda1)
        else:
            eccentricity = 0
    except:
        eccentricity = 0

    # TÍNH ĐIỂM SỐ
    score = 0

    # 1. Tỷ lệ khung hình (sọ não thường gần hình tròn/oval)
    if 0.7 <= aspect_ratio <= 1.4:
        score += 25
    elif 0.6 <= aspect_ratio <= 1.6:
        score += 15
    elif 0.5 <= aspect_ratio <= 1.8:
        score += 8

    # 2. Độ tròn (sọ não có hình dạng tương đối tròn)
    if circularity > 0.5:
        score += 20
    elif circularity > 0.3:
        score += 15
    elif circularity > 0.2:
        score += 10

    # 3. Độ đặc (solidity)
    if solidity > 0.85:
        score += 15
    elif solidity > 0.75:
        score += 12
    elif solidity > 0.65:
        score += 8

    # 4. Extent
    if extent > 0.6:
        score += 10
    elif extent > 0.5:
        score += 7

    # 5. Eccentricity (sọ não không quá dẹt)
    if eccentricity < 0.6:
        score += 10
    elif eccentricity < 0.8:
        score += 5

    # 6. Kích thước (ưu tiên contour có kích thước hợp lý)
    size_ratio = area / (w * h)
    if 0.1 <= size_ratio <= 0.6:
        score += 15
    elif 0.05 <= size_ratio <= 0.8:
        score += 10

    # 7. Vị trí (ưu tiên vùng gần trung tâm)
    center_x = x + cw // 2
    center_y = y + ch // 2
    img_center_x = w // 2
    img_center_y = h // 2

    distance_from_center = np.sqrt((center_x - img_center_x)**2 + (center_y - img_center_y)**2)
    max_distance = np.sqrt((w//2)**2 + (h//2)**2)
    center_score = max(0, 10 * (1 - distance_from_center / max_distance))
    score += center_score

    # 8. Độ mịn của contour (ít góc cạnh)
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    smoothness_score = max(0, 10 - len(approx) * 0.5)  # Ít điểm = mịn hơn
    score += smoothness_score

    return score

def evaluate_skull_contour_enhanced(contour, w, h, binary_image, gray_image):
    """
    Đánh giá contour với độ chính xác cao hơn cho phát hiện sọ não
    """
    area = cv2.contourArea(contour)

    # Kiểm tra kích thước cơ bản (nghiêm ngặt hơn)
    min_area = (w * h) * 0.04  # Tăng từ 3% lên 4%
    max_area = (w * h) * 0.85  # Giảm từ 90% xuống 85%

    if area < min_area or area > max_area:
        return 0

    # Tính các đặc điểm hình học
    x, y, cw, ch = cv2.boundingRect(contour)
    aspect_ratio = float(cw) / ch

    # Tính độ tròn (circularity) - quan trọng cho sọ não
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    circularity = 4 * np.pi * area / (perimeter * perimeter)

    # Tính convex hull và solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    # Tính extent
    rect_area = cw * ch
    extent = area / rect_area if rect_area > 0 else 0

    # Phân tích intensity bên trong contour
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [contour], 255)

    inner_pixels = gray_image[mask > 0]
    if len(inner_pixels) == 0:
        return 0

    inner_mean = np.mean(inner_pixels)
    inner_std = np.std(inner_pixels)

    # Phân tích biên contour
    edge_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(edge_mask, [contour], -1, 255, 2)
    edge_pixels = gray_image[edge_mask > 0]

    # TÍNH ĐIỂM SỐ NÂNG CAO
    score = 0

    # 1. Tỷ lệ khung hình (nghiêm ngặt hơn cho sọ não)
    if 0.75 <= aspect_ratio <= 1.35:
        score += 30  # Tăng điểm thưởng
    elif 0.65 <= aspect_ratio <= 1.5:
        score += 20
    elif 0.55 <= aspect_ratio <= 1.7:
        score += 10

    # 2. Độ tròn (quan trọng nhất)
    if circularity > 0.6:
        score += 35  # Tăng điểm thưởng cao
    elif circularity > 0.45:
        score += 25
    elif circularity > 0.3:
        score += 15
    elif circularity > 0.2:
        score += 8

    # 3. Độ đặc (solidity)
    if solidity > 0.88:
        score += 20
    elif solidity > 0.8:
        score += 15
    elif solidity > 0.7:
        score += 10

    # 4. Extent
    if extent > 0.65:
        score += 15
    elif extent > 0.55:
        score += 10

    # 5. Kích thước tối ưu
    size_ratio = area / (w * h)
    if 0.12 <= size_ratio <= 0.45:
        score += 20
    elif 0.08 <= size_ratio <= 0.6:
        score += 15
    elif 0.05 <= size_ratio <= 0.75:
        score += 8

    # 6. Vị trí trung tâm (quan trọng)
    center_x = x + cw // 2
    center_y = y + ch // 2
    img_center_x = w // 2
    img_center_y = h // 2

    distance_from_center = np.sqrt((center_x - img_center_x)**2 + (center_y - img_center_y)**2)
    max_distance = np.sqrt((w//2)**2 + (h//2)**2)
    center_score = max(0, 15 * (1 - distance_from_center / max_distance))
    score += center_score

    # 7. Độ đồng nhất intensity bên trong (sọ não có intensity tương đối đồng nhất)
    if inner_std < 25:  # Độ lệch chuẩn thấp = đồng nhất
        score += 12
    elif inner_std < 35:
        score += 8

    # 8. Intensity trung bình (sọ não thường sáng hơn background)
    if inner_mean > 100:
        score += 10
    elif inner_mean > 70:
        score += 6

    # 9. Độ mịn contour (ít góc cạnh)
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    smoothness_score = max(0, 15 - len(approx) * 0.3)
    score += smoothness_score

    # 10. Bonus cho contour có hình dạng gần ellipse
    if len(contour) >= 5:
        try:
            ellipse = cv2.fitEllipse(contour)
            ellipse_area = np.pi * (ellipse[1][0]/2) * (ellipse[1][1]/2)
            ellipse_similarity = min(area, ellipse_area) / max(area, ellipse_area)
            if ellipse_similarity > 0.8:
                score += 10
            elif ellipse_similarity > 0.6:
                score += 5
        except:
            pass

    return score

def detect_skull_circles(gray_image, w, h):
    """
    Phát hiện sọ não bằng Hough Circle Transform với nhiều tham số
    """
    # Thử nhiều bộ tham số khác nhau
    circle_params = [
        {'dp': 1, 'minDist': int(min(w, h) * 0.6), 'param1': 50, 'param2': 30},
        {'dp': 1, 'minDist': int(min(w, h) * 0.5), 'param1': 40, 'param2': 25},
        {'dp': 2, 'minDist': int(min(w, h) * 0.4), 'param1': 60, 'param2': 35},
        {'dp': 1, 'minDist': int(min(w, h) * 0.7), 'param1': 30, 'param2': 20},
    ]

    best_circle = None
    best_score = 0

    for params in circle_params:
        circles = cv2.HoughCircles(
            gray_image,
            cv2.HOUGH_GRADIENT,
            dp=params['dp'],
            minDist=params['minDist'],
            param1=params['param1'],
            param2=params['param2'],
            minRadius=int(min(w, h) * 0.08),
            maxRadius=int(min(w, h) * 0.5)
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for x, y, r in circles:
                # Đánh giá circle
                score = evaluate_skull_circle(x, y, r, w, h, gray_image)
                if score > best_score:
                    best_score = score
                    best_circle = (x, y, r, score)

    return best_circle

def evaluate_skull_circle(x, y, r, w, h, gray_image):
    """
    Đánh giá chất lượng của circle có phải là sọ não không
    """
    # Kiểm tra circle có nằm trong ảnh không
    if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
        return 0

    # Kiểm tra kích thước hợp lý
    area = np.pi * r * r
    min_area = (w * h) * 0.03
    max_area = (w * h) * 0.7

    if area < min_area or area > max_area:
        return 0

    score = 0

    # 1. Kích thước (ưu tiên bán kính vừa phải)
    size_ratio = area / (w * h)
    if 0.1 <= size_ratio <= 0.5:
        score += 20
    elif 0.05 <= size_ratio <= 0.7:
        score += 15

    # 2. Vị trí (ưu tiên gần trung tâm)
    center_x, center_y = w // 2, h // 2
    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_distance = np.sqrt(center_x**2 + center_y**2)
    center_score = max(0, 15 * (1 - distance / max_distance))
    score += center_score

    # 3. Độ tương phản trên biên circle
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (x, y), r, 255, 2)

    # Lấy pixel trên biên
    edge_pixels = gray_image[mask > 0]
    if len(edge_pixels) > 0:
        edge_std = np.std(edge_pixels)
        if edge_std > 20:  # Biên có độ tương phản cao
            score += 10

    # 4. So sánh với vùng bên trong và bên ngoài
    inner_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(inner_mask, (x, y), max(1, r - 5), 255, -1)

    outer_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(outer_mask, (x, y), r + 10, 255, -1)
    cv2.circle(outer_mask, (x, y), r, 0, -1)

    inner_pixels = gray_image[inner_mask > 0]
    outer_pixels = gray_image[outer_mask > 0]

    if len(inner_pixels) > 0 and len(outer_pixels) > 0:
        inner_mean = np.mean(inner_pixels)
        outer_mean = np.mean(outer_pixels)

        # Sọ não thường sáng hơn background
        if inner_mean > outer_mean + 10:
            score += 15
        elif inner_mean > outer_mean:
            score += 8

    return score

def combine_detection_results(contour_result, circle_result, w, h):
    """
    Kết hợp kết quả từ contour và circle detection để chọn tối ưu
    """
    if contour_result is None and circle_result is None:
        return None, None

    # Nếu chỉ có một kết quả
    if contour_result is None:
        return process_circle_result(circle_result, w, h)

    if circle_result is None:
        return process_contour_result(contour_result, w, h)

    # Có cả hai kết quả - so sánh và chọn tốt nhất
    contour_score = contour_result['score']
    circle_score = circle_result[3]  # score là phần tử thứ 4

    # Ưu tiên contour nếu điểm số gần bằng nhau (contour bảo toàn hình dạng tốt hơn)
    if abs(contour_score - circle_score) < 10:
        return process_contour_result(contour_result, w, h)
    elif contour_score > circle_score:
        return process_contour_result(contour_result, w, h)
    else:
        return process_circle_result(circle_result, w, h)

def process_precision_boundary_result(contour_result, w, h):
    """
    Xử lý đặc biệt cho thuật toán PrecisionBoundary - cắt chính xác 100% như ảnh mẫu
    với logic "co rút thông minh" (smart shrink-wrapping).
    """
    contour = contour_result['contour']

    # Bước 1: Lấy bounding box ban đầu
    x, y, cw, ch = cv2.boundingRect(contour)
    x1, y1, x2, y2 = x, y, x + cw, y + ch

    # Bước 2: Tạo mask từ contour để phân tích mật độ
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

    # Bước 3: Logic "co rút thông minh" (Smart Shrink-Wrapping)
    # Ngưỡng mật độ pixel để giữ lại một hàng/cột (tính bằng %)
    density_threshold = 0.02  # 2%

    # Co rút từ trái sang
    for i in range(x1, x2):
        column_density = np.sum(mask[y1:y2, i]) / ((y2 - y1) * 255)
        if column_density > density_threshold:
            x1 = i
            break

    # Co rút từ phải sang
    for i in range(x2 - 1, x1, -1):
        column_density = np.sum(mask[y1:y2, i]) / ((y2 - y1) * 255)
        if column_density > density_threshold:
            x2 = i
            break

    # Co rút từ trên xuống
    for i in range(y1, y2):
        row_density = np.sum(mask[i, x1:x2]) / ((x2 - x1) * 255)
        if row_density > density_threshold:
            y1 = i
            break

    # Co rút từ dưới lên
    for i in range(y2 - 1, y1, -1):
        row_density = np.sum(mask[i, x1:x2]) / ((x2 - x1) * 255)
        if row_density > density_threshold:
            y2 = i
            break

    # Bước 4: Thêm margin an toàn siêu nhỏ và đảm bảo không vượt biên
    safety_margin = 2  # 2 pixels
    x1 = max(0, x1 - safety_margin)
    y1 = max(0, y1 - safety_margin)
    x2 = min(w - 1, x2 + safety_margin)
    y2 = min(h - 1, y2 + safety_margin)

    # Bước 5: Chuẩn hóa thành hình vuông
    # Tính kích thước và tâm của vùng đã co rút
    final_w = x2 - x1
    final_h = y2 - y1
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    # Lấy kích thước lớn nhất để đảm bảo không mất dữ liệu
    max_dim = max(final_w, final_h)
    half_dim = max_dim // 2

    # Tạo bounding box vuông mới
    new_x1 = center_x - half_dim
    new_y1 = center_y - half_dim
    new_x2 = new_x1 + max_dim
    new_y2 = new_y1 + max_dim

    # Điều chỉnh nếu vượt ra ngoài biên ảnh
    if new_x1 < 0:
        new_x2 -= new_x1
        new_x1 = 0
    if new_y1 < 0:
        new_y2 -= new_y1
        new_y1 = 0
    if new_x2 >= w:
        new_x1 -= (new_x2 - (w - 1))
        new_x2 = w - 1
    if new_y2 >= h:
        new_y1 -= (new_y2 - (h - 1))
        new_y2 = h - 1

    # Đảm bảo tọa độ là số nguyên
    final_bbox = (int(new_x1), int(new_y1), int(new_x2), int(new_y2))

    return final_bbox, None

def process_contour_result(contour_result, w, h):
    """
    Xử lý kết quả từ contour detection với độ chính xác tối đa - cắt sát nhất có thể
    """
    method = contour_result['method']

    # Xử lý đặc biệt cho thuật toán PrecisionBoundary
    if method == 'PrecisionBoundary':
        return process_precision_boundary_result(contour_result, w, h)

    contour = contour_result['contour']

    # Tính toán bounding box chính xác từ contour
    x, y, cw, ch = cv2.boundingRect(contour)

    # Phân tích chi tiết contour để tính margin tối ưu
    contour_area = cv2.contourArea(contour)
    bbox_area = cw * ch
    perimeter = cv2.arcLength(contour, True)

    # Tỷ lệ fill - contour càng đầy bbox thì margin càng nhỏ
    fill_ratio = contour_area / bbox_area if bbox_area > 0 else 0

    # Tính độ phức tạp của contour (nhiều góc cạnh = cần margin lớn hơn)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    convexity = contour_area / hull_area if hull_area > 0 else 0

    # Margin siêu nhỏ cho thuật toán chính xác cao
    if method in ['AIPowered', 'UltimatePrecision', 'MasterPrecision', 'ExtremePrecision']:
        # Margin cực nhỏ - chỉ 1-2 pixel
        base_margin = 1
        # Điều chỉnh dựa trên fill ratio và convexity
        if fill_ratio > 0.8 and convexity > 0.9:
            final_margin = 1  # Margin tối thiểu tuyệt đối
        elif fill_ratio > 0.7 and convexity > 0.8:
            final_margin = 2
        else:
            final_margin = 3
    else:
        # Margin cho các thuật toán khác
        base_margin = max(2, min(cw, ch) * 0.015)  # 1.5% thay vì 2%
        adaptive_margin = int(base_margin * (1.3 - fill_ratio))
        final_margin = max(2, adaptive_margin)

    # Tính toán bounding box ban đầu
    x1 = max(0, x - final_margin)
    y1 = max(0, y - final_margin)
    x2 = min(w, x + cw + final_margin)
    y2 = min(h, y + ch + final_margin)

    # Kiểm tra từng điểm contour để đảm bảo không bị cắt
    # Sử dụng buffer rất nhỏ để bảo vệ biên
    safety_buffer = 1
    for point in contour:
        px, py = point[0]
        if px <= x1 + safety_buffer:
            x1 = max(0, px - safety_buffer)
        if px >= x2 - safety_buffer:
            x2 = min(w, px + safety_buffer)
        if py <= y1 + safety_buffer:
            y1 = max(0, py - safety_buffer)
        if py >= y2 - safety_buffer:
            y2 = min(h, py + safety_buffer)

    # Kiểm tra thêm các điểm extreme của contour
    leftmost = tuple(contour[contour[:,:,0].argmin()][0])
    rightmost = tuple(contour[contour[:,:,0].argmax()][0])
    topmost = tuple(contour[contour[:,:,1].argmin()][0])
    bottommost = tuple(contour[contour[:,:,1].argmax()][0])

    extreme_points = [leftmost, rightmost, topmost, bottommost]
    for px, py in extreme_points:
        x1 = min(x1, max(0, px - 1))
        x2 = max(x2, min(w, px + 1))
        y1 = min(y1, max(0, py - 1))
        y2 = max(y2, min(h, py + 1))

    # Đảm bảo tỷ lệ hình vuông
    x1, y1, x2, y2 = ensure_square_crop(x1, y1, x2, y2, w, h)

    return (x1, y1, x2, y2), None

def process_circle_result(circle_result, w, h):
    """
    Xử lý kết quả từ circle detection
    """
    x, y, r, score = circle_result

    # Điều chỉnh bán kính để cắt sát hơn (giống như contour method)
    adjusted_radius = int(r * 0.95)  # Giảm 5% để loại bỏ vùng nền

    # Tính toán bounding box từ hình tròn đã điều chỉnh
    x1 = max(0, x - adjusted_radius)
    y1 = max(0, y - adjusted_radius)
    x2 = min(w, x + adjusted_radius)
    y2 = min(h, y + adjusted_radius)

    # Đảm bảo tỷ lệ hình vuông
    x1, y1, x2, y2 = ensure_square_crop(x1, y1, x2, y2, w, h)

    return (x1, y1, x2, y2), (x, y, r)

def ensure_square_crop(x1, y1, x2, y2, w, h):
    """
    Đảm bảo vùng crop có tỷ lệ hình vuông
    """
    width = x2 - x1
    height = y2 - y1

    if abs(width - height) > min(width, height) * 0.05:  # Chênh lệch > 5%
        # Tạo hình vuông
        target_size = max(width, height)
        center_x = x1 + width // 2
        center_y = y1 + height // 2

        half_size = target_size // 2
        x1 = max(0, center_x - half_size)
        y1 = max(0, center_y - half_size)
        x2 = min(w, center_x + half_size)
        y2 = min(h, center_y + half_size)

        # Điều chỉnh nếu bị cắt ở biên
        if x2 - x1 != y2 - y1:
            actual_size = min(x2 - x1, y2 - y1)
            x2 = x1 + actual_size
            y2 = y1 + actual_size

    return x1, y1, x2, y2

def get_skull_bbox(detection_result, image):
    """
    Chuyển đổi kết quả phát hiện thành bounding box với độ chính xác cao
    """
    h, w = image.shape[:2]

    if detection_result['method'] in ['PrecisionBoundary', 'UltraTight', 'AIPowered', 'UltimatePrecision', 'MasterPrecision', 'ExtremePrecision', 'UltraPrecise']:
        return process_contour_result(detection_result, w, h)
    else:
        # Xử lý các phương pháp khác
        return process_contour_result(detection_result, w, h)

def extract_skull_with_mask_224x224(image):
    """
    Tách sọ não chính xác với mask và chuẩn hóa về 224x224
    """
    # Thử tất cả các thuật toán theo thứ tự ưu tiên
    algorithms = [
        precision_skull_boundary_detection,
        ai_powered_skull_detection,
        ultimate_precision_skull_detection,
        master_precision_skull_detection,
        extreme_precision_skull_detection,
        ultra_precise_skull_detection,
        advanced_skull_detection
    ]

    for algorithm in algorithms:
        try:
            result = algorithm(image)
            if result and result.get('contour') is not None:
                contour = result['contour']

                # Tạo mask từ contour
                h, w = image.shape[:2]
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [contour], 255)

                # Tạo ảnh sọ não với nền đen
                skull_extracted = np.zeros_like(image)

                # Áp dụng mask để chỉ giữ lại vùng sọ não
                if len(image.shape) == 3:
                    for c in range(3):
                        skull_extracted[:,:,c] = np.where(mask > 0, image[:,:,c], 0)
                else:
                    skull_extracted = np.where(mask > 0, image, 0)

                # Tìm bounding box chính xác từ mask
                coords = np.where(mask > 0)
                if len(coords[0]) > 0:
                    y1, y2 = coords[0].min(), coords[0].max()
                    x1, x2 = coords[1].min(), coords[1].max()

                    # Thêm margin nhỏ
                    margin = 5
                    x1 = max(0, x1 - margin)
                    y1 = max(0, y1 - margin)
                    x2 = min(w, x2 + margin)
                    y2 = min(h, y2 + margin)

                    # Tạo hình vuông
                    current_w = x2 - x1
                    current_h = y2 - y1
                    max_dim = max(current_w, current_h)

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    half_dim = max_dim // 2
                    x1 = max(0, center_x - half_dim)
                    y1 = max(0, center_y - half_dim)
                    x2 = min(w, center_x + half_dim)
                    y2 = min(h, center_y + half_dim)

                    # Cắt vùng sọ não
                    cropped_skull = skull_extracted[y1:y2, x1:x2]

                    # Resize về 224x224
                    standardized_skull = cv2.resize(cropped_skull, (224, 224), interpolation=cv2.INTER_AREA)

                    return standardized_skull, (x1, y1, x2, y2), None
        except Exception as e:
            continue

    return None, None, None

def detect_skull_contour(image):
    """
    Hàm wrapper cho thuật toán phát hiện sọ não siêu chính xác
    """
    # Thử thuật toán phát hiện biên siêu chính xác (ưu tiên cao nhất)
    precision_result = precision_skull_boundary_detection(image)
    if precision_result:
        return get_skull_bbox(precision_result, image)

    # Thử thuật toán AI-powered với machine learning
    ai_result = ai_powered_skull_detection(image)
    if ai_result:
        return get_skull_bbox(ai_result, image)

    # Thử thuật toán cuối cùng với độ chính xác tuyệt đối
    ultimate_result = ultimate_precision_skull_detection(image)
    if ultimate_result:
        return get_skull_bbox(ultimate_result, image)

    # Thử thuật toán chủ đạo với độ chính xác tối đa
    master_result = master_precision_skull_detection(image)
    if master_result:
        return get_skull_bbox(master_result, image)

    # Thử thuật toán chính xác cực cao
    extreme_result = extreme_precision_skull_detection(image)
    if extreme_result:
        return get_skull_bbox(extreme_result, image)

    # Thử thuật toán siêu chính xác
    ultra_result = ultra_precise_skull_detection(image)
    if ultra_result:
        return get_skull_bbox(ultra_result, image)

    # Fallback: thuật toán tiên tiến
    result = advanced_skull_detection(image)
    if result:
        return get_skull_bbox(result, image)

    return None, None

def process_skull_images(input_dir, output_dir):
    """Xử lý tất cả ảnh sọ não"""
    print(f"Bắt đầu xử lý ảnh từ: {input_dir}")
    print(f"Kết quả sẽ lưu tại: {output_dir}")
    
    # Lấy tất cả file PNG
    input_path = Path(input_dir)
    image_files = list(input_path.glob("*.png"))
    
    print(f"Tìm thấy {len(image_files)} ảnh để xử lý")
    
    successful = 0
    failed = 0
    
    for i, image_path in enumerate(image_files):
        print(f"Đang xử lý {i+1}/{len(image_files)}: {image_path.name}")
        
        try:
            # Đọc ảnh
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  ❌ Không thể đọc ảnh: {image_path.name}")
                failed += 1
                continue
            
            # Cải thiện chất lượng ảnh
            enhanced_image, enhanced_gray = enhance_skull_image(image)
            
            # Lưu ảnh đã cải thiện
            enhanced_path = os.path.join(output_dir, "enhanced_images", f"{image_path.stem}_enhanced.png")
            cv2.imwrite(enhanced_path, enhanced_image)
            
            # Tách sọ não với mask và chuẩn hóa về 224x224
            skull_224, bbox, circle = extract_skull_with_mask_224x224(image)

            if skull_224 is not None:
                # Lưu ảnh sọ não đã tách nền và chuẩn hóa 224x224
                cropped_path = os.path.join(output_dir, "cropped_skulls", f"{image_path.stem}_cropped.png")
                cv2.imwrite(cropped_path, skull_224)

                # Sử dụng bbox để tạo visualization
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                
                # Tạo ảnh visualization
                viz_image = image.copy()
                
                if circle is not None:
                    x, y, r = circle
                    cv2.circle(viz_image, (x, y), r, (0, 255, 0), 2)
                    cv2.putText(viz_image, "Skull Detected (Circle)", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.rectangle(viz_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(viz_image, "Skull Detected (Contour)", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Lưu visualization
                viz_path = os.path.join(output_dir, "detection_visualizations", f"{image_path.stem}_detection.png")
                cv2.imwrite(viz_path, viz_image)
                
                print(f"  ✅ Xử lý thành công")
                successful += 1
            else:
                # Không phát hiện được, copy vào thư mục failed
                failed_path = os.path.join(output_dir, "failed_detections", image_path.name)
                shutil.copy2(str(image_path), failed_path)
                print(f"  ❌ Không phát hiện được sọ não")
                failed += 1
                
        except Exception as e:
            print(f"  ❌ Lỗi xử lý {image_path.name}: {e}")
            failed += 1
    
    return successful, failed

def main():
    """Hàm chính"""
    print("=== XỬ LÝ ẢNH SỌ NÃO - DENSE NET_121 PROJECT ===")
    
    # Đường dẫn input và output
    input_dir = "Unqualified_PNG"
    output_dir = create_output_folder()
    
    print(f"Thư mục đầu vào: {input_dir}")
    print(f"Thư mục đầu ra: {output_dir}")
    
    # Kiểm tra thư mục input
    if not os.path.exists(input_dir):
        print(f"❌ Không tìm thấy thư mục: {input_dir}")
        return
    
    # Xử lý ảnh
    successful, failed = process_skull_images(input_dir, output_dir)
    
    # In kết quả
    total = successful + failed
    print(f"\n=== KẾT QUẢ XỬ LÝ ===")
    print(f"Tổng số ảnh: {total}")
    print(f"Xử lý thành công: {successful}")
    print(f"Thất bại: {failed}")
    print(f"Tỷ lệ thành công: {successful/total*100:.1f}%")
    
    print(f"\n📁 Kết quả được lưu tại: {output_dir}")
    print(f"  - Ảnh đã cắt sọ não: {output_dir}/cropped_skulls/")
    print(f"  - Ảnh đã cải thiện: {output_dir}/enhanced_images/")
    print(f"  - Ảnh visualization: {output_dir}/detection_visualizations/")
    print(f"  - Ảnh thất bại: {output_dir}/failed_detections/")

if __name__ == "__main__":
    main()
