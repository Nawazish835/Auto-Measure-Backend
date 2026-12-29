import io
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageOps

mp_pose = mp.solutions.pose

# Standard reference object real-world dimensions in cm (longest side)
REFERENCE_SIZES_CM = {
    "card": 8.56,   # Standard ATM/Credit card width
    "a4": 29.7,     # A4 sheet height
}


def decode_image(image_bytes: bytes):
    """Decode uploaded image bytes, apply mobile EXIF rotation, and return a BGR OpenCV image."""
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)  # Fixes sideways mobile photos
        pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        raise ValueError("Invalid image file.")


def find_reference_px_per_cm(img, ref_type: str = "card"):
    """
    Finds the reference object (card or A4 sheet) in the image using contour detection
    and returns pixels_per_cm + bounding box of the reference object.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(blur, 50, 150)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    ref_real_cm = REFERENCE_SIZES_CM.get(ref_type, 8.56)

    for c in contours:
        area = cv2.contourArea(c)
        if area < 1500:  # ignore tiny noise
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            longest_px = max(w, h)
            px_per_cm = longest_px / ref_real_cm
            return px_per_cm, (x, y, w, h)

    return None, None


def measure_person_height(image_bytes: bytes, ref_type: str = "card", camera_height_cm: float = 150.0):
    img = decode_image(image_bytes)
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # First try reference calibration if present
    px_per_cm, _ = find_reference_px_per_cm(img, ref_type)
    calibration_mode = "reference" if px_per_cm else "estimated"

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(rgb)

    if not results.pose_landmarks:
        return {"error": "No person detected. Make sure the full body is visible in frame."}

    lm = results.pose_landmarks.landmark
    nose = lm[mp_pose.PoseLandmark.NOSE]
    left_heel = lm[mp_pose.PoseLandmark.LEFT_HEEL]
    right_heel = lm[mp_pose.PoseLandmark.RIGHT_HEEL]

    # Approximate top of head above nose (typically ~10-12% of visible body height)
    foot_y = max(left_heel.y, right_heel.y) * h
    nose_y = nose.y * h
    raw_px_height = foot_y - nose_y
    if raw_px_height <= 0:
        return {"error": "Could not detect both head and feet clearly."}

    head_offset_px = raw_px_height * 0.11
    total_px_height = raw_px_height + head_offset_px

    if px_per_cm:
        height_cm = total_px_height / px_per_cm
        margin_cm = 3.0
    else:
        # Fallback estimate using standard ~170cm framing heuristic if no ref card found
        # Assumes person fills ~78% of vertical frame at normal distance
        height_cm = (total_px_height / (h * 0.78)) * 170.0
        margin_cm = 8.0

    return {
        "mode": "person",
        "calibration": calibration_mode,
        "height_cm": round(height_cm, 1),
        "margin_cm": margin_cm,
        "px_per_cm": round(px_per_cm, 2) if px_per_cm else None,
        "landmarks": {
            "top_y_norm": max(0.0, (nose_y - head_offset_px) / h),
            "bottom_y_norm": min(1.0, foot_y / h),
            "x_norm": nose.x,
        },
    }


def measure_object_dimensions(image_bytes: bytes, ref_type: str = "card"):
    img = decode_image(image_bytes)
    px_per_cm, ref_box = find_reference_px_per_cm(img, ref_type)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(blur, 40, 140)
    edged = cv2.dilate(edged, None, iterations=2)
    edged = cv2.erode(edged, None, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    target_box = None
    for c in contours:
        if cv2.contourArea(c) < 2500:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # Skip the reference object itself
        if ref_box and abs(x - ref_box[0]) < 20 and abs(y - ref_box[1]) < 20:
            continue
        target_box = (x, y, w, h)
        break

    if not target_box:
        return {"error": "No clear object detected. Try better lighting or use Tap-to-Measure."}

    x, y, w_px, h_px = target_box
    img_h, img_w, _ = img.shape

    if px_per_cm:
        calibration_mode = "reference"
        length_cm = max(w_px, h_px) / px_per_cm
        breadth_cm = min(w_px, h_px) / px_per_cm
        margin_cm = 1.5
    else:
        # Rough fallback if no reference card was detected
        calibration_mode = "estimated"
        est_px_per_cm = img_w / 100.0  # assumes ~1 meter frame width
        length_cm = max(w_px, h_px) / est_px_per_cm
        breadth_cm = min(w_px, h_px) / est_px_per_cm
        margin_cm = 6.0

    return {
        "mode": "object",
        "calibration": calibration_mode,
        "length_cm": round(length_cm, 1),
        "breadth_cm": round(breadth_cm, 1),
        "margin_cm": margin_cm,
        "px_per_cm": round(px_per_cm, 2) if px_per_cm else None,
        "box_norm": {
            "x": x / img_w,
            "y": y / img_h,
            "w": w_px / img_w,
            "h": h_px / img_h,
        },
    }
