"""CPU-only image quality checks. These are triage signals, not OCR."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np


def load_gray(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None
    return image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur_score(gray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_skew_angle(gray) -> float:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=max(30, gray.shape[1] // 5),
                            maxLineGap=15)
    if lines is None:
        return 0.0
    angles = []
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, line)
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if -20 <= angle <= 20:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def photocopy_extreme_ratio(gray) -> float:
    return float(np.mean((gray <= 8) | (gray >= 247)))


def run_image_checks(image_path, severe_blur_threshold=20.0,
                     moderate_blur_threshold=80.0, skew_threshold=2.0,
                     photocopy_max_extreme_ratio=0.40):
    path = Path(image_path) if image_path else None
    if path is None or not path.exists():
        return {"available": False, "readable": False, "flags": ["image_missing"],
                "blur_score": None, "skew_angle": None, "photocopy_ratio": None}
    image, gray = load_gray(path)
    if gray is None:
        return {"available": False, "readable": False, "flags": ["image_unreadable"],
                "blur_score": None, "skew_angle": None, "photocopy_ratio": None}
    blur = blur_score(gray)
    skew = estimate_skew_angle(gray)
    photocopy = photocopy_extreme_ratio(gray)
    flags = []
    readable = True
    if blur < severe_blur_threshold:
        flags.append("severe_blur")
        readable = False
    elif blur < moderate_blur_threshold:
        flags.append("moderate_blur")
    if abs(skew) >= skew_threshold:
        flags.append("skew_detected")
    if readable and photocopy <= photocopy_max_extreme_ratio:
        flags.append("photocopy_or_noise_detected")
    return {"available": True, "readable": readable, "flags": flags,
            "blur_score": round(blur, 3), "skew_angle": round(skew, 3),
            "photocopy_ratio": round(photocopy, 5)}


def deskew_image(image_path, output_path):
    """Create a deskewed copy; never overwrite the source image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew_angle(gray)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += nw / 2 - w / 2
    matrix[1, 2] += nh / 2 - h / 2
    rotated = cv2.warpAffine(image, matrix, (nw, nh),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), rotated):
        raise IOError(f"Could not write deskewed image: {output_path}")
    return {"output_path": str(output_path), "estimated_angle": angle}