import cv2
import numpy as np

# Standard 5-point reference landmarks for a 112x112 normalized face crop
ARC_FACE_DST = np.array([
    [38.2946, 51.6963],  # Left Eye
    [73.5318, 51.5014],  # Right Eye
    [56.0252, 71.7366],  # Nose Tip
    [41.5493, 92.3655],  # Left Mouth Corner
    [70.7299, 92.2041]   # Right Mouth Corner
], dtype=np.float32)

def align_face(image, landmarks):
    """
    Performs an affine transformation to align eyes horizontally 
    and scale the face into a standardized 112x112 crop.
    """
    src = np.array(landmarks, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, ARC_FACE_DST)
    if M is None:
        return None
    aligned_crop = cv2.warpAffine(image, M, (112, 112), borderValue=0.0)
    return aligned_crop
