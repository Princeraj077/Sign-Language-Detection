# ============================================
# src/preprocessor.py
# Frame preprocessing for model input
# ============================================
import cv2
import numpy as np

IMG_SIZE = (224, 224)


def preprocess(frame):
    """
    Full pipeline: resize -> BGR to RGB -> normalize -> add batch dim
    Input : BGR frame from camera (H x W x 3)
    Output: float32 array (1, 224, 224, 3)
    """
    resized     = cv2.resize(frame, IMG_SIZE)
    rgb         = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized  = rgb.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def decode_camera_input(camera_bytes):
    """
    Decode Streamlit camera_input bytes to OpenCV BGR frame
    Input : bytes from st.camera_input
    Output: BGR numpy array
    """
    arr   = np.asarray(bytearray(camera_bytes.read()), dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame
