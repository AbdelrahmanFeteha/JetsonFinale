import cv2
import numpy as np


def gstreamer_pipeline(sensor_id=0, width=960, height=540, framerate=30, flip=0):
    return (
        f"nvarguscamerasrc sensor_id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip} ! "
        f"video/x-raw, format=(string)BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! "
        f"appsink max-buffers=1 drop=true sync=false"
    )


def open_camera(sensor_id: int, width: int, height: int, fr: int, flip: int) -> cv2.VideoCapture:
    pipe = gstreamer_pipeline(sensor_id=sensor_id, width=width, height=height, framerate=fr, flip=flip)
    cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
    return cap


def grab_stable_frame(cap: cv2.VideoCapture, warm_frames: int = 10) -> np.ndarray:
    """Read several frames to let exposure/AWB settle, return the last one."""
    frame = None
    for _ in range(max(1, warm_frames)):
        ret, f = cap.read()
        if ret:
            frame = f
    if frame is None:
        raise RuntimeError("Failed to read frame from camera.")
    return frame
