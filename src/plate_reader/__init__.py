"""US license plate reader: YOLO plate detector, US-state classifier and plate OCR.

    from plate_reader import load_detector, read_plates
    detector = load_detector()                 # downloads the weights on first use
    for plate in read_plates(frame_bgr, detector):
        x1, y1, x2, y2 = plate["box"]
        crop = plate["crop"]
"""
from .pipeline import PlateOCR, StateClassifier, detector_path, draw, load_detector, read_plates

__version__ = "1.0.0"
__all__ = ["PlateOCR", "StateClassifier", "detector_path", "draw", "load_detector", "read_plates"]
