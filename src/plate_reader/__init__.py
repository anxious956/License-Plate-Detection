"""US license plate reader: YOLO plate detector, US-state classifier and plate OCR.

    from plate_reader import load_detector, read_plates
    detector = load_detector()                 # downloads the weights on first use
    for plate in read_plates(frame_bgr, detector):
        x1, y1, x2, y2 = plate["box"]
        crop = plate["crop"]

help(plate_reader.read_plates) (or any name in __all__) describes one function; `plate-reader --help`
lists the command-line options.
"""
__version__ = "1.2.0"
__all__ = ["OnnxDetector", "OnnxStateClassifier", "PlateOCR", "StateClassifier", "detector_path", "draw",
           "load_classifier", "load_detector", "read_plates", "weights_path"]


def __getattr__(name):
    # Load the pipeline (OpenCV, Ultralytics) only when it is used: training imports
    # plate_reader.models in every data-loader worker and must stay light.
    if name in __all__:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module 'plate_reader' has no attribute {name!r}")


def __dir__():
    # so dir(plate_reader) and help(plate_reader) list the lazily loaded names too
    return sorted(set(globals()) | set(__all__))
