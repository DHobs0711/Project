"""
Face finding for the image checker.

The image model was trained on close-up faces, so it's most accurate when
each face is cropped out and checked on its own. This uses OpenCV's built-in
face detector, which is fast and needs no extra download.
"""

import numpy as np

FACE_PADDING = 0.25   # extra space kept around each face, as a share of its size
MIN_FACE_SIZE = 64    # ignore faces smaller than this many pixels
CASCADE_FILE = "haarcascade_frontalface_default.xml"

_detector = None
_unavailable = False


def padded_box(x, y, width, height, image_width, image_height, padding=FACE_PADDING):
    """Grow a face box to include some hair and chin, without leaving the image."""
    pad = int(padding * max(width, height))
    return (
        max(0, x - pad),
        max(0, y - pad),
        min(image_width, x + width + pad),
        min(image_height, y + height + pad),
    )


def _load_detector():
    """Load OpenCV's face detector once. Returns None if it isn't available."""
    global _detector, _unavailable
    if _detector is None and not _unavailable:
        try:
            import cv2
            detector = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE_FILE)
            if detector.empty():
                raise OSError(f"{CASCADE_FILE} is missing")
            _detector = detector
        except (ImportError, AttributeError, OSError) as error:
            print(f"  (face detection is off: {error}. "
                  f"Install opencv-python 4.x to turn it on)")
            _unavailable = True
    return _detector


def find_face_boxes(image):
    """Return (left, top, right, bottom) boxes for each face in a PIL image."""
    detector = _load_detector()
    if detector is None:
        return []
    import cv2

    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    found = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
    )
    return [padded_box(int(x), int(y), int(w), int(h), image.width, image.height)
            for (x, y, w, h) in found]


def crop_faces(image):
    """Return a cropped PIL image for each face found."""
    return [image.crop(box) for box in find_face_boxes(image)]
