"""
Image deepfake detection.

Uses a Vision Transformer (ViT) fine-tuned to tell real faces from deepfakes.
Because it was trained on faces, every face in the picture is cropped out and
scored on its own, as well as the picture as a whole.

Try it on its own:
    python -m deepfake_checker.image_checker photo.jpg
"""

import sys
from dataclasses import dataclass, field

from PIL import Image

from .config import MY_MODELS_DIR, load_pipeline
from .faces import crop_faces
from .labels import fake_probability

IMAGE_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"
MY_IMAGE_MODEL = MY_MODELS_DIR / "image"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


@dataclass
class ImageReport:
    fake: float                                  # overall fake probability (0-1)
    whole_image: float                           # score for the full picture
    faces: list = field(default_factory=list)    # score for each face found


class ImageChecker:
    """Loads the model the first time it's needed, then reuses it."""

    def __init__(self):
        self._pipe = None

    def score(self, image):
        """Fake probability (0-1) for one PIL image."""
        if self._pipe is None:
            self._pipe = load_pipeline("image-classification",
                                       IMAGE_MODEL, MY_IMAGE_MODEL)
        return fake_probability(self._pipe(image))

    def check(self, path):
        """Score a picture and each face in it."""
        image = Image.open(path).convert("RGB")
        whole = self.score(image)
        faces = [self.score(face) for face in crop_faces(image)]
        # One fake face is enough to make the whole picture suspicious.
        overall = max(faces) if faces else whole
        return ImageReport(fake=overall, whole_image=whole, faces=faces)


if __name__ == "__main__":
    checker = ImageChecker()
    for image_path in sys.argv[1:]:
        result = checker.check(image_path)
        faces = ", ".join(f"{s:.2f}" for s in result.faces) or "none found"
        print(f"{image_path}: fake {result.fake:.2f} "
              f"(whole image {result.whole_image:.2f}, faces: {faces})")
