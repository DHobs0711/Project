from PIL import Image

from deepfake_checker.faces import crop_faces, padded_box


def test_padded_box_stays_inside_image():
    assert padded_box(50, 50, 40, 40, 500, 500) == (40, 40, 100, 100)
    assert padded_box(0, 0, 100, 100, 120, 120) == (0, 0, 120, 120)


def test_padding_scales_with_face_size():
    left, top, right, bottom = padded_box(200, 200, 100, 100, 1000, 1000)
    assert (right - left, bottom - top) == (150, 150)


def test_blank_image_has_no_faces():
    assert crop_faces(Image.new("RGB", (200, 200), "white")) == []
