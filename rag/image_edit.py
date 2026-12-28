"""Real pixel edits for WiseNtry Image Studio (v15.3).

These are deterministic Pillow operations on the server, not AI
inpainting or AI segmentation, and every result says so:

- ``resize_aspect``: centre-crop to an aspect ratio, then resize.
- ``erase``: fill user-drawn rectangles (blur / transparent /
  white / black / average colour).  This removes pixels; it does
  not invent background detail the way generative inpainting does.
- ``remove_background``: flood-fill from the image edges removing
  pixels close to the corner background colour, with a feathered
  alpha edge.  Works best on plain/solid backgrounds; busy scenes
  need a real segmentation model, which is not hosted here.
- ``rotate`` / ``flip``: exact geometric transforms.

"Describe an edit" in the UI goes through the image-generation
provider (``/api/image-generate`` mode=edit); the original pixels
are not sent to that provider, and the UI labels it that way.

Inputs are size-capped data URLs / base64, decoded and verified
with Pillow, never written to disk, and filenames are never used
as paths.
"""
from __future__ import annotations

import base64
import binascii
import io
from collections import deque

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_OUTPUT_EDGE = 2048
ASPECTS = {
    "1:1": (1, 1), "3:4": (3, 4), "4:3": (4, 3),
    "16:9": (16, 9), "9:16": (9, 16), "3:2": (3, 2),
    "2:3": (2, 3),
}
ERASE_FILLS = ("blur", "transparent", "white", "black", "average")


class ImageEditError(ValueError):
    """User-facing edit failure; message is safe to display."""

    def __init__(self, message: str, *, status: int = 400):
        super().__init__(message)
        self.status = status


def _pillow():
    try:
        from PIL import Image, ImageFilter
    except ImportError as exc:  # pragma: no cover - deployed dep
        raise ImageEditError(
            "Image editing is unavailable on this server "
            "(Pillow is not installed).", status=503) from exc
    return Image, ImageFilter


def decode_image(value) -> "object":
    """Decode a data URL / base64 string into a verified PIL image."""
    Image, _ = _pillow()
    if not isinstance(value, str) or not value.strip():
        raise ImageEditError("Provide the image to edit.")
    text = value.strip()
    if text.startswith("data:"):
        head, _, text = text.partition(",")
        if ";base64" not in head:
            raise ImageEditError("Image must be a base64 data URL.")
    # Reject oversized payloads before decoding (~4/3 inflation).
    if len(text) > (MAX_IMAGE_BYTES * 4 // 3) + 1024:
        raise ImageEditError("Image is too large (max 10 MB).",
                             status=413)
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageEditError("Image data is not valid base64.") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ImageEditError("Image is too large (max 10 MB).",
                             status=413)
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ImageEditError(
            "Could not decode that image. Use PNG, JPG or WebP."
        ) from exc
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ImageEditError("Image exceeds the pixel safety limit.",
                             status=413)
    return image


def _encode(image, *, fmt: str = "PNG") -> dict:
    buf = io.BytesIO()
    if fmt == "JPEG":
        image.convert("RGB").save(buf, "JPEG", quality=90)
        mime = "image/jpeg"
    else:
        image.save(buf, "PNG", optimize=True)
        mime = "image/png"
    data = buf.getvalue()
    return {
        "url": "data:" + mime + ";base64,"
               + base64.b64encode(data).decode("ascii"),
        "width": image.width, "height": image.height,
        "bytes": len(data), "mime": mime,
    }


def _result(image, operation: str, method: str, note: str,
            *, fmt: str = "PNG") -> dict:
    return {"ok": True, "operation": operation, "method": method,
            "note": note, "generated": False, "edited": True,
            "image": _encode(image, fmt=fmt)}


def resize_aspect(image, aspect: str, max_edge=None):
    if aspect not in ASPECTS:
        raise ImageEditError(
            "Aspect must be one of " + ", ".join(ASPECTS) + ".")
    Image, _ = _pillow()
    aw, ah = ASPECTS[aspect]
    target = aw / ah
    width, height = image.size
    if width / height > target:
        new_w = max(1, round(height * target))
        left = (width - new_w) // 2
        box = (left, 0, left + new_w, height)
    else:
        new_h = max(1, round(width / target))
        top = (height - new_h) // 2
        box = (0, top, width, top + new_h)
    cropped = image.crop(box)
    try:
        edge = int(max_edge) if max_edge else MAX_OUTPUT_EDGE
    except (TypeError, ValueError):
        raise ImageEditError("'max_edge' must be a number.")
    edge = max(64, min(MAX_OUTPUT_EDGE, edge))
    if max(cropped.size) > edge:
        scale = edge / max(cropped.size)
        cropped = cropped.resize(
            (max(1, round(cropped.width * scale)),
             max(1, round(cropped.height * scale))), Image.LANCZOS)
    return _result(
        cropped, "resize_aspect",
        "Pillow centre-crop + resize on the server",
        f"Centre-cropped to {aspect} and resized to "
        f"{cropped.width} x {cropped.height}. Cropping removes "
        "pixels at the edges; nothing was generated.")


def _region_box(region, width: int, height: int):
    if not isinstance(region, dict):
        raise ImageEditError("Each erase region must be an object.")
    try:
        x = float(region["x"]); y = float(region["y"])
        w = float(region["w"]); h = float(region["h"])
    except (KeyError, TypeError, ValueError):
        raise ImageEditError(
            "Erase regions need numeric x, y, w, h (0-1).")
    # Accept normalized 0-1 coordinates (what the UI sends).
    if max(abs(x), abs(y), abs(w), abs(h)) <= 1.0:
        x, w = x * width, w * width
        y, h = y * height, h * height
    left = max(0, min(width - 1, round(min(x, x + w))))
    top = max(0, min(height - 1, round(min(y, y + h))))
    right = max(left + 1, min(width, round(max(x, x + w))))
    bottom = max(top + 1, min(height, round(max(y, y + h))))
    return left, top, right, bottom


def erase(image, regions, fill: str = "blur"):
    if fill not in ERASE_FILLS:
        raise ImageEditError(
            "Erase fill must be one of " + ", ".join(ERASE_FILLS) + ".")
    if not isinstance(regions, list) or not regions:
        raise ImageEditError("Draw at least one erase region.")
    if len(regions) > 20:
        raise ImageEditError("At most 20 erase regions per edit.")
    Image, ImageFilter = _pillow()
    out = image.convert("RGBA")
    blurred = out.filter(ImageFilter.GaussianBlur(
        max(4, min(out.width, out.height) // 40 or 4)))
    for region in regions:
        box = _region_box(region, out.width, out.height)
        if fill == "blur":
            out.paste(blurred.crop(box), box)
        elif fill == "transparent":
            out.paste((0, 0, 0, 0), box)
        elif fill == "white":
            out.paste((255, 255, 255, 255), box)
        elif fill == "black":
            out.paste((0, 0, 0, 255), box)
        else:  # average colour of the region border
            ring = out.crop(box).convert("RGB").resize((1, 1))
            r, g, b = ring.getpixel((0, 0))
            out.paste((r, g, b, 255), box)
    return _result(
        out, "erase",
        f"Pillow rectangle erase ({fill} fill) on the server",
        "Erased pixels were filled, not generatively inpainted — "
        "fine detail behind the region is not recreated.")


def remove_background(image, threshold=42):
    """Edge flood-fill removal of a plain background colour."""
    Image, ImageFilter = _pillow()
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise ImageEditError("'threshold' must be a number.")
    threshold = max(4.0, min(160.0, threshold))
    rgba = image.convert("RGBA")
    # Work on a capped copy for speed; alpha is scaled back up.
    scale = min(1.0, 1024 / max(rgba.size))
    work = rgba.resize(
        (max(1, round(rgba.width * scale)),
         max(1, round(rgba.height * scale))), Image.LANCZOS) \
        if scale < 1.0 else rgba.copy()
    width, height = work.size
    pixels = work.load()
    corners = [pixels[0, 0], pixels[width - 1, 0],
               pixels[0, height - 1], pixels[width - 1, height - 1]]
    bg = tuple(sorted(c[i] for c in corners)[1] for i in range(3))
    limit = threshold * threshold * 3
    removed = bytearray(width * height)
    queue = deque()

    def is_bg(x, y):
        r, g, b, a = pixels[x, y]
        if a < 16:
            return True
        return ((r - bg[0]) ** 2 + (g - bg[1]) ** 2
                + (b - bg[2]) ** 2) <= limit

    for x in range(width):
        for y in (0, height - 1):
            if is_bg(x, y) and not removed[y * width + x]:
                removed[y * width + x] = 1
                queue.append((x, y))
    for y in range(height):
        for x in (0, width - 1):
            if is_bg(x, y) and not removed[y * width + x]:
                removed[y * width + x] = 1
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height \
                    and not removed[ny * width + nx] \
                    and is_bg(nx, ny):
                removed[ny * width + nx] = 1
                queue.append((nx, ny))
    removed_count = sum(removed)
    if removed_count == 0:
        raise ImageEditError(
            "No plain background was found at the image edges. "
            "This tool removes solid/plain backgrounds only.")
    if removed_count >= width * height:
        raise ImageEditError(
            "The whole image matches the background colour; "
            "nothing would remain. Lower the threshold.")
    alpha = Image.new("L", (width, height), 255)
    alpha.putdata([0 if flag else 255 for flag in removed])
    alpha = alpha.filter(ImageFilter.GaussianBlur(1.2))
    if scale < 1.0:
        alpha = alpha.resize(rgba.size, Image.LANCZOS)
    out = rgba.copy()
    # Keep any pre-existing transparency.
    existing = out.split()[-1]
    out.putalpha(Image.composite(
        alpha, Image.new("L", rgba.size, 0),
        existing.point(lambda a: 255 if a > 0 else 0))
        if existing.getextrema()[0] < 255 else alpha)
    percent = round(100 * removed_count / (width * height), 1)
    return _result(
        out, "remove_background",
        "Pillow edge flood-fill background removal on the server",
        f"Removed {percent}% of pixels matching the edge "
        "background colour. Plain/solid backgrounds only — this "
        "is not AI segmentation, so busy scenes may keep halos.")


def rotate(image, angle=90):
    Image, _ = _pillow()
    try:
        angle = float(angle)
    except (TypeError, ValueError):
        raise ImageEditError("'angle' must be a number.")
    if not -360 <= angle <= 360:
        raise ImageEditError("'angle' must be between -360 and 360.")
    rgba = image.convert("RGBA")
    out = rgba.rotate(-angle, expand=True, resample=Image.BICUBIC,
                      fillcolor=(0, 0, 0, 0))
    return _result(out, "rotate", "Pillow rotation on the server",
                   f"Rotated {angle:g} degrees clockwise.")


def flip(image, direction: str = "horizontal"):
    Image, _ = _pillow()
    if direction not in ("horizontal", "vertical"):
        raise ImageEditError(
            "Flip direction must be horizontal or vertical.")
    mode = Image.FLIP_LEFT_RIGHT if direction == "horizontal" \
        else Image.FLIP_TOP_BOTTOM
    return _result(image.transpose(mode), "flip",
                   "Pillow flip on the server",
                   f"Flipped {direction}ly.")


OPERATIONS = ("resize_aspect", "erase", "remove_background",
              "rotate", "flip")


def edit_image(payload) -> dict:
    """POST /api/image-edit body -> edited image result."""
    if not isinstance(payload, dict):
        raise ImageEditError("Request body must be a JSON object.")
    operation = str(payload.get("operation") or "").strip()
    if operation not in OPERATIONS:
        raise ImageEditError(
            "Operation must be one of " + ", ".join(OPERATIONS) + ".")
    image = decode_image(payload.get("image"))
    if operation == "resize_aspect":
        return resize_aspect(image, str(payload.get("aspect") or ""),
                             payload.get("max_edge"))
    if operation == "erase":
        return erase(image, payload.get("regions"),
                     str(payload.get("fill") or "blur"))
    if operation == "remove_background":
        return remove_background(image, payload.get("threshold", 42))
    if operation == "rotate":
        return rotate(image, payload.get("angle", 90))
    return flip(image, str(payload.get("direction") or "horizontal"))


__all__ = ["ASPECTS", "ERASE_FILLS", "OPERATIONS", "ImageEditError",
           "decode_image", "edit_image"]
