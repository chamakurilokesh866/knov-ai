"""AI image generation (v6.1): NVIDIA NIM by default, OpenAI-compatible
as an explicit override.

Server environment only — keys are never asked for in the browser,
never stored client-side and never logged or echoed.

Provider selection:

- ``IMAGE_API_KEY`` is the primary VisionMind key (the same NVIDIA
  key value can be pasted there in Render); ``NVIDIA_API_KEY`` is
  the fallback. ``IMAGE_PROVIDER`` is optional: ``nvidia``
  (default when ``IMAGE_BASE_URL`` is absent) or ``openai`` for an
  OpenAI-compatible images endpoint. With an ``IMAGE_BASE_URL``
  set and no provider, a NVIDIA host means NIM, anything else
  means OpenAI-compatible (backwards compatible).
- NVIDIA NIM: ``POST https://ai.api.nvidia.com/v1/genai/{vendor}/{model}``
  with Bearer key, returning ``{"artifacts":[{"base64":...}]}``.
  Default chain (v10.4, fastest first — live flux-3 at 50 steps
  timed out, so small/fast models lead and flux-3 is a fallback):
  ``black-forest-labs/flux.2-klein-4b`` ->
  ``black-forest-labs/flux_1-schnell`` ->
  ``black-forest-labs/flux.1-schnell`` ->
  ``black-forest-labs/flux-3-image-klein`` ->
  ``qwen/qwen-image`` ->
  ``stabilityai/stable-diffusion-3.5-large`` ->
  ``stabilityai/stable-diffusion-3_5-large`` ->
  ``black-forest-labs/flux_1-dev``. Advancing on per-model
  failures (404/410 etc.), never auth/rate/timeout; working slug
  remembered. Explicit ``IMAGE_MODEL`` respected exactly.
  SD3.5 commercial use needs a Stability licence.

NVIDIA payload schemas (build.nvidia.com API references):
- FLUX.1 schnell: ``{prompt, width: 1024, height: 1024,
  cfg_scale: 0, seed: 0, steps: 4}`` — cfg_scale must be 0 and
  steps 1-4 for the distilled schnell model.
- FLUX.1 dev: ``{prompt, width, height, cfg_scale: 5, seed,
  steps: 20}`` (cfg >1; lowered v10.4 for latency).
- SD3.5 Large: ``{prompt, aspect_ratio: "1:1", cfg_scale: 4.5,
  seed: 0, steps: 20}``.
- SDXL: ``{text_prompts: [{text, weight: 1}], cfg_scale: 5,
  sampler: "K_EULER_ANCESTRAL", seed: 0, steps: 20}`` (SDXL NIM
  has no plain ``prompt`` field).
On timeout the request is retried once at 768x768 (v10.4).
On HTTP 400 each model is retried once with a minimal payload
(``{prompt}``, or ``{text_prompts: [...]}`` for SDXL) before
moving down the chain.

Free use: NVIDIA's Developer Program offers free prototyping
access to hosted NIM APIs with rate limits and trial terms —
fine for development/demo, not a guaranteed free production
service. Production use needs NVIDIA AI Enterprise / NIM
licensing and the underlying model licence.

When no key is configured the caller must say so honestly and
may show *retrieved* pictures instead, labelled as retrieved —
never as generated.

Returned base64 is never trusted blindly (black-box fix): the
payload is decoded (data-URL prefixes stripped, whitespace and
url-safe alphabets tolerated), the real format is sniffed from
magic bytes, dimensions/structure are checked and all-black or
near-uniform frames are rejected with category ``invalid_image``
so the caller falls back to retrieved pictures instead of
showing a labelled black box. The data URI is re-emitted with
the sniffed MIME type and canonical base64.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import struct
import threading
import zlib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-image-1"
NVIDIA_GENAI_BASE_URL = "https://ai.api.nvidia.com/v1/genai"
NVIDIA_DEFAULT_MODEL = "black-forest-labs/flux.2-klein-4b"
NVIDIA_FALLBACK_MODEL = "stabilityai/stable-diffusion-3.5-large"
# v8: hosted-slug chain (newest catalog first), tried on 404 etc.
NVIDIA_MODEL_CHAIN = (
    "black-forest-labs/flux.2-klein-4b",
    "black-forest-labs/flux_1-schnell",
    "black-forest-labs/flux.1-schnell",
    "black-forest-labs/flux-3-image-klein",
    "qwen/qwen-image",
    "stabilityai/stable-diffusion-3.5-large",
    "stabilityai/stable-diffusion-3_5-large",
    "black-forest-labs/flux_1-dev",
)
# In-process memory: slug that last succeeded (tried first next
# time) + every slug attempted since process start, in order.
_slug_lock = threading.Lock()
_working_slug: str | None = None
_attempted_slugs: list[str] = []


def reset_image_slug_state() -> None:
    """Clear remembered working/attempted slugs (tests, config change)."""
    global _working_slug
    with _slug_lock:
        _working_slug = None
        _attempted_slugs.clear()


def _record_attempt(model: str) -> None:
    with _slug_lock:
        if model not in _attempted_slugs:
            _attempted_slugs.append(model)


def _record_working(model: str) -> None:
    global _working_slug
    with _slug_lock:
        _working_slug = model


def _slug_state() -> tuple[str | None, list[str]]:
    with _slug_lock:
        return _working_slug, list(_attempted_slugs)

DEFAULT_SIZE = "1024x1024"
TIMEOUT_SECONDS = 30
RETRY_SIZE = 768
MAX_PROMPT_CHARS = 1000

# --- v15.2 image-studio options (ChatGPT-style controls) ---
IMAGE_STYLES = {
    "natural": ("Natural", ""),
    "photorealistic": ("Photorealistic",
                       "photorealistic, natural light, high detail"),
    "cinematic": ("Cinematic",
                  "cinematic lighting, film still, dramatic composition"),
    "illustration": ("Illustration",
                     "digital illustration, clean shapes, rich colour"),
    "anime": ("Anime", "anime style, cel shading, expressive"),
    "poster": ("Poster",
               "poster design, bold composition, clear focal point"),
    "logo": ("Logo",
             "minimal logo design, flat vector, plain background"),
    "social": ("Social post",
               "social media post design, eye-catching, centred subject"),
    "watercolour": ("Watercolour",
                    "watercolour painting, soft washes, paper texture"),
    "3d": ("3D render", "3D render, studio lighting, smooth materials"),
}
# id -> (label, width, height, openai_size, aspect)
IMAGE_SIZES = {
    "square": ("Square 1:1", 1024, 1024, "1024x1024", "1:1"),
    "portrait": ("Portrait 3:4", 768, 1024, "1024x1536", "3:4"),
    "landscape": ("Landscape 4:3", 1024, 768, "1536x1024", "4:3"),
    "wide": ("Wide 16:9", 1280, 720, "1536x1024", "16:9"),
    "story": ("Story 9:16", 720, 1280, "1024x1536", "9:16"),
}
MAX_IMAGE_COUNT = 4


def image_options() -> dict:
    """Style/size/count catalog for the image-studio UI."""
    return {
        "styles": [{"id": k, "label": v[0]}
                   for k, v in IMAGE_STYLES.items()],
        "sizes": [{"id": k, "label": v[0], "width": v[1],
                   "height": v[2], "aspect": v[4]}
                  for k, v in IMAGE_SIZES.items()],
        "max_count": MAX_IMAGE_COUNT,
        "counts": list(range(1, MAX_IMAGE_COUNT + 1)),
    }


def build_image_prompt(prompt: str, style: str = "natural",
                       mode: str = "create",
                       edit_instruction: str = "") -> str:
    """Compose the provider prompt from user text + style/mode.

    Variation/edit are honest text-to-image re-prompts (the
    configured providers expose no image-edit endpoint here), so
    the composed prompt says what to keep/change in words.
    """
    text = " ".join((prompt or "").split())
    if mode == "variation" and text:
        text = ("A new variation of this image, same subject and "
                "composition, different details and angle: " + text)
    elif mode == "edit" and text:
        change = " ".join((edit_instruction or "").split())
        text = ("Recreate this image with one change"
                + (f" ({change})" if change else "")
                + ", keep everything else the same: " + text)
    descriptor = IMAGE_STYLES.get(style, IMAGE_STYLES["natural"])[1]
    if descriptor:
        text = f"{text}, {descriptor}" if text else descriptor
    return text[:MAX_PROMPT_CHARS]

# A b64 image can be several MB; cap the response we are willing to
# turn into a data URI for the browser.
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
# Decoded-image sanity bounds. A real generated frame is tens of
# KB at least; 64 bytes only rejects truncated/placeholder junk
# while staying below any genuine (even tiny) encoded image.
MIN_IMAGE_BYTES = 64
MAX_IMAGE_DIMENSION = 16384
MAX_IMAGE_PIXELS = 64_000_000
_BLACK_LUMINANCE = 16          # pixel at/below this counts as black
_MOSTLY_BLACK_FRACTION = 0.98  # >=98% black pixels = black frame
_UNIFORM_STDDEV = 2.5          # luminance std-dev at/below = uniform


class ImageGenError(Exception):
    """Generation failure reduced to a safe category (+ HTTP status).

    Categories mirror rag/answer.py AI errors: ``not_configured``,
    ``auth``, ``model_not_found``, ``rate_limited``, ``timeout``,
    ``network``, ``provider_error``, ``bad_response``,
    ``empty_response``, ``bad_request``, ``invalid_image``
    (decoded bytes are not a usable, non-black image). The
    provider body and the
    key are never stored on the exception.
    """

    def __init__(self, category: str, http_status: int | None = None):
        super().__init__(category)
        self.category = category
        self.http_status = http_status

    @property
    def detail(self) -> dict:
        return {"category": self.category, "http_status": self.http_status}


def _invalid_image() -> ImageGenError:
    return ImageGenError("invalid_image")


def _check_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0 \
            or width > MAX_IMAGE_DIMENSION \
            or height > MAX_IMAGE_DIMENSION \
            or width * height > MAX_IMAGE_PIXELS:
        raise _invalid_image()


def _add_bytes_mod256(a: bytes, b: bytes) -> bytes:
    """Bytewise (a + b) % 256 via SWAR big-int arithmetic."""
    mask = int.from_bytes(b"\x7f" * len(a), "big")
    high = int.from_bytes(b"\x80" * len(a), "big")
    x, y = int.from_bytes(a, "big"), int.from_bytes(b, "big")
    return (((x & mask) + (y & mask)) ^ ((x ^ y) & high)) \
        .to_bytes(len(a), "big")


_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_PNG_BIT_DEPTHS = {
    0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8),
    4: (8, 16), 6: (8, 16),
}
# Adam7 pass origins/strides; (0, 0, 1, 1) is the plain layout.
_PNG_PASSES = (
    (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
    (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
)


def _png_inspect(data: bytes) -> tuple[int, int, bool, bool]:
    """(width, height, mostly_black, near_uniform) for a PNG.

    Parses chunks, inflates IDAT and unfilters scanlines in pure
    stdlib, then samples luminance (alpha composited over black,
    so a fully transparent frame counts as black/uniform).
    """
    offset = 8  # signature already checked by caller
    width = height = bit_depth = color_type = interlace = None
    palette = b""
    idat = bytearray()
    first = True
    while offset + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, offset)
        chunk_type = data[offset + 4:offset + 8]
        start, end = offset + 8, offset + 8 + length
        if end + 4 > len(data):  # truncated chunk (incl. CRC)
            raise _invalid_image()
        payload = data[start:end]
        if first and chunk_type != b"IHDR":
            raise _invalid_image()
        first = False
        if chunk_type == b"IHDR":
            if length != 13 or width is not None:
                raise _invalid_image()
            (width, height, bit_depth, color_type,
             compression, filter_method,
             interlace) = struct.unpack(">IIBBBBB", payload)
            if compression != 0 or filter_method != 0 \
                    or interlace not in (0, 1) \
                    or color_type not in _PNG_CHANNELS \
                    or bit_depth not in _PNG_BIT_DEPTHS[color_type]:
                raise _invalid_image()
            _check_dimensions(width, height)
        elif chunk_type == b"PLTE":
            palette = payload
        elif chunk_type == b"IDAT":
            idat += payload
        elif chunk_type == b"IEND":
            break
        offset = end + 4  # skip CRC (browsers ignore bad CRCs too)
    if width is None or not idat \
            or (color_type == 3 and len(palette) < 3):
        raise _invalid_image()

    channels = _PNG_CHANNELS[color_type]
    bits_per_pixel = channels * bit_depth
    filter_bpp = max(1, (bits_per_pixel + 7) // 8)
    passes = _PNG_PASSES if interlace else ((0, 0, 1, 1),)
    layout = []  # (x0, y0, dx, dy, pass_width, pass_height, row_bytes)
    expected = 0
    for x0, y0, dx, dy in passes:
        pass_w = max(0, (width - x0 + dx - 1) // dx)
        pass_h = max(0, (height - y0 + dy - 1) // dy)
        if not pass_w or not pass_h:
            continue
        row_bytes = (pass_w * bits_per_pixel + 7) // 8
        layout.append((x0, y0, dx, dy, pass_w, pass_h, row_bytes))
        expected += pass_h * (1 + row_bytes)
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(bytes(idat), expected + 1)
    except zlib.error:
        raise _invalid_image() from None
    if len(raw) != expected or not inflater.eof:
        raise _invalid_image()

    # Sample on a ~205x205 grid; odd steps avoid aliasing with
    # periodic patterns (checkerboards) at power-of-two strides.
    x_step = max(1, (width + 256) // 257)
    y_step = max(1, (height + 256) // 257)
    if x_step % 2 == 0:
        x_step += 1
    if y_step % 2 == 0:
        y_step += 1

    count = black = total = total_sq = 0
    pos = 0
    for x0, y0, dx, dy, pass_w, pass_h, row_bytes in layout:
        prev = bytes(row_bytes)
        for row_index in range(pass_h):
            filter_type = raw[pos]
            line = raw[pos + 1:pos + 1 + row_bytes]
            pos += 1 + row_bytes
            if filter_type == 0:
                cur = bytearray(line)
            elif filter_type == 2:
                cur = bytearray(_add_bytes_mod256(line, prev))
            elif filter_type == 1:
                cur = bytearray(line)
                for i in range(filter_bpp, row_bytes):
                    cur[i] = (cur[i] + cur[i - filter_bpp]) & 0xFF
            elif filter_type == 3:
                cur = bytearray(row_bytes)
                for i in range(row_bytes):
                    left = cur[i - filter_bpp] if i >= filter_bpp else 0
                    cur[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
            elif filter_type == 4:
                cur = bytearray(row_bytes)
                for i in range(row_bytes):
                    a = cur[i - filter_bpp] if i >= filter_bpp else 0
                    b = prev[i]
                    c = prev[i - filter_bpp] if i >= filter_bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    predictor = a if pa <= pb and pa <= pc \
                        else b if pb <= pc else c
                    cur[i] = (line[i] + predictor) & 0xFF
            else:
                raise _invalid_image()
            prev = bytes(cur)
            y = y0 + row_index * dy
            if y % y_step:
                continue
            for j in range(pass_w):
                if (x0 + j * dx) % x_step:
                    continue
                if bit_depth == 8:
                    samples = cur[j * channels:(j + 1) * channels]
                elif bit_depth == 16:
                    base = j * channels * 2
                    samples = cur[base:base + channels * 2:2]
                else:  # sub-byte gray/palette, one channel
                    bit = j * bit_depth
                    shift = 8 - bit_depth - (bit % 8)
                    value = (cur[bit // 8] >> shift) \
                        & ((1 << bit_depth) - 1)
                    samples = [value] if color_type == 3 else \
                        [value * 255 // ((1 << bit_depth) - 1)]
                if color_type == 3:
                    index = samples[0] * 3
                    if index + 3 > len(palette):
                        raise _invalid_image()
                    red, green, blue = palette[index:index + 3]
                    alpha = 255
                elif color_type == 0:
                    red = green = blue = samples[0]
                    alpha = 255
                elif color_type == 4:
                    red = green = blue = samples[0]
                    alpha = samples[1]
                else:
                    red, green, blue = samples[:3]
                    alpha = samples[3] if channels == 4 else 255
                luminance = (54 * red + 182 * green + 19 * blue) >> 8
                luminance = luminance * alpha // 255
                count += 1
                black += luminance <= _BLACK_LUMINANCE
                total += luminance
                total_sq += luminance * luminance
    if not count:
        raise _invalid_image()
    mean = total / count
    variance = max(0.0, total_sq / count - mean * mean)
    mostly_black = black / count >= _MOSTLY_BLACK_FRACTION
    near_uniform = math.sqrt(variance) <= _UNIFORM_STDDEV
    return width, height, mostly_black, near_uniform


_JPEG_SOF = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def _jpeg_inspect(data: bytes) -> tuple[int, int, bool, bool]:
    """JPEG: segment walk for SOF dimensions + SOS entropy sanity.

    No stdlib JPEG decoder, so black/uniform is a conservative
    heuristic: a large frame whose entropy-coded scan is tiny
    and byte-poor is a solid (e.g. black) frame, not a picture.
    """
    width = height = None
    entropy = None
    offset = 2  # SOI already checked by caller
    while offset + 1 < len(data):
        if data[offset] != 0xFF:
            raise _invalid_image()
        marker = data[offset + 1]
        while marker == 0xFF:  # fill bytes
            offset += 1
            if offset + 1 >= len(data):
                raise _invalid_image()
            marker = data[offset + 1]
        if marker == 0xD9:  # EOI before any scan
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            offset += 2
            continue
        if offset + 4 > len(data):
            raise _invalid_image()
        (segment_length,) = struct.unpack_from(">H", data, offset + 2)
        segment_end = offset + 2 + segment_length
        if segment_length < 2 or segment_end > len(data):
            raise _invalid_image()
        if marker in _JPEG_SOF:
            if segment_length < 7:
                raise _invalid_image()
            height, width = struct.unpack_from(">HH", data, offset + 5)
            _check_dimensions(width, height)
        elif marker == 0xDA:  # SOS: entropy data runs to EOI
            scan = data[segment_end:]
            end = scan.rfind(b"\xff\xd9")
            if end < 0:
                raise _invalid_image()
            entropy = scan[:end]
            break
        offset = segment_end
    if width is None or entropy is None or len(entropy) < 16:
        raise _invalid_image()
    distinct = len(set(entropy))
    if distinct < 4 or entropy.count(0) > 0.95 * len(entropy):
        raise _invalid_image()
    near_uniform = width * height >= 16384 \
        and len(entropy) <= width * height // 32 and distinct <= 48
    return width, height, False, near_uniform


def _webp_inspect(data: bytes) -> tuple[int, int, bool, bool]:
    if len(data) < 21:
        raise _invalid_image()
    chunk = data[12:16]
    if chunk == b"VP8X":
        if len(data) < 30:
            raise _invalid_image()
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
    elif chunk == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise _invalid_image()
        bits = int.from_bytes(data[21:25], "little")
        width = 1 + (bits & 0x3FFF)
        height = 1 + ((bits >> 14) & 0x3FFF)
    elif chunk == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise _invalid_image()
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
    else:
        raise _invalid_image()
    _check_dimensions(width, height)
    near_uniform = width * height >= 16384 \
        and len(data) <= width * height // 128 \
        and len(set(data)) <= 96
    return width, height, False, near_uniform


def _gif_inspect(data: bytes) -> tuple[int, int, bool, bool]:
    if len(data) < 14 or not data.rstrip(b"\x00\r\n\t ").endswith(b";"):
        raise _invalid_image()
    width, height = struct.unpack_from("<HH", data, 6)
    _check_dimensions(width, height)
    near_uniform = width * height >= 16384 \
        and len(data) <= width * height // 256 \
        and len(set(data)) <= 64
    return width, height, False, near_uniform


def _inspect_image(data: bytes) -> tuple[str, int, int, bool, bool]:
    """(mime, width, height, mostly_black, near_uniform).

    Raises ImageGenError("invalid_image") on any structural
    problem; black/uniform are reported, not raised, here.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes) \
            or not MIN_IMAGE_BYTES <= len(data) <= MAX_RESPONSE_BYTES:
        raise _invalid_image()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("image/png", *_png_inspect(data))
    if data.startswith(b"\xff\xd8"):
        return ("image/jpeg", *_jpeg_inspect(data))
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("image/webp", *_webp_inspect(data))
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ("image/gif", *_gif_inspect(data))
    raise _invalid_image()


def validate_image_bytes(data: bytes) -> tuple[str, int, int]:
    """Validate decoded image bytes; return (mime, width, height).

    MIME is sniffed from magic bytes (PNG/JPEG/WebP/GIF), never
    assumed. Raises ImageGenError("invalid_image") for unknown
    or truncated data, implausible dimensions, and all-black /
    near-uniform frames, so callers can fall back to retrieved
    pictures instead of showing a black box.
    """
    mime, width, height, mostly_black, near_uniform = \
        _inspect_image(data)
    if mostly_black or near_uniform:
        raise _invalid_image()
    return mime, width, height


def is_mostly_black(data: bytes) -> bool:
    """True if >=98% of sampled pixels are near-black.

    Exact for PNG (decoded scanlines). For JPEG/WebP/GIF there
    is no stdlib decoder, so colour is not guessed: returns
    False, while validate_image_bytes still rejects their
    near-uniform (solid-frame) encodings. Invalid data: False.
    """
    try:
        return _inspect_image(data)[3]
    except ImageGenError:
        return False


@dataclass(frozen=True)
class ImageConfig:
    base_url: str
    model: str
    api_key: str
    size: str = DEFAULT_SIZE
    provider: str = "openai-compatible"  # or "nvidia-nim"
    model_explicit: bool = False
    key_source: str | None = None


def _valid_base_url(base_url: str) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    is_local = host in ("localhost", "127.0.0.1", "::1")
    return bool(host) and not parsed.username and not parsed.password and (
        parsed.scheme == "https" or (parsed.scheme == "http" and is_local)
    )


def env_image_config(env: dict | None = None) -> ImageConfig | None:
    """Image config from server environment variables only, if set.

    IMAGE_API_KEY primary (paste the NVIDIA key value there),
    NVIDIA_API_KEY fallback. IMAGE_PROVIDER=nvidia|openai optional;
    default nvidia when IMAGE_BASE_URL absent.
    """
    env = os.environ if env is None else env
    size = (env.get("IMAGE_SIZE") or "").strip() or DEFAULT_SIZE
    if len(size) > 32:
        return None
    model_override = (env.get("IMAGE_MODEL") or "").strip()
    if len(model_override) > 200:
        return None
    base_override = (env.get("IMAGE_BASE_URL") or "").strip().rstrip("/")
    provider_env = (env.get("IMAGE_PROVIDER") or "").strip().lower()
    if provider_env in ("openai", "openai-compatible"):
        provider = "openai-compatible"
    elif provider_env in ("nvidia", "nvidia-nim", ""):
        if provider_env:
            provider = "nvidia-nim"
        elif not base_override:
            provider = "nvidia-nim"
        elif "nvidia.com" in base_override:
            provider = "nvidia-nim"
        else:
            provider = "openai-compatible"
    else:
        return None

    image_key = (env.get("IMAGE_API_KEY") or "").strip()
    nvidia_key = (env.get("NVIDIA_API_KEY") or "").strip()
    if provider == "nvidia-nim":
        api_key, key_source = (image_key, "IMAGE_API_KEY") if image_key \
            else (nvidia_key, "NVIDIA_API_KEY")
        if not api_key or len(api_key) > 500:
            return None
        base_url = base_override or NVIDIA_GENAI_BASE_URL
        if not _valid_base_url(base_url):
            return None
        model = model_override or NVIDIA_DEFAULT_MODEL
        if model.count("/") != 1 or ".." in model or " " in model:
            return None
        return ImageConfig(
            base_url=base_url, model=model, api_key=api_key,
            size=size, provider="nvidia-nim",
            model_explicit=bool(model_override), key_source=key_source,
        )
    # OpenAI-compatible: IMAGE_API_KEY only (never misuse NVIDIA key).
    if not image_key or len(image_key) > 500:
        return None
    base_url = base_override or DEFAULT_BASE_URL
    if base_url.endswith("/images/generations"):
        base_url = base_url[: -len("/images/generations")].rstrip("/")
    if not _valid_base_url(base_url):
        return None
    return ImageConfig(
        base_url=base_url,
        model=model_override or DEFAULT_MODEL,
        api_key=image_key, size=size,
        provider="openai-compatible",
        model_explicit=bool(model_override), key_source="IMAGE_API_KEY",
    )


def image_generation_configured() -> bool:
    return env_image_config() is not None


def image_status() -> dict:
    """Safe status for health/answers — provider/model, never the key."""
    config = env_image_config()
    working, attempted = _slug_state()
    if config is None:
        return {"configured": False, "status": "not_configured",
                "provider": None, "model": None,
                "working_model": working,
                "attempted_models": attempted,
                "candidate_models": [], "key_source": None}
    candidates = list(NVIDIA_MODEL_CHAIN) \
        if config.provider == "nvidia-nim" \
        and not config.model_explicit else [config.model]
    return {"configured": True, "status": "configured",
            "provider": config.provider, "model": config.model,
            "working_model": working,
            "attempted_models": attempted,
            "candidate_models": candidates,
            "key_source": config.key_source}


def _categorise(status: int) -> str:
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "model_not_found"
    if status == 429:
        return "rate_limited"
    if status == 400:
        return "bad_request"
    return "provider_error"


def _post_json(url: str, payload: dict, api_key: str,
               timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "WiseNtryAI/6.1",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        # 410 = retired model on NVIDIA NIM, same as chat models.
        category = "model_not_found" if exc.code == 410 \
            else _categorise(exc.code)
        raise ImageGenError(category, exc.code) from None
    except (TimeoutError, urllib.error.URLError) as exc:
        reason = str(getattr(exc, "reason", exc)).lower()
        raise ImageGenError(
            "timeout" if "timed out" in reason
            or isinstance(exc, TimeoutError) else "network"
        ) from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ImageGenError("bad_response")
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise ImageGenError("bad_response") from None
    if not isinstance(data, dict):
        raise ImageGenError("bad_response")
    return data


def _nvidia_payload(model: str, prompt: str, size: int = 1024,
                    width: int | None = None,
                    height: int | None = None,
                    seed: int = 0) -> dict:
    """Per-model NIM payload (schemas in module docstring)."""
    name = model.lower()
    width = width or size
    height = height or size
    if "schnell" in name:  # flux.1-schnell and flux1-schnell
        return {"prompt": prompt, "width": width, "height": height,
                "cfg_scale": 0, "seed": seed, "steps": 4}
    if "stable-diffusion-xl" in name or name.endswith("/sdxl"):
        return {"text_prompts": [{"text": prompt, "weight": 1}],
                "cfg_scale": 5, "sampler": "K_EULER_ANCESTRAL",
                "seed": seed, "steps": 20}
    if "stable-diffusion-3" in name or "stable-diffusion-3_5" in name:
        aspect = "1:1" if width == height else \
            ("3:4" if height > width else "4:3")
        return {"prompt": prompt, "aspect_ratio": aspect,
                "cfg_scale": 4.5, "seed": seed, "steps": 20}
    if "flux-3-image-klein" in name:
        # Exact NVIDIA invoke example (text-to-image: no image
        # field first; see _nvidia_payloads for the 400 retry).
        return {"prompt": prompt, "width": width, "height": height,
                "steps": 12}
    if "klein" in name:
        return {"prompt": prompt, "width": width, "height": height,
                "seed": seed, "steps": 4}
    if "qwen-image" in name:
        return {"prompt": prompt, "width": width, "height": height,
                "seed": seed, "steps": 20}
    if "flux" in name:  # flux_1-dev / flux.1-dev
        return {"prompt": prompt, "width": width, "height": height,
                "cfg_scale": 5, "seed": seed, "steps": 20}
    return {"prompt": prompt, "width": width, "height": height,
            "seed": seed}


def _nvidia_minimal_payload(model: str, prompt: str) -> dict:
    if "stable-diffusion-xl" in model.lower():
        return {"text_prompts": [{"text": prompt, "weight": 1}]}
    return {"prompt": prompt}


def _nvidia_payloads(model: str, prompt: str,
                     size: int = 1024, width: int | None = None,
                     height: int | None = None,
                     seed: int = 0) -> list[dict]:
    """Payload attempts for one slug (400 schema retries)."""
    first = _nvidia_payload(model, prompt, size=size, width=width,
                            height=height, seed=seed)
    if "flux-3-image-klein" in model.lower():
        # NVIDIA's example includes an editing image field; for
        # text-to-image we try without it first, then with the
        # example_id placeholder exactly as documented.
        return [first, {**first,
                        "image": ["data:image/png;example_id,0"]}]
    return [first, _nvidia_minimal_payload(model, prompt)]


# Per-model failures worth trying the next slug for. Auth,
# rate-limit, timeout and network errors would hit every slug
# (and timeouts would multiply latency), so they stop the chain.
_ADVANCE_CATEGORIES = frozenset({
    "model_not_found", "provider_error", "bad_request",
    "bad_response", "empty_response",
    # A black/invalid frame is per-model (safety filter,
    # placeholder): try the next slug; if every slug returns
    # one, invalid_image propagates and the caller falls back
    # to retrieved pictures.
    "invalid_image",
})

# Provider payload keys that may carry the image, in preference
# order. NVIDIA documents artifacts[].base64, OpenAI b64_json,
# but gateways also emit image/data/url variants.
_IMAGE_KEYS = ("base64", "b64_json", "image_base64", "image",
               "data", "b64", "url")


def _decode_base64_image(value: str) -> bytes:
    """Decode a provider base64 string, tolerating real-world
    variants: a full data: URL in the base64 field, embedded
    whitespace/newlines (incl. literal \\n), url-safe alphabet
    and missing padding. Raises invalid_image otherwise."""
    text = value.strip().replace("\\n", "").replace("\\r", "")
    if text[:5].lower() == "data:":
        header, separator, payload = text.partition(",")
        if not separator or "%" in payload:
            raise _invalid_image()
        text = payload
    compact = "".join(text.split()).translate(
        str.maketrans("-_", "+/"))
    core = compact.rstrip("=")
    if not core or "=" in core or len(core) % 4 == 1:
        raise _invalid_image()
    try:
        decoded = base64.b64decode(
            core + "=" * (-len(core) % 4), validate=True)
    except (binascii.Error, ValueError):
        raise _invalid_image() from None
    if len(decoded) > MAX_RESPONSE_BYTES:
        raise _invalid_image()
    return decoded


def _candidate_url(key: str, value) -> str | None:
    """One payload candidate -> displayable URL, or None if the
    candidate is empty. Base64/data-URL candidates are decoded,
    validated and re-emitted with the sniffed MIME type and
    canonical base64; http(s) URLs pass through (never fetched
    here). Raises ImageGenError on a present-but-unusable value.
    """
    if isinstance(value, dict):  # e.g. {"image": {"base64": ...}}
        nested = [(k, value[k]) for k in _IMAGE_KEYS if k in value]
        return _first_candidate_url(nested)
    if isinstance(value, list):
        return _first_candidate_url([(key, item) for item in value])
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text[:5].lower() != "data:" \
            and "://" in text and not any(c.isspace() for c in text):
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme in ("https", "http") and parsed.hostname:
            return text
        raise ImageGenError("bad_response")
    if key == "url" and text[:5].lower() != "data:":
        # A url field that is neither a URL nor a data URI is a
        # malformed response, not an image to guess at.
        raise ImageGenError("bad_response")
    decoded = _decode_base64_image(text)
    mime, _width, _height = validate_image_bytes(decoded)
    canonical = base64.b64encode(decoded).decode("ascii")
    return f"data:{mime};base64,{canonical}"


def _first_candidate_url(candidates) -> str | None:
    """First usable candidate URL; a later valid candidate wins
    over an earlier invalid/black one. If every present
    candidate is unusable, re-raise the first error (so a lone
    black frame surfaces as invalid_image). None if all empty.
    """
    first_error: ImageGenError | None = None
    for key, value in candidates:
        try:
            url = _candidate_url(key, value)
        except ImageGenError as exc:
            first_error = first_error or exc
            continue
        if url:
            return url
    if first_error is not None:
        raise first_error
    return None


def _item_candidates(item, keys=_IMAGE_KEYS) -> list:
    if isinstance(item, dict):
        return [(key, item[key]) for key in keys if key in item]
    return [("image", item)]


def _nvidia_models(config: ImageConfig) -> list[str]:
    """Slug order: remembered working slug first, then the chain."""
    if config.model_explicit:
        return [config.model]
    chain = list(NVIDIA_MODEL_CHAIN)
    if config.model not in chain:
        chain.insert(0, config.model)
    working, _ = _slug_state()
    if working in chain:
        chain.remove(working)
        chain.insert(0, working)
    return chain


def _generate_nvidia(prompt: str, config: ImageConfig,
                     timeout: float, width: int | None = None,
                     height: int | None = None,
                     seed: int = 0) -> dict:
    last_error: ImageGenError | None = None
    timeout_retried = False
    size = 1024
    models = _nvidia_models(config)
    index = 0
    while index < len(models):
        model = models[index]
        index += 1
        _record_attempt(model)
        url = f"{config.base_url}/{model}"
        payloads = _nvidia_payloads(model, prompt, size=size,
                                    width=width, height=height,
                                    seed=seed)
        for attempt, payload in enumerate(payloads):
            try:
                data = _post_json(url, payload, config.api_key, timeout)
            except ImageGenError as exc:
                last_error = exc
                if exc.category == "bad_request" and attempt == 0:
                    continue
                break
            artifacts = data.get("artifacts")
            candidates: list = []
            if isinstance(artifacts, list):
                for artifact in artifacts:
                    candidates += _item_candidates(artifact)
            if not candidates:
                # Gateway variants: top-level data/image/base64.
                candidates = _item_candidates(data)
            if not candidates:
                last_error = ImageGenError(
                    "empty_response"
                    if isinstance(artifacts, list) and artifacts
                    else "bad_response")
                break
            try:
                url = _first_candidate_url(candidates)
            except ImageGenError as exc:
                # invalid_image (black/garbage frame) advances
                # the slug chain via _ADVANCE_CATEGORIES; the
                # slug is NOT remembered as working.
                last_error = exc
                break
            if url:
                _record_working(model)
                _, attempted = _slug_state()
                return {
                    "url": url,
                    "prompt": prompt, "generated": True,
                    "provider": "nvidia-nim", "model": model,
                    "working_model": model,
                    "attempted_models": attempted,
                    "size": size, "width": width or size,
                    "height": height or size, "seed": seed,
                }
            last_error = ImageGenError("empty_response")
            break
        # v10.4: one smaller retry on timeout (768px, same model)
        # instead of hanging/failing at 1024px.
        if last_error is not None \
                and last_error.category == "timeout" \
                and not timeout_retried:
            timeout_retried = True
            size = RETRY_SIZE
            if width and height:
                scale = RETRY_SIZE / max(width, height)
                width = max(256, int(width * scale) // 64 * 64)
                height = max(256, int(height * scale) // 64 * 64)
            index -= 1
            last_error = None
            continue
        if last_error is not None \
                and last_error.category not in _ADVANCE_CATEGORIES:
            break
    raise last_error or ImageGenError("provider_error")


def _generate_openai_compatible(prompt: str, config: ImageConfig,
                                timeout: float,
                                size: str | None = None,
                                seed: int = 0) -> dict:
    payload = {
        "model": config.model,
        "prompt": prompt,
        "n": 1,
        "size": size or config.size,
    }
    data = _post_json(f"{config.base_url}/images/generations",
                      payload, config.api_key, timeout)
    items = data.get("data")
    candidates: list = []
    if isinstance(items, list):
        for item in items:
            # url first, as before; then b64_json and variants.
            candidates += _item_candidates(
                item, keys=("url",) + _IMAGE_KEYS[:-1])
    if not candidates:
        candidates = _item_candidates(data)
    if not candidates:
        raise ImageGenError(
            "empty_response"
            if isinstance(items, list) and items
            else "bad_response")
    url = _first_candidate_url(candidates)
    if not url:
        raise ImageGenError("empty_response")
    return {"url": url, "prompt": prompt,
            "generated": True, "provider": config.provider,
            "model": config.model, "size": payload["size"],
            "seed": seed}


def generate_image(prompt: str, *, timeout: float = TIMEOUT_SECONDS,
                   config: ImageConfig | None = None,
                   style: str = "natural", size_id: str = "square",
                   seed: int = 0, mode: str = "create",
                   edit_instruction: str = "") -> dict:
    """Generate one image. Returns {url, prompt, generated: True,
    provider, model}.

    ``url`` is the provider URL, or a ``data:<mime>;base64,...``
    URI (MIME sniffed from the decoded bytes) for base64
    responses (NVIDIA NIM artifacts / b64_json). Black, uniform
    or otherwise invalid frames raise category ``invalid_image``
    so the caller can fall back to retrieved pictures.
    Raises :class:`ImageGenError` with a safe category on failure;
    the key and provider body are never exposed.
    """
    config = config or env_image_config()
    if config is None:
        raise ImageGenError("not_configured")
    raw_prompt = (prompt or "").strip()
    if not raw_prompt:
        raise ImageGenError("bad_request")
    style = style if style in IMAGE_STYLES else "natural"
    size_id = size_id if size_id in IMAGE_SIZES else "square"
    mode = mode if mode in ("create", "variation", "edit") else "create"
    seed = max(0, min(int(seed or 0), 2**31 - 1))
    _label, width, height, openai_size, aspect = IMAGE_SIZES[size_id]
    prompt = build_image_prompt(raw_prompt, style, mode,
                                edit_instruction)
    if config.provider == "nvidia-nim":
        result = _generate_nvidia(prompt, config, timeout,
                                  width=width, height=height, seed=seed)
    else:
        result = _generate_openai_compatible(
            prompt, config, timeout, size=openai_size, seed=seed)
    result.update({"prompt": raw_prompt, "composed_prompt": prompt,
                   "style": style, "size_id": size_id,
                   "aspect": aspect, "mode": mode})
    return result


def generate_images(prompt: str, *, count: int = 1,
                    timeout: float = TIMEOUT_SECONDS,
                    config: ImageConfig | None = None,
                    **options) -> dict:
    """Generate 1-4 images (seed offsets per image).

    Partial success is returned honestly: ``images`` holds the
    successes, ``errors`` the safe failure categories. Raises
    only when every image failed.
    """
    config = config or env_image_config()
    if config is None:
        raise ImageGenError("not_configured")
    count = max(1, min(int(count or 1), MAX_IMAGE_COUNT))
    base_seed = int(options.get("seed") or 0)
    images, errors = [], []
    for index in range(count):
        try:
            images.append(generate_image(
                prompt, timeout=timeout, config=config,
                **{**options, "seed": base_seed + index}))
        except ImageGenError as exc:
            errors.append(exc.category)
            if exc.category in ("auth", "not_configured",
                                "rate_limited"):
                break
    if not images:
        raise ImageGenError(errors[0] if errors else "provider_error")
    first = images[0]
    return {"images": images, "errors": errors,
            "generated": True, "provider": first.get("provider"),
            "model": first.get("model"),
            "requested_count": count,
            "style": first.get("style"), "size_id": first.get("size_id"),
            "aspect": first.get("aspect"), "mode": first.get("mode")}
