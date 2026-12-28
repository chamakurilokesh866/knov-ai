"""Generate platform icons from the real WiseNtry logo.

Source of truth: assets/wisentry-logo.jpg (full lockup, copied from
~/workspace/user/wisentry-logo.jpg). The square icon mark is cropped
from the lockup into assets/wisentry-icon.png, then resized for Android,
iOS, macOS, web and Windows. Run: python3 tool/generate_icons.py
Requires Pillow (pip install pillow).
"""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "assets" / "wisentry-logo.jpg"
ICON = ROOT / "assets" / "wisentry-icon.png"
# Icon mark is shipped ready-cropped as assets/wisentry-icon.png
# (clean crop of the exact supplied WiseNtry logo mark, no wordmark/tagline).


def make_icon() -> Image.Image:
    return Image.open(ICON).convert("RGB")


def save(icon: Image.Image, path: Path, size: int, opaque=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = icon.resize((size, size), Image.LANCZOS)
    img.save(path)
    print(path.relative_to(ROOT), size)


def main() -> None:
    icon = make_icon()
    for folder, size in [("mipmap-mdpi", 48), ("mipmap-hdpi", 72),
                         ("mipmap-xhdpi", 96), ("mipmap-xxhdpi", 144),
                         ("mipmap-xxxhdpi", 192)]:
        save(icon, ROOT / f"android/app/src/main/res/{folder}/ic_launcher.png", size)
    ios = ROOT / "ios/Runner/Assets.xcassets/AppIcon.appiconset"
    for name, size in [("Icon-App-20x20@1x", 20), ("Icon-App-20x20@2x", 40),
                       ("Icon-App-20x20@3x", 60), ("Icon-App-29x29@1x", 29),
                       ("Icon-App-29x29@2x", 58), ("Icon-App-29x29@3x", 87),
                       ("Icon-App-40x40@1x", 40), ("Icon-App-40x40@2x", 80),
                       ("Icon-App-40x40@3x", 120), ("Icon-App-60x60@2x", 120),
                       ("Icon-App-60x60@3x", 180), ("Icon-App-76x76@1x", 76),
                       ("Icon-App-76x76@2x", 152), ("Icon-App-83.5x83.5@2x", 167),
                       ("Icon-App-1024x1024@1x", 1024)]:
        save(icon, ios / f"{name}.png", size, opaque=True)
    mac = ROOT / "macos/Runner/Assets.xcassets/AppIcon.appiconset"
    for size in (16, 32, 64, 128, 256, 512, 1024):
        save(icon, mac / f"app_icon_{size}.png", size, opaque=True)
    save(icon, ROOT / "web/favicon.png", 64)
    save(icon, ROOT / "web/icons/Icon-192.png", 192)
    save(icon, ROOT / "web/icons/Icon-512.png", 512)
    save(icon, ROOT / "web/icons/Icon-maskable-192.png", 192, opaque=True)
    save(icon, ROOT / "web/icons/Icon-maskable-512.png", 512, opaque=True)
    # Splash / launch images.
    for folder, size in [("mipmap-mdpi", 160), ("mipmap-hdpi", 240),
                         ("mipmap-xhdpi", 320), ("mipmap-xxhdpi", 480),
                         ("mipmap-xxxhdpi", 640)]:
        save(icon, ROOT / f"android/app/src/main/res/{folder}/launch_image.png", size)
    # Launch screen shows the text wordmark banner, not the logo image.
    full = Image.open(ROOT.parent / "assets" / "banner.png").convert("RGB")
    launch = ROOT / "ios/Runner/Assets.xcassets/LaunchImage.imageset"
    for name, w in [("LaunchImage.png", 320), ("LaunchImage@2x.png", 640),
                    ("LaunchImage@3x.png", 960)]:
        full.resize((w, w * full.height // full.width), Image.LANCZOS).save(launch / name)
        print((launch / name).relative_to(ROOT), w)
    ico = ROOT / "windows/runner/resources/app_icon.ico"
    icon.resize((256, 256), Image.LANCZOS).save(
        ico, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(ico.relative_to(ROOT), "ico")


if __name__ == "__main__":
    main()
