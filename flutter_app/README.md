# WiseNtry AI — Flutter client

Cross-platform client (Android, iOS, Windows, macOS, Linux, Web) for the
WiseNtry AI backend in this repo. It talks to the real HTTP API in
`rag/web.py` — no invented endpoints, and **no API keys in the app**
(all keys stay on the server).

Default backend: `https://documind-ai-h4cm.onrender.com` (live host unchanged until the external Render rename)
(change it in **Settings → Backend URL**, or build with
`--dart-define=WISENTRY_BACKEND=https://your-server` (legacy `KNOV_BACKEND` also accepted) … note: the in-app
setting is the supported way; the default is compiled in).

## Features

- Streaming chat (`POST /api/ask/stream`, SSE meta/progress/delta/done)
  with a non-streaming `/api/ask` fallback on network failure.
- Model modes: Auto, WiseNtry-1B, CodeMind-1B, VisionMind-1B,
  ResearchMind-1B, DeepSeek (labelled third-party).
- Reply language that sticks (sent as `reply_language` on every
  request): English, Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi,
  Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu, Sanskrit, German,
  or Auto (script + romanized-input detection on the server).
- Image generation with a progress placeholder animating to 100%
  (server progress events), then the generated image; retrieved images
  are labelled "Retrieved", never presented as generated.
- PDF / DOCX / TXT / MD / CSV / JSON upload (`POST /api/upload`,
  base64) via the system file picker.
- Dynamic follow-up suggestion chips from the server response.
- Student Hub: college predictor + scholarships. There is no
  student-hub API on the server, so these screens send structured
  prompts to `/api/ask` and are clearly labelled **AI guidance, not
  official data** — always verify on official counselling/NSP sites.
- Material 3, custom teal theme, dark/light/system, iOS-style Liquid
  Glass (translucent blurred chrome/cards, specular borders; default
  on iOS/macOS, toggle in Settings), real WiseNtry logo (`assets/knov-logo.png`, icon mark `assets/knov-icon.png`) + Material vector icons; regenerate platform icons/splash with `python3 tool/generate_icons.py`
  only (no emojis anywhere in the UI), markdown + code
  rendering, copy/share, pinch-zoom image viewer, chat history saved
  locally (shared_preferences), drawer on phones / sidebar on
  tablet & desktop, safe areas + keyboard handling.
- Render cold-start friendly: "Waking the server…" banner with retry.

## Run it

Prerequisites: [Flutter stable](https://docs.flutter.dev/get-started/install)
(3.x) and, per platform, Android Studio/SDK, Xcode (iOS/macOS, on a Mac),
or the desktop toolchains (`flutter doctor` tells you what's missing).

```bash
cd flutter_app
flutter pub get
flutter run                 # connected device / emulator
flutter run -d chrome       # web
flutter run -d linux        # or windows / macos
```

Point at a local backend: run `python -m rag serve --port 8000` in the
repo root, then set Settings → Backend URL to `http://localhost:8000`
(use `http://10.0.2.2:8000` from the Android emulator).

## Build

```bash
flutter build apk --debug        # build/app/outputs/flutter-apk/app-debug.apk
flutter build apk --release      # release APK (signing below)
flutter build appbundle --release  # Play Store bundle (.aab)
flutter build web                # build/web/
flutter build linux              # build/linux/x64/release/bundle/
flutter build windows            # on Windows
flutter build macos              # on macOS
flutter build ios --release      # on macOS, needs signing (below)
flutter build ipa                # App Store / TestFlight archive
```

CI (`.github/workflows/flutter.yml`) builds the Android debug APK, web
and Linux bundles on every push/PR touching `flutter_app/**` and uploads
them as artifacts.

### Android release signing

1. Create a keystore:
   `keytool -genkey -v -keystore ~/knov.jks -keyalg RSA -keysize 2048 -validity 10000 -alias knov`
2. Create `android/key.properties` (never commit it):
   ```
   storeFile=/absolute/path/knov.jks
   storePassword=…
   keyAlias=wisentry
   keyPassword=…
   ```
3. In `android/app/build.gradle.kts`, load `key.properties` and use it in
   `signingConfigs.release` (see Flutter docs "Sign the app"), then
   `flutter build appbundle --release`.

Without `key.properties` the release build falls back to the debug key —
fine for testing, not for the Play Store.

### iOS / macOS signing (Apple account required)

You need a Mac with Xcode and an Apple ID (free account works for
running on your own device; a paid Apple Developer account is needed
for TestFlight/App Store).

1. `open ios/Runner.xcworkspace` (or `macos/Runner.xcworkspace`).
2. Select the **Runner** target → **Signing & Capabilities** →
   tick **Automatically manage signing** → choose your **Team**.
3. Change the bundle identifier if Xcode says it's taken
   (`com.knov.knovAi` by default).
4. Run from Xcode, or from the CLI:
   `flutter run -d <your-iphone>` / `flutter build ipa`.
5. For TestFlight/App Store: `flutter build ipa`, then upload
   `build/ios/ipa/*.ipa` with Transporter or Xcode Organizer.

## Tests

```bash
flutter analyze
flutter test
```

The Python backend is untouched; from the repo root
`python3 -m unittest discover -s tests` still passes.
