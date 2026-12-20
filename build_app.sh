#!/bin/bash
# Build dist/Mandelzoom.app, a double-click app that needs nothing else installed.
#
# Run on a Mac with an Apple chip, using a Python built for Apple chips (Anaconda's is):
#     ./build_app.sh                      # uses ~/anaconda3/bin/python3
#     PYTHON=/path/to/python3 ./build_app.sh
# The app only runs on Apple-chip Macs.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-$HOME/anaconda3/bin/python3}"
VENV=.build-venv

if [ "$("$PYTHON" -c 'import platform; print(platform.machine())')" != "arm64" ]; then
    echo "error: $PYTHON is not an Apple-chip (arm64) Python; set PYTHON=... to one that is" >&2
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements.txt pyinstaller

# App icon: a Mandelbrot render of preset 3
mkdir -p build/icon.iconset
"$VENV/bin/python" mandelzoom.py still --preset 3 --zoom 3e3 --width 1024 --height 1024 \
    --ssaa 2 --palette dusk --out build/icon.png
for s in 16 32 128 256 512; do
    sips -z $s $s build/icon.png --out build/icon.iconset/icon_${s}x${s}.png >/dev/null
    sips -z $((s * 2)) $((s * 2)) build/icon.png --out build/icon.iconset/icon_${s}x${s}@2x.png >/dev/null
done
iconutil -c icns build/icon.iconset -o build/Mandelzoom.icns

"$VENV/bin/pyinstaller" --noconfirm --clean --windowed \
    --name Mandelzoom \
    --icon build/Mandelzoom.icns \
    --osx-bundle-identifier local.mandelzoom.app \
    --target-arch arm64 \
    --collect-all imageio_ffmpeg \
    mandelzoom.py

# Videos take hours: stop macOS from throttling the app (App Nap) when its window is hidden
# or the screen is locked. Editing Info.plist breaks the signature, so sign again (ad hoc).
PLIST=dist/Mandelzoom.app/Contents/Info.plist
/usr/libexec/PlistBuddy -c "Add :LSAppNapIsDisabled bool true" "$PLIST"
# Standard app details (category, version, display name) so macOS features such as Screen Time
# can identify and list the app like any other.
/usr/libexec/PlistBuddy -c "Add :LSApplicationCategoryType string public.app-category.education" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName Mandelzoom" "$PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string Mandelzoom" "$PLIST"
VERSION=$(sed -n 's/^APP_VERSION = "\(.*\)".*/\1/p' mandelzoom.py)
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string $VERSION" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $VERSION" "$PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string $VERSION" "$PLIST"
codesign --force --deep --sign - dist/Mandelzoom.app
rm -f dist/Mandelzoom.zip
ditto -c -k --keepParent dist/Mandelzoom.app dist/Mandelzoom.zip    # what a release publishes

echo
echo "Built dist/Mandelzoom.app (version $VERSION) and dist/Mandelzoom.zip"
