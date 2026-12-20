#!/bin/bash
# Publish the built app as a GitHub release, so copies of Mandelzoom can update themselves
# (Mandelzoom > Check for updates). Bump APP_VERSION in mandelzoom.py, run ./build_app.sh,
# commit and push, then: ./release.sh "What's new in this version"
# Needs the GitHub CLI, signed in once: brew install gh && gh auth login
set -euo pipefail
cd "$(dirname "$0")"
VERSION=$(sed -n 's/^APP_VERSION = "\(.*\)".*/\1/p' mandelzoom.py)
BUILT=$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" dist/Mandelzoom.app/Contents/Info.plist)
if [ "$VERSION" != "$BUILT" ]; then
    echo "dist/Mandelzoom.app is version $BUILT but mandelzoom.py says $VERSION: run ./build_app.sh first" >&2
    exit 1
fi
gh release create "v$VERSION" dist/Mandelzoom.zip --title "Mandelzoom $VERSION" --notes "${1:-}"
echo "Released v$VERSION"
