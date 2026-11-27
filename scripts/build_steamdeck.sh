#!/usr/bin/env bash
set -euo pipefail

# Build Godot 4.7+ XPBD GDExtension for Steam Deck (Linux x86_64, Zen 2 AVX2+FMA).
# Usage:
#   ./scripts/build_steamdeck.sh           # On macOS/other hosts: builds via Docker linux/amd64
#   ./scripts/build_steamdeck.sh --native  # Inside Linux x86_64 host or container

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-auto}"

if [[ "$MODE" == "--native" ]] || [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
    echo ">>> Configuring Steam Deck Linux x86_64 Zen2 Release + Debug GDExtension..."
    cd "$ROOT_DIR"
    cmake --preset linux-steamdeck-release
    cmake --build --preset linux-steamdeck-release -j
    ctest --test-dir build/linux-steamdeck-release --output-on-failure
    ./build/linux-steamdeck-release/bench_steamdeck

    cmake --preset linux-steamdeck-debug
    cmake --build --preset linux-steamdeck-debug --target xpbd_physics -j
    echo ">>> Steam Deck binaries emitted to demo/addons/xpbd_physics/bin/:"
    ls -lh demo/addons/xpbd_physics/bin/*linux*.so
else
    echo ">>> Host is $(uname -s)/$(uname -m); building Steam Deck Linux x86_64 binary via Docker..."
    docker build --platform linux/amd64 -t godot-xpbd-steamdeck -f "$ROOT_DIR/docker/Dockerfile.steamdeck" "$ROOT_DIR"
    docker run --rm --platform linux/amd64 -v "$ROOT_DIR:/workspace" godot-xpbd-steamdeck
fi
