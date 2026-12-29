#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Install or uninstall TurnipMetal.bundle on macOS 27.3 (Adreno X1-85, x1e-native-metal=2).
# Keeps mode 1 (/Library/GPUBundles/NativeAdrenoMetalV2.bundle) intact and places
# libAdrenoCompiler.dylib under /System/Library/Caches/TurnipMetal/ with a symlink back into
# TurnipMetal.bundle so com.apple.MTLCompilerService.sb allows mmap/read without modifying SSV.
set -euo pipefail

DEST_BUNDLES="/Library/GPUBundles"
DEST_BUNDLE="$DEST_BUNDLES/TurnipMetal.bundle"
CACHE_DIR="/System/Library/Caches/TurnipMetal"
CACHE_DYLIB="$CACHE_DIR/libAdrenoCompiler.dylib"
MODE1_BUNDLE="$DEST_BUNDLES/NativeAdrenoMetalV2.bundle"

SRC_BUNDLE=""
UNINSTALL=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage:
  sudo bash tools/install-macos-turnip.sh [--bundle PATH/TurnipMetal.bundle] [--dry-run]
  sudo bash tools/install-macos-turnip.sh --uninstall [--dry-run]

Options:
  --bundle PATH   Source TurnipMetal.bundle directory (default: auto-detect ./build/TurnipMetal.bundle)
  --uninstall     Remove TurnipMetal.bundle and /System/Library/Caches/TurnipMetal (preserves mode 1)
  --dry-run       Print actions without modifying the system
  -h, --help      Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --bundle)
            [ $# -ge 2 ] || { echo "ERROR: --bundle requires a path" >&2; exit 2; }
            SRC_BUNDLE="$2"
            shift 2
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

run_cmd() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

if [ "$DRY_RUN" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: please run as root (sudo bash $0 ...)" >&2
    exit 1
fi

if [ "$UNINSTALL" -eq 1 ]; then
    echo "==> Uninstalling TurnipMetal.bundle and compiler cache (mode 1 untouched)"
    run_cmd rm -rf "$DEST_BUNDLE" "$CACHE_DIR"
    if [ "$DRY_RUN" -eq 0 ]; then
        [ -d "$MODE1_BUNDLE" ] && echo "  [OK] Preserved mode 1 bundle: $MODE1_BUNDLE"
        echo "  [OK] Uninstalled TurnipMetal.bundle and $CACHE_DIR"
    fi
    exit 0
fi

if [ -z "$SRC_BUNDLE" ]; then
    SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    for cand in \
        "$PWD/TurnipMetal.bundle" \
        "$REPO_ROOT/build/TurnipMetal.bundle" \
        "$REPO_ROOT/build-phase1-out/TurnipMetal.bundle"; do
        if [ -d "$cand" ]; then
            SRC_BUNDLE="$cand"
            break
        fi
    done
fi

[ -n "$SRC_BUNDLE" ] && [ -d "$SRC_BUNDLE" ] || {
    echo "ERROR: TurnipMetal.bundle not found; pass --bundle PATH" >&2
    exit 1
}

for req in \
    "Contents/Info.plist" \
    "Contents/MacOS/TurnipMetal" \
    "Contents/Resources/libAdrenoCompiler.dylib"; do
    [ -e "$SRC_BUNDLE/$req" ] || {
        echo "ERROR: invalid bundle, missing $SRC_BUNDLE/$req" >&2
        exit 1
    }
done

TS="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR="/var/tmp/turnip-metal-backup-$TS"

echo "==> [1/4] Backing up existing TurnipMetal artifacts (if any)"
if [ -d "$DEST_BUNDLE" ] || [ -d "$CACHE_DIR" ]; then
    run_cmd mkdir -p "$BACKUP_DIR"
    [ -d "$DEST_BUNDLE" ] && run_cmd ditto "$DEST_BUNDLE" "$BACKUP_DIR/TurnipMetal.bundle"
    [ -d "$CACHE_DIR" ] && run_cmd ditto "$CACHE_DIR" "$BACKUP_DIR/TurnipMetal-cache"
    echo "  [OK] Backup saved at $BACKUP_DIR"
else
    echo "  [OK] Clean install (no prior TurnipMetal files)"
fi

echo "==> [2/4] Installing TurnipMetal.bundle to $DEST_BUNDLE"
run_cmd mkdir -p "$DEST_BUNDLES"
run_cmd rm -rf "$DEST_BUNDLE"
run_cmd ditto "$SRC_BUNDLE" "$DEST_BUNDLE"
run_cmd chown -R root:wheel "$DEST_BUNDLE"
run_cmd chmod -R a+rX,go-w "$DEST_BUNDLE"

echo "==> [3/4] Placing libAdrenoCompiler.dylib into $CACHE_DIR (MTLCompilerService sandbox)"
run_cmd mkdir -p "$CACHE_DIR"
SRC_DYLIB="$SRC_BUNDLE/Contents/Resources/libAdrenoCompiler.dylib"
run_cmd rm -f "$CACHE_DYLIB"
run_cmd cp -fL "$SRC_DYLIB" "$CACHE_DYLIB"
run_cmd chown -R root:wheel "$CACHE_DIR"
run_cmd chmod 0755 "$CACHE_DIR" "$CACHE_DYLIB"
run_cmd rm -f "$DEST_BUNDLE/Contents/Resources/libAdrenoCompiler.dylib"
run_cmd ln -s "$CACHE_DYLIB" "$DEST_BUNDLE/Contents/Resources/libAdrenoCompiler.dylib"

echo "==> [4/4] Verifying installation and mode 1 coexistence"
if [ "$DRY_RUN" -eq 0 ]; then
    LINK_TARGET="$(readlink "$DEST_BUNDLE/Contents/Resources/libAdrenoCompiler.dylib")"
    [ "$LINK_TARGET" = "$CACHE_DYLIB" ] || {
        echo "ERROR: unexpected symlink target: $LINK_TARGET" >&2
        exit 1
    }
    [ -x "$CACHE_DYLIB" ] || { echo "ERROR: $CACHE_DYLIB is not executable" >&2; exit 1; }
    shasum -a 256 "$DEST_BUNDLE/Contents/MacOS/TurnipMetal" "$CACHE_DYLIB"
    if [ -d "$MODE1_BUNDLE" ]; then
        echo "  [OK] Coexists cleanly with mode 1: $MODE1_BUNDLE"
    fi
    echo "  [OK] TurnipMetal.bundle installed for x1e-native-metal=2"
fi
