#!/bin/bash
# One-time setup for scripts/run_remote_b2.sh (RIGSA remote read of the real B2, Humble operator side).
#   scripts/setup_remote_b2.sh            installs into $RIGSA_REMOTE_DIR (default ~/.local/share/rigsa-remote-b2)
#
# Installs, without sudo and without touching system files:
#   zenoh/       zenoh-bridge-dds 1.10.2 (same version as RIGSA's bridge on pc4), official gnu standalone build.
#                It needs glibc >= 2.38 (Ubuntu 22.04 has 2.35), so zenoh/run-bridge.sh starts it with a private
#                glibc 2.39 taken from the Ubuntu 24.04 packages, like RIGSA's own wrapper on pc4.
#   unitree_ws/  unitree_go messages only (unitree_ros2), built for Humble: the pose tap decodes
#                rt/sportmodestate with them.
# Every download is pinned by version and SHA-256. Re-running skips what is already installed.
set -e -o pipefail
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/b2_common.sh"
set -u

ZENOH_VER=1.10.2
ZENOH_ZIP=zenoh-plugin-dds-$ZENOH_VER-x86_64-unknown-linux-gnu-standalone.zip
ZENOH_URL=https://github.com/eclipse-zenoh/zenoh-plugin-dds/releases/download/$ZENOH_VER/$ZENOH_ZIP
ZENOH_SHA=a2a8ba997c4edf634bd53ecba947db4cd7317261deb42ca4bd8320d42a936fac
LIBC_URL=http://archive.ubuntu.com/ubuntu/pool/main/g/glibc/libc6_2.39-0ubuntu8.13_amd64.deb
LIBC_SHA=e6fe66bfd5bbb40043020611458689937464965f928832128bb952deb6c4e37f
LIBGCC_URL='http://archive.ubuntu.com/ubuntu/pool/main/g/gcc-14/libgcc-s1_14.2.0-4ubuntu2~24.04.1_amd64.deb'
LIBGCC_SHA=aa7fadbe33b78bcf99885318040601c550c208929565b179891d9a3cc2aa68cd
UNITREE_REPO=https://github.com/unitreerobotics/unitree_ros2.git
UNITREE_SHA=668d1ec5a05d1c38d3306bdca7d59f2ba3581a88

die() { echo "ERROR: $*" >&2; exit 1; }
[ "$(uname -m)" = x86_64 ] || die "only x86_64 is supported (pinned downloads)"
[ -f /opt/ros/humble/setup.bash ] || die "ROS 2 Humble not found in /opt/ros/humble"
for c in curl unzip dpkg-deb sha256sum git colcon; do command -v "$c" >/dev/null || die "'$c' is required"; done

fetch() {   # fetch URL SHA256 OUT
    curl -fsSL -o "$3" "$1" || die "download failed: $1"
    echo "$2  $3" | sha256sum -c --quiet - || die "checksum mismatch: $1"
}

mkdir -p "$RIGSA_REMOTE_DIR"
Z=$RIGSA_REMOTE_DIR/zenoh
if [ -x "$Z/run-bridge.sh" ] && "$Z/run-bridge.sh" --version 2>/dev/null | grep -q "v$ZENOH_VER"; then
    echo "zenoh-bridge-dds $ZENOH_VER: already installed in $Z"
else
    echo "Installing zenoh-bridge-dds $ZENOH_VER into $Z"
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    fetch "$ZENOH_URL" "$ZENOH_SHA" "$tmp/bridge.zip"
    fetch "$LIBC_URL" "$LIBC_SHA" "$tmp/libc6.deb"
    fetch "$LIBGCC_URL" "$LIBGCC_SHA" "$tmp/libgcc.deb"
    mkdir -p "$tmp/x" "$Z/runtime"
    unzip -o -q "$tmp/bridge.zip" -d "$Z"
    dpkg-deb -x "$tmp/libc6.deb" "$tmp/x"
    dpkg-deb -x "$tmp/libgcc.deb" "$tmp/x"
    for f in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libgcc_s.so.1; do
        src=$(find "$tmp/x" -name "$f" | head -n 1)
        [ -n "$src" ] || die "$f not found in the Ubuntu packages"
        cp -L "$src" "$Z/runtime/$f"
    done
    cat > "$Z/run-bridge.sh" <<'EOF'
#!/bin/sh
# zenoh-bridge-dds with its private glibc (written by scripts/setup_remote_b2.sh).
D=$(cd "$(dirname "$0")" && pwd)
exec "$D/runtime/ld-linux-x86-64.so.2" --library-path "$D/runtime" "$D/zenoh-bridge-dds" "$@"
EOF
    chmod +x "$Z/run-bridge.sh"
    "$Z/run-bridge.sh" --version 2>/dev/null | grep -q "v$ZENOH_VER" || die "zenoh-bridge-dds does not start"
fi

U=$RIGSA_REMOTE_DIR/unitree_ws
if [ -f "$U/install/unitree_go/share/unitree_go/package.xml" ]; then
    echo "unitree_go: already built in $U"
else
    echo "Building unitree_go (unitree_ros2 ${UNITREE_SHA:0:7}) in $U"
    src=$U/src/unitree_ros2
    if [ ! -d "$src/.git" ]; then
        mkdir -p "$src"
        git -C "$src" init -q
        git -C "$src" remote add origin "$UNITREE_REPO"
    fi
    git -C "$src" fetch -q --depth 1 origin "$UNITREE_SHA"
    git -C "$src" checkout -q --detach FETCH_HEAD
    (
        cd "$U"
        unset RMW_IMPLEMENTATION
        set +u; source /opt/ros/humble/setup.bash; set -u
        colcon build --base-paths src/unitree_ros2/cyclonedds_ws/src/unitree --packages-select unitree_go \
            --event-handlers console_cohesion-
    ) || die "unitree_go build failed"
fi
echo "Done. Start the real B2 session with: scripts/b2 up"
