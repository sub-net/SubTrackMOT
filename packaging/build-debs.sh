#!/usr/bin/env bash
set -euo pipefail

# Build Debian packages for SubTrackMOT:
#   - sub-trackmot_<ver>-1_<arch>.deb
#   - libsubtrackmot0_<ver>-1_<arch>.deb
#   - libsubtrackmot-dev_<ver>-1_<arch>.deb
#   - SHA256SUMS

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
VERSION=""
ARCH=""
MULTIARCH=""
BIN_DIR=""
MAINTAINER="Sub-Net e.U. <info@sub-net.at>"
HOMEPAGE="https://git.exil.es/algo/SubTrackMOT"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --bin-dir) BIN_DIR="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --multiarch) MULTIARCH="$2"; shift 2 ;;
        *) echo "error: unknown argument: $1" >&2; exit 2 ;;
    esac
done

test -n "${OUT_DIR}"
CARGO_VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
HEADER_SRC="${REPO_ROOT}/crates/sub-trackmot-ffi/include/sub_trackmot.h"
HEADER_VERSION="$(awk -F'"' '/^#define SUB_TRACKMOT_VERSION_STRING[[:space:]]+"/ { print $2; exit }' "${HEADER_SRC}")"
VERSION="${VERSION:-${CARGO_VERSION}}"
VERSION="${VERSION#v}"
test "${VERSION}" = "${CARGO_VERSION}"
test "${VERSION}" = "${HEADER_VERSION}"

SOVERSION="${VERSION%%.*}"
DEB_VERSION="${VERSION}-1"
ARCH="${ARCH:-$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)}"
MULTIARCH="${MULTIARCH:-$(dpkg-architecture -qDEB_HOST_MULTIARCH)}"
BIN_DIR="${BIN_DIR:-${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release}"

CLI_BIN="${BIN_DIR}/sub-trackmot"
SO_BIN="${BIN_DIR}/libsub_trackmot.so"
A_BIN="${BIN_DIR}/libsub_trackmot.a"
PC_TEMPLATE="${REPO_ROOT}/crates/sub-trackmot-ffi/sub-trackmot.pc.in"
LICENSE_SRC="${REPO_ROOT}/LICENSE"
README_SRC="${REPO_ROOT}/README.md"

for req in "${CLI_BIN}" "${SO_BIN}" "${A_BIN}" "${HEADER_SRC}" "${PC_TEMPLATE}" "${LICENSE_SRC}" "${README_SRC}"; do
    test -f "${req}"
done

EXPECTED_SONAME="libsub_trackmot.so.${SOVERSION}"
ACTUAL_SONAME="$(readelf -d "${SO_BIN}" | awk '/\(SONAME\)/ && !s { gsub(/^\[|\]$/, "", $NF); s = $NF } END { print s }')"
test "${ACTUAL_SONAME}" = "${EXPECTED_SONAME}"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

write_copyright() {
    local dst="$1"
    {
        cat <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubTrackMOT
Upstream-Contact: Sub-Net e.U. <info@sub-net.at>
Source: https://git.exil.es/algo/SubTrackMOT

Files: *
Copyright: 2026 Sub-Net e.U. and SubTrackMOT contributors
License: MITNC-1.1
EOF
        awk '{ if ($0 == "") print " ."; else print " " $0 }' "${LICENSE_SRC}"
    } > "${dst}"
    chmod 0644 "${dst}"
}

compute_shlib_depends() {
    local elf_path="$1"
    local fallback="libc6 (>= 2.34), libgcc-s1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        printf '%s' "${fallback}"
        return 0
    fi
    local work="${STAGE}/shlibdeps"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-trackmot
Maintainer: ${MAINTAINER}

Package: sub-trackmot
Architecture: ${ARCH}
EOF
    local out
    if out="$(cd "${work}" && dpkg-shlibdeps -O "${elf_path}" 2>/dev/null)"; then
        local deps
        deps="$(printf '%s\n' "${out}" | awk -F'^shlibs:Depends=' 'NF == 2 && !d { d = $2 } END { print d }')"
        if [[ -n "${deps}" ]]; then
            printf '%s' "${deps}"
            return 0
        fi
    fi
    printf '%s' "${fallback}"
}

installed_size_kb() {
    du -sk --apparent-size --exclude=DEBIAN "$1" | awk '{ print $1 }'
}

CLI_ROOT="${STAGE}/sub-trackmot"
install -d -m 0755 "${CLI_ROOT}/DEBIAN" "${CLI_ROOT}/usr/bin" "${CLI_ROOT}/usr/share/doc/sub-trackmot"
install -m 0755 "${CLI_BIN}" "${CLI_ROOT}/usr/bin/sub-trackmot"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-trackmot/copyright"
install -m 0644 "${README_SRC}" "${CLI_ROOT}/usr/share/doc/sub-trackmot/README.md"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-trackmot
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${CLI_ROOT}")
Section: utils
Priority: optional
Homepage: ${HOMEPAGE}
Depends: $(compute_shlib_depends "${CLI_ROOT}/usr/bin/sub-trackmot")
Description: STM1 multi-object tracking and JV assignment CLI
 Embedded-safe ByteTrack, OC-SORT, ByteTraX, MR2-ByteTrack, and native
 rectangular Jonker-Volgenant linear assignment tool.
EOF
CLI_DEB="${OUT_DIR}/sub-trackmot_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}" >/dev/null

LIB_PKG="libsubtrackmot${SOVERSION}"
LIB_ROOT="${STAGE}/${LIB_PKG}"
install -d -m 0755 "${LIB_ROOT}/DEBIAN" "${LIB_ROOT}/usr/lib/${MULTIARCH}" "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO_BIN}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_trackmot.so.${VERSION}"
ln -s "libsub_trackmot.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_trackmot.so.${SOVERSION}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"
printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_trackmot %s %s (>= %s)\n' "${SOVERSION}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${LIB_ROOT}")
Section: libs
Priority: optional
Homepage: ${HOMEPAGE}
Depends: $(compute_shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_trackmot.so.${VERSION}")
Description: SubTrackMOT C99 runtime library
 Shared library for multi-object tracking and rectangular JV assignment.
EOF
LIB_DEB="${OUT_DIR}/${LIB_PKG}_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}" >/dev/null

DEV_ROOT="${STAGE}/libsubtrackmot-dev"
install -d -m 0755 "${DEV_ROOT}/DEBIAN" "${DEV_ROOT}/usr/include" "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" "${DEV_ROOT}/usr/share/doc/libsubtrackmot-dev"
install -m 0644 "${HEADER_SRC}" "${DEV_ROOT}/usr/include/sub_trackmot.h"
ln -s "libsub_trackmot.so.${SOVERSION}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_trackmot.so"
install -m 0644 "${A_BIN}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_trackmot.a"
sed -e "s|@PREFIX@|/usr|g" -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" -e "s|@INCLUDEDIR@|\${prefix}/include|g" -e "s|@VERSION@|${VERSION}|g" \
    "${PC_TEMPLATE}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-trackmot.pc"
chmod 0644 "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-trackmot.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubtrackmot-dev/copyright"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubtrackmot-dev
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${DEV_ROOT}")
Section: libdevel
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_PKG} (= ${DEB_VERSION})
Description: SubTrackMOT C99 development files
 Header, static library, shared-library symlink, and pkg-config metadata.
EOF
DEV_DEB="${OUT_DIR}/libsubtrackmot-dev_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}" >/dev/null

(cd "${OUT_DIR}" && sha256sum "$(basename "${CLI_DEB}")" "$(basename "${LIB_DEB}")" "$(basename "${DEV_DEB}")" > SHA256SUMS)
