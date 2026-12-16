#!/usr/bin/env bash
# Check for the manually downloaded Pexels demo clip.
# This script NEVER downloads or scrapes stock media automatically.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXPECTED="${ROOT_DIR}/examples/input/pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4"

if [ -f "${EXPECTED}" ]; then
    echo "Demo input found: ${EXPECTED}"
    exit 0
fi

# Any *.mp4 in examples/input/ also satisfies the check.
if compgen -G "${ROOT_DIR}/examples/input/*.mp4" >/dev/null; then
    echo "Demo input found:"
    ls -1 "${ROOT_DIR}/examples/input/"*.mp4
    exit 0
fi

cat <<EOF
Demo input not found. Download it MANUALLY from the official Pexels page:
  https://www.pexels.com/video/video-of-a-man-talking-7415952/
Licence: https://www.pexels.com/license/
Then place the file in examples/input/ as:
  pexels-7415952-man-talking-uhd_3840_2160_25fps.mp4
This project never scrapes or auto-downloads stock media.
EOF
exit 1
