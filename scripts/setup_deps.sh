#!/usr/bin/env bash
# Clone FIDESlib at the pinned commit into third_party/ and print the T1.2 build command.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIDESLIB_URL="https://github.com/CAPS-UMU/FIDESlib.git"
FIDESLIB_COMMIT="ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad"
DEST="${REPO_ROOT}/third_party/FIDESlib"

mkdir -p "${REPO_ROOT}/third_party"
if [[ ! -d "${DEST}/.git" ]]; then
    git clone "${FIDESLIB_URL}" "${DEST}"
fi
git -C "${DEST}" checkout "${FIDESLIB_COMMIT}"

cat <<EOF
Build command verified in T1.2 (run inside WSL Ubuntu-22.04):
  cd third_party/FIDESlib
  cmake -S . -B build/fideslib -DFIDESLIB_INSTALL_OPENFHE=ON -DFIDESLIB_ARCH=89-real -DOPENFHE_INSTALL_PREFIX=\$HOME/openfhe-install
  cmake --build build/fideslib -j4
EOF
