#!/usr/bin/env bash
# Render build script for the Aria PR Review Dashboard web service.
# Installs Elm 0.19.1 into a writable cache path, compiles dashboard/frontend
# to dashboard/frontend/main.js, and installs dashboard/server/requirements.txt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_ROOT="${XDG_CACHE_HOME:-/tmp}"
ELM_VERSION="0.19.1"
ELM_BIN_DIR="${CACHE_ROOT}/elm-${ELM_VERSION}/bin"
export ELM_HOME="${CACHE_ROOT}/elm-home"

mkdir -p "${ELM_BIN_DIR}" "${ELM_HOME}"

has_elm() {
  local bin="$1"
  [ -x "${bin}" ] && [ "$("${bin}" --version 2>/dev/null || true)" = "${ELM_VERSION}" ]
}

ELM_BIN=""
if command -v elm >/dev/null 2>&1 && has_elm "$(command -v elm)"; then
  ELM_BIN="$(command -v elm)"
elif has_elm "${ELM_BIN_DIR}/elm"; then
  ELM_BIN="${ELM_BIN_DIR}/elm"
else
  OS="$(uname -s)"
  ARCH="$(uname -m)"
  if [ "${OS}" = "Linux" ] && [ "${ARCH}" = "x86_64" ]; then
    echo "Installing Elm ${ELM_VERSION} Linux x86_64 binary into ${ELM_BIN_DIR}..."
    TMP_GZ="${ELM_BIN_DIR}/elm.gz.tmp"
    curl -fsSL \
      "https://github.com/elm/compiler/releases/download/${ELM_VERSION}/binary-for-linux-64-bit.gz" \
      -o "${TMP_GZ}"
    gzip -dc "${TMP_GZ}" > "${ELM_BIN_DIR}/elm"
    rm -f "${TMP_GZ}"
    chmod +x "${ELM_BIN_DIR}/elm"
    ELM_BIN="${ELM_BIN_DIR}/elm"
  elif command -v npm >/dev/null 2>&1; then
    echo "Installing Elm ${ELM_VERSION} via npm into ${CACHE_ROOT}/elm-npm..."
    NPM_PREFIX="${CACHE_ROOT}/elm-npm"
    mkdir -p "${NPM_PREFIX}"
    npm install --no-save --prefix "${NPM_PREFIX}" "elm@0.19.1-6"
    ELM_BIN="${NPM_PREFIX}/node_modules/.bin/elm"
  else
    echo "Error: cannot install Elm ${ELM_VERSION} on ${OS}/${ARCH} without npm." >&2
    exit 1
  fi
fi

echo "Compiling Elm frontend with ${ELM_BIN} ($("${ELM_BIN}" --version))..."
(
  cd "${REPO_ROOT}/dashboard/frontend"
  "${ELM_BIN}" make src/Main.elm --optimize --output=main.js
)

if [ "${DASHBOARD_SKIP_PIP:-0}" != "1" ]; then
  if command -v pip >/dev/null 2>&1; then
    PIP_CMD=(pip)
  else
    PIP_CMD=(python3 -m pip)
  fi
  echo "Installing dashboard server Python requirements..."
  "${PIP_CMD[@]}" install -r "${REPO_ROOT}/dashboard/server/requirements.txt"
fi

python3 -I -m compileall -q "${REPO_ROOT}/dashboard/server"
echo "Aria dashboard build complete."
