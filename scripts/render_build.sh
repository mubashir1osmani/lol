#!/usr/bin/env bash
# Temporary Render build helper while requirements.txt installs litellm from GitHub.
# BerriAI/litellm's PEP 517 build compiles a Rust bridge crate (edition = "2024",
# rust-toolchain.toml = 1.98.0) via maturin. Render's native Python image pre-sets
# CARGO_HOME=/usr/local/cargo (read-only) and may ship a different system rustc, so
# this script always redirects RUSTUP_HOME and CARGO_HOME to writable paths under
# ${XDG_CACHE_HOME:-/tmp} and installs the pinned toolchain there.
# TODO: once requirements.txt switches back to a PyPI wheel of litellm, Render can
# go back to `pip install -r requirements.txt` directly and this script can be removed.
set -euo pipefail

RUST_TOOLCHAIN="${LITELLM_RUST_TOOLCHAIN:-1.98.0}"
CACHE_ROOT="${XDG_CACHE_HOME:-/tmp}"

# Never inherit Render's read-only CARGO_HOME/RUSTUP_HOME (e.g. /usr/local/cargo).
export RUSTUP_HOME="${CACHE_ROOT}/rustup"
export CARGO_HOME="${CACHE_ROOT}/cargo"
export RUSTUP_TOOLCHAIN="${RUST_TOOLCHAIN}"
mkdir -p "${RUSTUP_HOME}" "${CARGO_HOME}"
export PATH="${CARGO_HOME}/bin:${PATH}"

has_pinned_rustc() {
  local rustc_bin="${CARGO_HOME}/bin/rustc"
  if [ ! -x "${rustc_bin}" ]; then
    return 1
  fi
  local version_out
  version_out="$("${rustc_bin}" --version 2>/dev/null || true)"
  case "${version_out}" in
    "rustc ${RUST_TOOLCHAIN} "*|"rustc ${RUST_TOOLCHAIN}-"*)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

if ! has_pinned_rustc; then
  if [ -x "${CARGO_HOME}/bin/rustup" ]; then
    echo "Installing Rust ${RUST_TOOLCHAIN} with cached rustup in ${RUSTUP_HOME}..."
    "${CARGO_HOME}/bin/rustup" toolchain install "${RUST_TOOLCHAIN}" --profile minimal
    "${CARGO_HOME}/bin/rustup" default "${RUST_TOOLCHAIN}"
  else
    echo "Installing Rust ${RUST_TOOLCHAIN} into ${RUSTUP_HOME} (CARGO_HOME=${CARGO_HOME})..."
    RUSTUP_INIT_SKIP_PATH_CHECK=yes \
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | RUSTUP_INIT_SKIP_PATH_CHECK=yes sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --no-modify-path
  fi
fi

echo "Using $(command -v rustc): $(rustc --version) (CARGO_HOME=${CARGO_HOME}, RUSTUP_HOME=${RUSTUP_HOME})"

# Use litellm's [profile.ci] (no fat LTO) so smaller Render build containers do not OOM.
export MATURIN_PEP517_ARGS="${MATURIN_PEP517_ARGS:---profile ci}"

if command -v pip >/dev/null 2>&1; then
  PIP_CMD=(pip)
else
  PIP_CMD=(python3 -m pip)
fi

"${PIP_CMD[@]}" install --upgrade pip
"${PIP_CMD[@]}" install -r requirements.txt
python3 -I -m compileall -q bot.py contributor_bot
