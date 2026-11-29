#!/usr/bin/env bash
# Temporary Render build helper while requirements.txt installs litellm from GitHub.
# BerriAI/litellm's PEP 517 build compiles a Rust bridge crate (edition = "2024",
# rust-toolchain.toml = 1.98.0) via maturin, whereas Render's native Python image
# ships an older Rust toolchain and mounts /usr/local/cargo read-only.
# TODO: once requirements.txt switches back to a PyPI wheel of litellm, Render can
# go back to `pip install -r requirements.txt` directly and this script can be removed.
set -euo pipefail

RUST_TOOLCHAIN="${LITELLM_RUST_TOOLCHAIN:-1.98.0}"
CACHE_ROOT="${XDG_CACHE_HOME:-/tmp}"
export RUSTUP_HOME="${RUSTUP_HOME:-${CACHE_ROOT}/rustup}"
export CARGO_HOME="${CARGO_HOME:-${CACHE_ROOT}/cargo}"
export PATH="${CARGO_HOME}/bin:${PATH}"

needs_rust_install() {
  if ! command -v rustc >/dev/null 2>&1; then
    return 0
  fi
  python3 -c '
import re, subprocess, sys
out = subprocess.check_output(["rustc", "--version"], text=True)
m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
if not m:
    sys.exit(0)
major, minor = int(m.group(1)), int(m.group(2))
sys.exit(1 if (major, minor) >= (1, 88) else 0)
'
}

if needs_rust_install; then
  echo "Installing Rust ${RUST_TOOLCHAIN} into ${RUSTUP_HOME} for litellm git wheel build..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --no-modify-path
fi

# Use litellm's [profile.ci] (no fat LTO) so smaller Render build containers do not OOM.
export MATURIN_PEP517_ARGS="${MATURIN_PEP517_ARGS:---profile ci}"

pip install --upgrade pip
pip install -r requirements.txt
python3 -I -m compileall -q bot.py contributor_bot
