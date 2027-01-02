#!/usr/bin/env bash
# gemma-bot from nothing to its setup page, on macOS (Apple Silicon) or Ubuntu. In Terminal:
#
#   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/jrklab/gemma-bot/main/install.sh)"
#
# or, in a checkout: ./install.sh. It installs what is missing (git, uv, llama.cpp; on a Mac Homebrew
# too, for llama.cpp), fetches gemma-bot into ~/gemma-bot (GEMMA_BOT_HOME names another folder), and
# opens the page. Safe to run again: what is there already is left as it is. --no-page stops before the page.
set -euo pipefail

REPO=https://github.com/jrklab/gemma-bot.git
say() { printf '\n== %s\n' "$*"; }
die() { printf '\n%s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

OS=$(uname -s)
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"   # where uv, our llama-server link and Homebrew go

if [ "$OS" = Darwin ]; then
  [ "$(uname -m)" = arm64 ] || die "This Mac has an Intel processor. gemma-bot needs Apple Silicon (M1 or later)."
  if ! xcode-select -p >/dev/null 2>&1; then
    say "Installing Apple's command line tools: press Install in the window that opens"
    xcode-select --install || true
    until xcode-select -p >/dev/null 2>&1; do sleep 5; done
  fi
  if ! have llama-server; then
    if ! have brew; then
      say "Installing Homebrew (it asks for your password)"
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    fi
    say "Installing llama.cpp, the program that runs Gemma"
    brew install llama.cpp
  fi
elif [ "$OS" = Linux ]; then
  have apt-get || die "This script knows Ubuntu only. For another Linux, follow docs/setup/computer.md."
  need=()
  for p in git curl build-essential cmake libportaudio2 lsof; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
  if [ ${#need[@]} -gt 0 ]; then
    say "Installing ${need[*]} (it asks for your password)"
    sudo apt-get update && sudo apt-get install -y "${need[@]}"
  fi
  if ! have llama-server; then
    say "Building llama.cpp, the program that runs Gemma (5 minutes or more)"
    [ -d "$HOME/llama.cpp" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
    gpu=()
    if have nvidia-smi && have nvcc; then gpu=(-DGGML_CUDA=ON)
    elif have nvidia-smi; then echo "An NVIDIA card, but no CUDA toolkit: Gemma will run on the processor, slowly (docs/setup/computer.md, section 4)."; fi
    cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release ${gpu[@]+"${gpu[@]}"}
    # a number: a bare -j starts every compiler at once (40 of them filled a 16 GB laptop, Jan 1 2027)
    cmake --build "$HOME/llama.cpp/build" --config Release -j "$(nproc)" --target llama-server
    mkdir -p "$HOME/.local/bin"
    ln -sf "$HOME/llama.cpp/build/bin/llama-server" "$HOME/.local/bin/llama-server"
  fi
else
  die "gemma-bot runs on macOS or Ubuntu."
fi

if ! have uv; then
  say "Installing uv, which manages gemma-bot's Python"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# Run from a checkout: that one. Else the folder in the home directory, fetched the first time.
here=$(cd "$(dirname "${BASH_SOURCE[0]:-/nowhere}")" 2>/dev/null && pwd || true)
if [ -n "$here" ] && [ -f "$here/tools/start_models.sh" ]; then
  home=$here
else
  home=${GEMMA_BOT_HOME:-$HOME/gemma-bot}
  if [ -e "$home" ]; then
    [ -f "$home/tools/start_models.sh" ] || die "$home exists and isn't gemma-bot. Set GEMMA_BOT_HOME to another folder."
  else
    say "Fetching gemma-bot into $home"
    git clone "$REPO" "$home"
  fi
fi
cd "$home"
say "Installing gemma-bot's Python packages"
uv sync --all-packages --locked --inexact   # --inexact: extras already installed (voice) stay

[ "${1:-}" = --no-page ] && { say "Installed. Open the setup page with: cd $home && uv run gemma-bot-setup"; exit 0; }
say "Opening the setup page. Next time: cd $home && uv run gemma-bot-setup"
exec uv run gemma-bot-setup
