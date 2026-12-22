#!/usr/bin/env bash
# One-line installer for cpu-xray CLI + coding-agent skills (Claude Code, Antigravity, Codex):
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
set -euo pipefail

REPO_URL="${XRAY_SOURCE_REPO:-https://github.com/jasontitus/cpu-xray.git}"
INSTALL_DIR="${CPU_XRAY_HOME:-$HOME/.local/share/cpu-xray}"
BIN_DIR="${XRAY_BIN_DIR:-$HOME/.local/bin}"

mkdir -p "$(dirname "$INSTALL_DIR")" "$BIN_DIR"

if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only --quiet
else
  rm -rf "$INSTALL_DIR"
  git clone --depth 1 --quiet "$REPO_URL" "$INSTALL_DIR"
fi

# Zero-dependency launcher symlink (PEP-668 safe on macOS Homebrew & Ubuntu 24.04+)
ln -sfn "$INSTALL_DIR/skills/cpu-xray/scripts/cpu-xray" "$BIN_DIR/cpu-xray"

# Register coding-agent skills automatically across .agents, Claude Code, and Codex
for skill_root in "$HOME/.agents/skills" "$HOME/.claude/skills" "$HOME/.codex/skills"; do
  mkdir -p "$skill_root"
  if [ ! -e "$skill_root/cpu-xray" ] || [ -L "$skill_root/cpu-xray" ]; then
    ln -sfn "$INSTALL_DIR/skills/cpu-xray" "$skill_root/cpu-xray"
  fi
done

echo "Installed cpu-xray CLI -> $BIN_DIR/cpu-xray"
echo "Linked cpu-xray agent skill -> ~/.agents/skills, ~/.claude/skills, ~/.codex/skills"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Note: add $BIN_DIR to your PATH (export PATH=\"$BIN_DIR:\$PATH\")" ;;
esac
"$BIN_DIR/cpu-xray" doctor || true
