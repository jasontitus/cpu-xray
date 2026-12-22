#!/usr/bin/env bash
# One-line installer for cpu-xray CLI + coding-agent skills (+ optional Sushi + fine-tuned X-Ray model stacks):
#   Tools + skills only:  curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
#   + 64 GB Mistral stack: curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-mistral
#   + 128 GB DeepSeek:     curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-deepseek
set -euo pipefail

STACK=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --with-mistral|--stack=mistral) STACK="mistral"; shift ;;
    --with-deepseek|--stack=deepseek) STACK="deepseek"; shift ;;
    --with-inkling|--stack=inkling) STACK="inkling"; shift ;;
    --stack) STACK="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: install.sh [--with-mistral | --with-deepseek | --with-inkling] [--dry-run]"
      echo "  (no flags)       Install CLI + Claude/Antigravity/Codex agent skills"
      echo "  --with-mistral   Also install Sushi + Mistral 5 Nano (64 GB Mac) + X-Ray Step-210 adapter"
      echo "  --with-deepseek  Also install Sushi + DeepSeek-V4.1-Flash-1214 (128 GB+ Mac) + X-Ray-T1 adapter"
      echo "  --with-inkling   Also download Inkling-2-Mini Metal-Loop R6 MLX-8bit (32 GB+ Mac Metal specialist, 26.4B-A3.4B ~18.6 GB)"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

run_or_echo() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

ensure_hf_cli() {
  if command -v hf >/dev/null 2>&1; then
    HF_CMD="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD="huggingface-cli"
  else
    echo "Installing huggingface_hub CLI..."
    run_or_echo python3 -m pip install --quiet -U "huggingface_hub[cli]"
    HF_CMD="hf"
  fi
}

ensure_sushi() {
  if ! command -v sushi >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "Installing Sushi inference server via Homebrew..."
      run_or_echo brew install beamivalice/tap/sushi
    else
      echo "Install Homebrew (https://brew.sh) then run: brew install beamivalice/tap/sushi" >&2
      [ "$DRY_RUN" = "1" ] || exit 1
    fi
  fi
}

setup_stack() {
  case "$STACK" in
    "")
      return 0
      ;;
    mistral)
      ensure_sushi
      ensure_hf_cli
      ADAPTER_DIR="$HOME/.sushi/adapters/Mistral-5-Nano-XRay"
      OUT_PACK="$HOME/.sushi/models/Mistral-5-Nano-95B-A7B-XRay"
      if [ ! -f "$HOME/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/params.json" ]; then
        run_or_echo sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi
      fi
      run_or_echo "$HF_CMD" download sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi --local-dir "$ADAPTER_DIR"
      run_or_echo python3 "$ADAPTER_DIR/fold_into_sushi.py" --out-pack "$OUT_PACK"
      echo ""
      echo "=== Ready: Mistral 5 Nano + X-Ray Step-210 (64 GB Mac, 41-55 tok/s) ==="
      echo "1) Start Sushi:   sushi serve --model $OUT_PACK"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    deepseek)
      ensure_sushi
      ensure_hf_cli
      ADAPTER_DIR="$HOME/.sushi/adapters/DeepSeek-1214-XRay-T1"
      BASE_PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
      if [ ! -d "$BASE_PACK" ]; then
        run_or_echo sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
      fi
      run_or_echo "$HF_CMD" download sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi --local-dir "$ADAPTER_DIR"
      echo ""
      echo "=== Ready: DeepSeek-V4.1-Flash-1214 + X-Ray-T1 (128 GB+ Mac Studio) ==="
      echo "1) Start Sushi:   sushi serve --model $BASE_PACK --loop $ADAPTER_DIR --loop-depth 1"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    inkling)
      ensure_hf_cli
      MODEL_DIR="$HOME/.mlx-serve/models/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit"
      run_or_echo "$HF_CMD" download sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit --local-dir "$MODEL_DIR"
      echo ""
      echo "=== Ready: Inkling-2-Mini Metal-Loop R6 (32 GB+ Mac Metal Specialist, 26.4B-A3.4B ~18.6 GB) ==="
      echo "Serve with mlx-serve (https://github.com/ddalcu/mlx-serve):"
      echo "  mlx-serve --model $MODEL_DIR --port 11434"
      ;;
    *)
      echo "Unsupported --stack '$STACK' (choose: mistral, deepseek, inkling)" >&2
      exit 2
      ;;
  esac
}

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

ln -sfn "$INSTALL_DIR/skills/cpu-xray/scripts/cpu-xray" "$BIN_DIR/cpu-xray"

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
setup_stack
