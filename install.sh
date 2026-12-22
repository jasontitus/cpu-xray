#!/usr/bin/env bash
# One-line installer for cpu-xray CLI + coding-agent skills (+ optional Sushi + fine-tuned X-Ray model stacks):
#   Tools + skills only:  curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
#   + 64 GB+ Mistral:     curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-mistral
#   + 128 GB+ DeepSeek:   curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-deepseek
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
      echo "  --with-mistral   Also install Sushi + Mistral 5 Nano (64 GB+ Mac) + X-Ray Step-210 adapter"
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

is_apple_silicon_mac() {
  [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]
}

hf_download_repo() {
  local repo_id="$1"
  local local_dir="$2"
  local hf_venv="$HOME/.local/share/xray-hf-venv"

  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] hf download $repo_id --local-dir $local_dir"
    return 0
  fi

  if command -v hf >/dev/null 2>&1; then
    hf download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  if [ -x "$hf_venv/bin/hf" ]; then
    "$hf_venv/bin/hf" download "$repo_id" --local-dir "$local_dir"
    return 0
  fi

  # Tier 2: PEP-668-safe isolated venv when python3 -m venv + pip are available
  if python3 -m venv "$hf_venv" >/dev/null 2>&1 && "$hf_venv/bin/python3" -m pip install --quiet -U "huggingface_hub[cli]" >/dev/null 2>&1; then
    "$hf_venv/bin/hf" download "$repo_id" --local-dir "$local_dir"
    return 0
  fi
  rm -rf "$hf_venv" 2>/dev/null || true

  # Tier 3: Zero-dependency Python stdlib Hugging Face Hub downloader (works even when pip & python3-venv are missing!)
  echo "Downloading $repo_id -> $local_dir via built-in stdlib fetcher..."
  python3 - "$repo_id" "$local_dir" <<'PY'
import json, os, shutil, sys, urllib.parse, urllib.request
from pathlib import Path

repo_id, out_root = sys.argv[1], Path(sys.argv[2]).expanduser()
out_root.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or ""
if not token:
    tp = Path.home() / ".cache" / "huggingface" / "token"
    if tp.is_file():
        token = tp.read_text(encoding="utf-8").strip()

headers = {"User-Agent": "xray-stdlib-installer/1.0"}
if token:
    headers["Authorization"] = f"Bearer {token}"

api_url = f"https://huggingface.co/api/models/{repo_id}"
req = urllib.request.Request(api_url, headers=headers)
with urllib.request.urlopen(req, timeout=60) as resp:
    info = json.loads(resp.read().decode("utf-8"))

siblings = [s["rfilename"] for s in info.get("siblings", []) if s.get("rfilename") and not s["rfilename"].startswith(".gitattributes")]
for idx, rel in enumerate(siblings, 1):
    dst = out_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    quoted = "/".join(urllib.parse.quote(p, safe="") for p in rel.split("/"))
    f_url = f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"
    f_req = urllib.request.Request(f_url, headers=headers)
    tmp_dst = dst.with_name(dst.name + ".part")
    print(f"  [{idx}/{len(siblings)}] {rel}", flush=True)
    with urllib.request.urlopen(f_req, timeout=300) as r, tmp_dst.open("wb") as wf:
        shutil.copyfileobj(r, wf, length=4 << 20)
    tmp_dst.replace(dst)
print(f"Downloaded {len(siblings)} files to {out_root}")
PY
}

ensure_sushi() {
  if ! command -v sushi >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "Installing Sushi inference server via Homebrew..."
      run_or_echo brew install beamivalice/tap/sushi
    else
      echo "Install Homebrew (https://brew.sh) on macOS, then run: brew install beamivalice/tap/sushi" >&2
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
      ADAPTER_DIR="$HOME/.sushi/adapters/Mistral-5-Nano-XRay"
      OUT_PACK="$HOME/.sushi/models/Mistral-5-Nano-95B-A7B-XRay"
      if ! is_apple_silicon_mac; then
        echo "Note: Sushi (Apple MLX) runs on Apple Silicon macOS (M1-M5); downloading PEFT/MLX adapter weights only on $(uname -s) $(uname -m)..."
        hf_download_repo sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi "$ADAPTER_DIR"
        echo ""
        echo "=== Downloaded Mistral 5 Nano X-Ray Step-210 Adapter -> $ADAPTER_DIR ==="
        echo "Serve the PEFT adapter ($ADAPTER_DIR/peft) on your Linux GPU server (e.g. vLLM) and run:"
        echo "  cpu-xray optimize <spec.json> --api-base http://127.0.0.1:8000/v1 --model <served-name> --k 8"
        return 0
      fi
      ensure_sushi
      if [ ! -f "$HOME/.sushi/models/beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi/params.json" ]; then
        run_or_echo sushi pull beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi
      fi
      hf_download_repo sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi "$ADAPTER_DIR"
      run_or_echo python3 "$ADAPTER_DIR/fold_into_sushi.py" --out-pack "$OUT_PACK"
      echo ""
      echo "=== Ready: Mistral 5 Nano + X-Ray Step-210 (64 GB+ Mac, 41-55 tok/s on M2 Max) ==="
      echo "1) Start Sushi:   sushi serve --model $OUT_PACK"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    deepseek)
      ADAPTER_DIR="$HOME/.sushi/adapters/DeepSeek-1214-XRay-T1"
      BASE_PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw"
      if ! is_apple_silicon_mac; then
        echo "Note: Sushi (Apple MLX) runs on Apple Silicon macOS (M1-M5); downloading DeepSeek-1214 X-Ray-T1 adapter bundle for Linux vLLM (dsv41_loop)..."
        hf_download_repo sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi "$ADAPTER_DIR"
        echo ""
        echo "=== Downloaded DeepSeek-V4.1-Flash-1214 X-Ray-T1 Adapter -> $ADAPTER_DIR ==="
        echo "Serve on Linux multi-GPU with vLLM + dsv41_loop (DSV41_LOOP_DIR=$ADAPTER_DIR/stage3_elite DSV41_LOOP_CONTROL_T1=1) and run:"
        echo "  cpu-xray optimize <spec.json> --api-base http://127.0.0.1:8000/v1 --model deepseek-1214-xray --k 8"
        return 0
      fi
      ensure_sushi
      if [ ! -d "$BASE_PACK" ]; then
        run_or_echo sushi pull beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw
      fi
      hf_download_repo sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi "$ADAPTER_DIR"
      echo ""
      echo "=== Ready: DeepSeek-V4.1-Flash-1214 + X-Ray-T1 (128 GB+ Mac Studio) ==="
      echo "1) Start Sushi:   sushi serve --model $BASE_PACK --loop $ADAPTER_DIR --loop-depth 1"
      echo "2) Launch agent:  sushi launch claude   # (or: sushi launch codex / agy)"
      ;;
    inkling)
      MODEL_DIR="$HOME/.mlx-serve/models/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit"
      if ! is_apple_silicon_mac && [ "$DRY_RUN" != "1" ]; then
        echo "Note: Inkling-2-Mini-Metal-Loop-R6-MLX-8bit (~18.6 GB MLX 8-bit) requires Apple Silicon macOS (32 GB+ Mac) + mlx-serve."
        echo "Skipping 18.6 GB MLX checkpoint download on $(uname -s) $(uname -m). (Pass --with-mistral or --with-deepseek for Linux PEFT/vLLM adapters.)"
        return 0
      fi
      hf_download_repo sliderforthewin/Inkling-2-Mini-Metal-Loop-R6-MLX-8bit "$MODEL_DIR"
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
TARBALL_URL="https://codeload.github.com/jasontitus/cpu-xray/tar.gz/refs/heads/main"
INSTALL_DIR="${CPU_XRAY_HOME:-$HOME/.local/share/cpu-xray}"
BIN_DIR="${XRAY_BIN_DIR:-$HOME/.local/bin}"

mkdir -p "$(dirname "$INSTALL_DIR")" "$BIN_DIR"

if command -v git >/dev/null 2>&1; then
  if [ -d "$INSTALL_DIR/.git" ]; then
    git -C "$INSTALL_DIR" pull --ff-only --quiet
  else
    rm -rf "$INSTALL_DIR"
    git clone --depth 1 --quiet "$REPO_URL" "$INSTALL_DIR"
  fi
else
  rm -rf "$INSTALL_DIR"
  mkdir -p "$INSTALL_DIR"
  curl -fsSL "$TARBALL_URL" | tar -xz -C "$INSTALL_DIR" --strip-components=1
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
"$BIN_DIR/cpu-xray" --help >/dev/null
"$BIN_DIR/cpu-xray" doctor || true
setup_stack
