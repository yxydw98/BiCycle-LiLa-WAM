#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${DRIVE_LOG_DIR:-}" ]; then
    LOG_DIR="$DRIVE_LOG_DIR"
elif [ -d "/content/drive/MyDrive" ]; then
    LOG_DIR="/content/drive/MyDrive/BiCycle-LiLa-WAM/logs"
else
    LOG_DIR="$REPO_ROOT/logs"
fi
mkdir -p "$LOG_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

VRAM_GB="$("$PYTHON_BIN" -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f}' if torch.cuda.is_available() else '0.0')")"
echo "Detected GPU VRAM: ${VRAM_GB} GB" | tee "$LOG_DIR/vram_probe.log"

USE_SMALL_VRAM="$("$PYTHON_BIN" -c "print('1' if float('${VRAM_GB}') < 30.0 else '0')")"
if [ "$USE_SMALL_VRAM" = "1" ]; then
    STAGE1_CFG="configs/stage1_subset8_l4_24gb.yaml"
    STAGE2_CFG="configs/stage1_subset8_l4_24gb.yaml"
    BS_ARGS=(2 4 8)
else
    STAGE1_CFG="configs/stage1_subset8_a100_40gb.yaml"
    STAGE2_CFG="configs/stage2_cycle_birrt.yaml"
    BS_ARGS=(4 8 16)
fi

echo "=== Running Stage 1 Probe ($STAGE1_CFG, batch_sizes=${BS_ARGS[*]}) ===" | tee -a "$LOG_DIR/vram_probe.log"
"$PYTHON_BIN" scripts/profile_vram.py \
    --config "$STAGE1_CFG" \
    --stage 1 \
    --batch-sizes "${BS_ARGS[@]}" \
    --out-json "$LOG_DIR/vram_profile_stage1.json" 2>&1 | tee -a "$LOG_DIR/vram_probe.log"

echo "=== Running Stage 2 Probe ($STAGE2_CFG, batch_sizes=${BS_ARGS[*]}) ===" | tee -a "$LOG_DIR/vram_probe.log"
"$PYTHON_BIN" scripts/profile_vram.py \
    --config "$STAGE2_CFG" \
    --stage 2 \
    --batch-sizes "${BS_ARGS[@]}" \
    --out-json "$LOG_DIR/vram_profile_stage2.json" 2>&1 | tee -a "$LOG_DIR/vram_probe.log"

echo "=== Colab Probe Complete ===" | tee -a "$LOG_DIR/vram_probe.log"
echo "Saved outputs:" | tee -a "$LOG_DIR/vram_probe.log"
echo "  - $LOG_DIR/vram_profile_stage1.json" | tee -a "$LOG_DIR/vram_probe.log"
echo "  - $LOG_DIR/vram_profile_stage2.json" | tee -a "$LOG_DIR/vram_probe.log"
echo "  - $LOG_DIR/vram_probe.log" | tee -a "$LOG_DIR/vram_probe.log"
