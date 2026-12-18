#!/usr/bin/env bash
# =============================================================================
# StrataTok Phase-2 Rust + GPU Host Handoff Bundle
# Release: v0.1.0-phase1 -> Phase-2 Production Scaling & Iso-FLOP Validation
# =============================================================================
# Executes the complete verification, archival, scaling sweep, and Iso-FLOP
# launch sequence on a host equipped with Rust (cargo/rustc), Python >= 3.10
# (maturin), Node.js >= 20 (npx/tsx), and NVIDIA GPUs (for Step 4).
#
# Usage:
#   # 1. Run mandatory Rust parity + SHA-256 archival only (CPU host):
#   bash scripts/phase2_host_handoff.sh
#
#   # 2. Run full Phase-2 corpus scaling sweep + Iso-FLOP training (Rust + GPU host):
#   TRAIN_SHARDS=/data/phase2/train.jsonl \
#   VAL_SHARDS=/data/phase2/val.jsonl \
#   TEST_SHARDS=/data/phase2/test.jsonl \
#   ISO_FLOP_TRAINER_CMD="torchrun --nproc_per_node=8 train_lm.py" \
#   bash scripts/phase2_host_handoff.sh
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${SEED:-1337}"
FUZZ_COUNT="${FUZZ_COUNT:-10000}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${REPO_ROOT}/artifacts/phase2_handoff/${RUN_TAG}}"

# Optional Phase-2 corpus & GPU trainer hooks (must be supplied on production host)
TRAIN_SHARDS="${TRAIN_SHARDS:-}"
VAL_SHARDS="${VAL_SHARDS:-}"
TEST_SHARDS="${TEST_SHARDS:-}"
ISO_FLOP_TRAINER_CMD="${ISO_FLOP_TRAINER_CMD:-}"

mkdir -p "${ARTIFACT_DIR}"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

echo "============================================================================="
echo "StrataTok Phase-2 Host Handoff — Run Tag: ${RUN_TAG} (Seed: ${SEED})"
echo "Artifact Archive: ${ARTIFACT_DIR}"
echo "============================================================================="

# -----------------------------------------------------------------------------
# STEP 0: Toolchain Preflight & Phase-1 Reference Gate
# -----------------------------------------------------------------------------
echo ""
echo "[STEP 0/4] Verifying host toolchain and Phase-1 TypeScript reference gates..."
for tool in cargo rustc maturin python3 npx; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[ERROR] Missing required host tool: ${tool}" >&2
    echo "Install Rust (https://rustup.rs), maturin (pip install maturin), Python >= 3.10, and Node >= 20." >&2
    exit 1
  fi
done

(
  cd "${REPO_ROOT}"
  npx --yes tsx --test src/tokenizer/tokenizer.test.ts
  npx --yes tsx eval/run_ablation.ts \
    --vocabs 2048,16384,65536,100000 \
    --seed "${SEED}" \
    --fuzz "${FUZZ_COUNT}" \
    --json > "${ARTIFACT_DIR}/phase1_ablation_snapshot.json"
)
echo "[PASS] Phase-1 TS reference unit tests, leakage gate, and 10k fuzzer verified."

# -----------------------------------------------------------------------------
# STEP 1: Rust Core Compilation & 10,016-Case Bit-Exact Parity (rtl3 & single)
# -----------------------------------------------------------------------------
echo ""
echo "[STEP 1/4] Compiling crates/stratatok-core and verifying 100% Rust <-> TS parity..."
(
  cd "${REPO_ROOT}"
  # 1a. Verify default RTL-3 numeric mode (runs cargo test --release + maturin develop + 10,016 diffs)
  python3 eval/verify_rust_parity.py \
    --count "${FUZZ_COUNT}" \
    --seed "${SEED}" \
    --number-mode rtl3 | tee "${ARTIFACT_DIR}/parity_rtl3.log"

  # 1b. Verify single-digit numeric mode (skip redundant rebuild)
  python3 eval/verify_rust_parity.py \
    --count "${FUZZ_COUNT}" \
    --seed "${SEED}" \
    --number-mode single \
    --skip-build | tee "${ARTIFACT_DIR}/parity_single.log"
)
echo "[PASS] 100.00% bit-exact Rust <-> TypeScript parity verified for BOTH rtl3 and single modes."

# -----------------------------------------------------------------------------
# STEP 2: Deterministic tokenizer.json Export & Cryptographic SHA-256 Archival
# -----------------------------------------------------------------------------
echo ""
echo "[STEP 2/4] Archiving deterministic Phase-1 tokenizer.json artifacts with SHA-256..."
for mode in rtl3 single; do
  MODE_DIR="${ARTIFACT_DIR}/tokenizer_${mode}"
  mkdir -p "${MODE_DIR}"
  (
    cd "${REPO_ROOT}"
    npx --yes tsx eval/export_parity_vectors.ts \
      --out "${MODE_DIR}" \
      --count 1000 \
      --seed "${SEED}" \
      --number-mode "${mode}" > "${MODE_DIR}/export_manifest.json"
  )
  # Remove bulk parity vectors from archive while preserving deterministic tokenizer.json + manifest
  rm -f "${MODE_DIR}/parity_vectors.jsonl"
  sha256_file "${MODE_DIR}/tokenizer.json" >> "${ARTIFACT_DIR}/SHA256SUMS.txt"
done
sha256_file "${ARTIFACT_DIR}/phase1_ablation_snapshot.json" >> "${ARTIFACT_DIR}/SHA256SUMS.txt"
echo "[PASS] Archived SHA-256 manifest at ${ARTIFACT_DIR}/SHA256SUMS.txt:"
cat "${ARTIFACT_DIR}/SHA256SUMS.txt"

# -----------------------------------------------------------------------------
# STEP 3: Phase-2 Production Vocabulary Sweep (V in {16384, 65536, 100096})
# -----------------------------------------------------------------------------
echo ""
echo "[STEP 3/4] Phase-2 Production Vocabulary Sweep (V in {16384, 65536, 100096}, 10B+ tokens)..."
if [[ -z "${TRAIN_SHARDS}" || -z "${VAL_SHARDS}" || -z "${TEST_SHARDS}" ]]; then
  echo "[SKIP] External 10B+ token JSONL shards not provided (TRAIN_SHARDS/VAL_SHARDS/TEST_SHARDS)."
  echo "       To execute the Phase-2 Rust scaling sweep on a production host, export:"
  echo "         TRAIN_SHARDS=/path/to/dedup_train.jsonl"
  echo "         VAL_SHARDS=/path/to/dedup_val.jsonl"
  echo "         TEST_SHARDS=/path/to/dedup_test.jsonl"
  echo "       and re-run this script. Planned commands per V in {16384, 65536, 100096}:"
  for V in 16384 65536 100096; do
    echo "         cargo run --release --manifest-path crates/stratatok-core/Cargo.toml -- \\"
    echo "           --train \"\$TRAIN_SHARDS\" --val \"\$VAL_SHARDS\" --test \"\$TEST_SHARDS\" \\"
    echo "           --vocab-size ${V} --seed ${SEED} --number-mode rtl3 \\"
    echo "           --min-s2-pmi 1.25 --max-superword-bytes 24 --no-cross-newline-s2 \\"
    echo "           --out \"${ARTIFACT_DIR}/phase2_stratatok_${V}.json\""
  done
else
  SWEEP_DIR="${ARTIFACT_DIR}/phase2_sweep"
  mkdir -p "${SWEEP_DIR}"
  for V in 16384 65536 100096; do
    echo "[RUN] Training Phase-2 StrataTok (V=${V}, mod 128 = $((V % 128))) on Rust core..."
    cargo run --release --manifest-path "${REPO_ROOT}/crates/stratatok-core/Cargo.toml" -- \
      --train "${TRAIN_SHARDS}" \
      --val "${VAL_SHARDS}" \
      --test "${TEST_SHARDS}" \
      --vocab-size "${V}" \
      --seed "${SEED}" \
      --number-mode rtl3 \
      --min-s2-pmi 1.25 \
      --max-superword-bytes 24 \
      --no-cross-newline-s2 \
      --out "${SWEEP_DIR}/stratatok_${V}.json"
    sha256_file "${SWEEP_DIR}/stratatok_${V}.json" >> "${ARTIFACT_DIR}/SHA256SUMS.txt"
  done
  echo "[PASS] Phase-2 scaling sweep artifacts archived and hashed."
fi

# -----------------------------------------------------------------------------
# STEP 4: Phase-2 ~150M & ~340M Iso-FLOP Small-Model Validation Launch
#         (Implements experiments/iso_flop.md Sections 2–5)
# -----------------------------------------------------------------------------
echo ""
echo "[STEP 4/4] Phase-2 Iso-FLOP Validation Runs (~150M Primary + ~340M Confirmation)..."
if [[ -z "${ISO_FLOP_TRAINER_CMD}" || -z "${TRAIN_SHARDS}" || -z "${TEST_SHARDS}" ]]; then
  echo "[SKIP] ISO_FLOP_TRAINER_CMD not set. When launching on a GPU cluster, set:"
  echo "         ISO_FLOP_TRAINER_CMD=\"torchrun --nproc_per_node=8 /path/to/train_lm.py\""
  echo "       to execute the controlled Iso-FLOP arms defined in experiments/iso_flop.md:"
  echo "         Scale 1 (~150M non-emb, d=768, L=16, H=12, S=2048, C=6.0e19 FLOPs, untied):"
  echo "           - VanillaBPE-100k   (V=100096, Matched Train Control)"
  echo "           - StrataTok-100k    (V=100096, S1+S2 Pruned, RTL-3)"
  echo "           - StrataTok-100k-S1 (V=100096, Stage-1 Only Ablation)"
  echo "           - StrataTok-100k-1d (V=100096, Single-Digit Ablation)"
  echo "           - StrataTok-65k     (V=65536,  Compact Embedding-Tax Arm)"
  echo "           - o200k_base        (V=200019, Unmatched Ref — exact 2Vd FLOP accounting)"
  echo "         Scale 2 (~340M non-emb, d=1024, L=24, H=16, S=4096, C=1.8e20 FLOPs, untied):"
  echo "           - VanillaBPE-100k vs. StrataTok-100k vs. o200k_base (Unmatched Ref)"
else
  # Scale 1: ~150M Non-Embedding Parameters (C1 = 6.0e19 FLOPs)
  for ARM in vanilla_bpe_100k stratatok_100k stratatok_100k_s1 stratatok_100k_1d stratatok_65k o200k_base_unmatched_ref; do
    echo "[RUN] Scale-1 (~150M, 6.0e19 FLOPs) Iso-FLOP arm: ${ARM}"
    ${ISO_FLOP_TRAINER_CMD} \
      --arm "${ARM}" \
      --d-model 768 --n-layers 16 --n-heads 12 --kv-heads 4 --d-ff 2048 --seq-len 2048 \
      --untied-embeddings \
      --target-flops 6.0e19 \
      --train-data "${TRAIN_SHARDS}" \
      --eval-data "${TEST_SHARDS}" \
      --seed "${SEED}" \
      --eval-metrics bpb,arithmetic_4_6d,python_ast_fim,decode_bytes_per_sec \
      --out-dir "${ARTIFACT_DIR}/iso_flop_150m/${ARM}"
  done

  # Scale 2: ~340M Non-Embedding Parameters (C2 = 1.8e20 FLOPs)
  for ARM in vanilla_bpe_100k stratatok_100k o200k_base_unmatched_ref; do
    echo "[RUN] Scale-2 (~340M, 1.8e20 FLOPs) Iso-FLOP arm: ${ARM}"
    ${ISO_FLOP_TRAINER_CMD} \
      --arm "${ARM}" \
      --d-model 1024 --n-layers 24 --n-heads 16 --kv-heads 4 --d-ff 2816 --seq-len 4096 \
      --untied-embeddings \
      --target-flops 1.8e20 \
      --train-data "${TRAIN_SHARDS}" \
      --eval-data "${TEST_SHARDS}" \
      --seed "${SEED}" \
      --eval-metrics bpb,arithmetic_4_6d,python_ast_fim,decode_bytes_per_sec \
      --out-dir "${ARTIFACT_DIR}/iso_flop_340m/${ARM}"
  done
fi

echo ""
echo "============================================================================="
echo "StrataTok Phase-2 Host Handoff Complete. Artifacts: ${ARTIFACT_DIR}"
echo "============================================================================="
