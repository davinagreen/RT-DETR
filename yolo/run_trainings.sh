#!/usr/bin/env bash
set -euo pipefail

# Run model_training.py for yolo8n, yolo8s, yolo8m in parallel
# Each model writes output.log and error.log in its own `results/` directory
# Start a monitor for each training (every 10s). Parse 'Epoch X/Y' to estimate remaining time; fall back to elapsed time if not found

MODELS=(
  "yolo/yolo8n"
)

TRAIN_PIDS=()
MONITOR_PIDS=()

echo "Starting trainings for: ${MODELS[*]}"

start_training() {
  local mdir="$1"
  mkdir -p "$mdir/results"
  echo "Starting training in $mdir ..."
  (
    cd "$mdir"
  # Use python3; if you need a virtual environment, change to that interpreter or activate externally
    python3 model_training.py > results/output.log 2> results/error.log
  ) &
  TRAIN_PIDS+=("$!")
}

monitor_progress() {
  local mdir="$1"
  local pid="$2"
  local name
  name=$(basename "$mdir")
  local out="$mdir/results/output.log"
  local start_time
  start_time=$(date +%s)

  # Print status every 10s until the training process ends
  while kill -0 "$pid" 2>/dev/null; do
    sleep 10
    local now elapsed
    now=$(date +%s)
    elapsed=$((now - start_time))

  # Try to parse progress like "Epoch 3/100" or "epoch 3/100" from output.log
    local last_epoch_line
    last_epoch_line=$(tail -n 500 "$out" 2>/dev/null | grep -Ei 'epoch[: ]*[[:space:]]*[0-9]+[[:space:]]*/[[:space:]]*[0-9]+' | tail -n1 || true)

    if [ -n "$last_epoch_line" ]; then
  # Extract the numbers from "3/100"
      local frac
      frac=$(echo "$last_epoch_line" | grep -Eo '[0-9]+\s*/\s*[0-9]+' | tr -d ' ' || true)
      if [ -n "$frac" ]; then
        local cur total
        cur=$(echo "$frac" | awk -F'/' '{print $1}')
        total=$(echo "$frac" | awk -F'/' '{print $2}')
        if [ "$cur" -gt 0 ] 2>/dev/null; then
          local remain_seconds
          remain_seconds=$(( elapsed * (total - cur) / cur ))
          printf '[%s] elapsed %s, progress %d/%d, est remaining %s\n' "$name" "$(date -u -d @"$elapsed" +%H:%M:%S)" "$cur" "$total" "$(date -u -d @"$remain_seconds" +%H:%M:%S)"
          continue
        fi
      fi
    fi

  # Fallback: show elapsed time only
  printf '[%s] elapsed %s, progress unknown\n' "$name" "$(date -u -d @"$elapsed" +%H:%M:%S)"
  done

  # Training process ended, print total duration
  local end tot
  end=$(date +%s)
  tot=$((end - start_time))
  printf '[%s] finished, total time %s\n' "$name" "$(date -u -d @"$tot" +%H:%M:%S)"
}

# Start trainings
for m in "${MODELS[@]}"; do
  if [ -d "$m" ]; then
    start_training "$m"
  else
    echo "Warning: directory $m not found, skipping."
  fi
done

# Start monitors
for i in "${!TRAIN_PIDS[@]}"; do
  pid=${TRAIN_PIDS[$i]}
  mdir=${MODELS[$i]}
  # Start monitor only if training directory exists
  if [ -d "$mdir" ]; then
    monitor_progress "$mdir" "$pid" &
    MONITOR_PIDS+=("$!")
  fi
done

# Wait for all training processes to finish and collect status
FAIL=0
for pid in "${TRAIN_PIDS[@]}"; do
  if ! wait "$pid"; then
    echo "Process with PID $pid failed"
    FAIL=1
  fi
done

# Wait for all monitors to finish (they usually exit after their training process ends)
for mp in "${MONITOR_PIDS[@]}"; do
  wait "$mp" || true
done

if [ "$FAIL" -eq 0 ]; then
  echo "All trainings finished successfully. Check each results/ for output.log and error.log"
  exit 0
else
  echo "One or more trainings failed. Inspect results/*/error.log for details."
  exit 2
fi
