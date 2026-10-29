#!/bin/bash
# 一次性导出 6 结构 × 3 seed 的 valid/test 轨迹（可断点续跑：已存在会跳过）。
set -u
cd /root/s4d
OUT=/root/autodl-tmp/exit_v3/traces
mkdir -p "$OUT"
for d in base packet compressed_packet android_pixel android_packet android_compressed_packet; do
  for run in /root/autodl-tmp/experiments/$d/s4d_classification/*; do
    [ -d "$run" ] || continue
    echo "=== $(date +%T) $d $(basename "$run")"
    ./.venv/bin/python scripts/dump_exit_traces.py "$run" \
      --splits valid test --out-root "$OUT" --batch-size 64 2>&1 | tail -5
  done
done
echo "ALL_DONE $(date +%T)"
