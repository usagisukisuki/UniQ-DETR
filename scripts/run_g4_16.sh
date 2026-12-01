#!/usr/bin/env bash
# G4-16: G4-8 with a learned unknown weight w (analysis/UNK_MISS_ANALYSIS.md 5.15), 50 epochs on GPU0,
# then the sweep (learned w vs fixed w) and the unknown funnel (learned w) on the same GPU.
#   nohup scripts/run_g4_16.sh > outputs/logs/run_g4_16.out 2>&1 &
cd /data1/AnoDet/owod
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
echo "$(date '+%F %T') start"
uv run python tools/train.py -c configs/g4_16.yml >> outputs/logs/g4_16.log 2>&1
rc=$?
echo "$(date '+%F %T') trained (exit $rc)"
[ $rc -eq 0 ] || exit $rc
uv run python tools/sweep_pp.py -c configs/g4_16.yml -r outputs/g4_16/best.pth --full --floor 63.5 \
  --grid learned_unk_weight=1,0 unk_weight=1,8,12,16 --out outputs/g4_16/sweep_w.json 2>&1 | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" \
  > outputs/logs/sweep_w_g4_16.log
uv run python tools/diag_unk_funnel.py -c configs/g4_16.yml -r outputs/g4_16/best.pth 2>&1 \
  | tr '\r' '\n' | grep -v "it/s\]\|s/it\]" > outputs/logs/diag_unk_funnel_g4_16.log
echo "$(date '+%F %T') all done"
