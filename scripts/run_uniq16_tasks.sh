#!/usr/bin/env bash
# UniQ-DETR (G4-16, learned unknown weight w) on M-OWODB Tasks 2-4: scripts/run_uniq_tasks.sh with the Task-1 model
# outputs/g4_16/best.pth and configs/uniq16_t{t}_{train,ft}.yml (log w trained in both stages). The pseudo-unknown
# boxes of t{t}_train exclude the previous UniQ-DETR model's known detections (new files *_u16_k5.json); the t{t}_ft
# ones do not depend on it and are reused. Evaluation: learned w, and fixed w for reference.
#   GPU=0 nohup scripts/run_uniq16_tasks.sh > outputs/logs/run_uniq16_tasks.out 2>&1 &
#   TASKS="3 4" ...   resumes from a finished earlier task
cd /data1/AnoDet/owod
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
set -e
log() { echo "$(date '+%F %T') $*"; }
TEACHER="-c configs/e2_obj.yml -r outputs/e2_pilot_bn/last.pth"
for t in ${TASKS:-2 3 4}; do
  K=$((20 * t)); P=$((20 * (t - 1))); O=outputs/uniq16_t$t
  if [ $t -eq 2 ]; then PREV_CFG=configs/uniq_detr.yml; PREV=outputs/g4_16/best.pth
  else PREV_CFG=configs/uniq16_t$((t - 1))_ft.yml; PREV=outputs/uniq16_t$((t - 1))/ft/last.pth; fi
  mkdir -p $O
  log "task $t: pseudo-unknown boxes"
  [ -f data/pseudo_unk/t${t}_train_u16_k5.json ] || uv run python tools/make_pseudo_unk.py $TEACHER --num-known $K \
    --ann data/mowodb/t${t}_train.json --out-prefix data/pseudo_unk/t${t}_train_u16 --ks 5 \
    --exclude-config $PREV_CFG --exclude-ckpt $PREV --exclude-known $P > outputs/logs/pseudo_u16_t${t}_train.log 2>&1
  [ -f data/pseudo_unk/t${t}_ft_e2ep2_cons_k5.json ] || uv run python tools/make_pseudo_unk.py $TEACHER --num-known $K \
    --ann data/mowodb/t${t}_ft.json --out-prefix data/pseudo_unk/t${t}_ft_e2ep2_cons --ks 5 > outputs/logs/pseudo_t${t}_ft.log 2>&1
  log "task $t: grow the classifier $P -> $K"
  uv run python tools/expand_classes.py -c configs/uniq16_t${t}_train.yml -r $PREV --old-known $P -o $O/init.pth \
    > outputs/logs/expand_u16_t$t.log 2>&1
  log "task $t: stage 1 (t${t}_train)"
  uv run python tools/train.py -c configs/uniq16_t${t}_train.yml -t $O/init.pth >> outputs/logs/uniq16_t${t}_train.log 2>&1
  log "task $t: stage 2 (t${t}_ft)"
  uv run python tools/train.py -c configs/uniq16_t${t}_ft.yml -t $O/train/last.pth >> outputs/logs/uniq16_t${t}_ft.log 2>&1
  log "task $t: evaluation"
  uv run python tools/train.py -c configs/uniq16_t${t}_ft.yml --test-only -r $O/ft/last.pth > outputs/logs/eval_uniq16_t$t.log 2>&1
  uv run python tools/sweep_pp.py -c configs/uniq16_t${t}_ft.yml -r $O/ft/last.pth --out $O/sweep_w.json \
    --grid learned_unk_weight=1,0 unk_weight=8,12,16 > outputs/logs/sweep_uniq16_t$t.log 2>&1
  grep '\[OWOD\]' outputs/logs/eval_uniq16_t$t.log | head -2
done
log "all done"
