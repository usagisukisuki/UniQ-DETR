"""Size-aware pseudo-unknown selection on the V1 probe (analysis/UNK_MISS_ANALYSIS.md 5.8 / 5.11).

The flip-consistency top-k of tools/make_pseudo_unk.py keeps mostly large boxes (k=5: 64% large; recall small / medium /
large 2.5 / 10.8 / 38.4). This replays other selection rules offline on the candidates saved with --dump (no GPU):
  * cons                 top k by flip consistency (the current rule)
  * area=a               top k by cons x (box area / 96^2)^-a (a > 0 favours smaller boxes)
  * quota=s/m/l          per image up to s small, m medium, l large boxes, each bin by cons; unfilled slots go to the
                         best remaining candidates, so every rule keeps the same number of boxes
  * ... ,min=c           any rule, candidates with cons < c dropped first
  with --ss (selective-search boxes, tools/precompute_selective_search.py; 5.12):
  * ss=t                 only teacher candidates whose max IoU with a selective-search box is >= t, then by cons
  * ssmul=b              top k by cons x (max IoU with a selective-search box)^b (CAT-style combination)
  * ssonly               k random selective-search boxes with IoU < 0.5 to every known GT (no teacher)
Prints precision / recall overall and by unknown GT size (COCO bins on the box area in original pixels).

  uv run python tools/make_pseudo_unk.py -c configs/e2_obj.yml -r outputs/e2_pilot_bn/last.pth \
      --ann data/v1_probe/coco_train_probe3000.json --ks 100 --dump outputs/pseudo_probe/e2ep2_probe_k100.pt
  uv run python tools/probe_pseudo_select.py outputs/pseudo_probe/e2ep2_probe_k100.pt --k 5
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from tools.make_pseudo_unk import boxes_of, iou  # noqa: E402


def size(b):
    return torch.bucketize((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), torch.tensor([32. ** 2, 96. ** 2]))


def select(b, cons, k, rule, ss=None):
    """indices of the kept boxes (b sorted by cons); ss = the image's selective-search boxes."""
    opts = dict(p.split('=') for p in rule.split(',') if '=' in p)
    ok = torch.ones(len(b), dtype=torch.bool) if 'min' not in opts else cons >= float(opts['min'])
    if 'ss' in opts or 'ssmul' in opts:
        sm = iou(b, ss).max(1).values if len(ss) and len(b) else torch.zeros(len(b))
        if 'ss' in opts:
            ok &= sm >= float(opts['ss'])
        else:
            return (cons * sm ** float(opts['ssmul'])).argsort(descending=True)[:k]
    idx = ok.nonzero()[:, 0]
    b, cons = b[idx], cons[idx]
    if 'area' in opts:
        a = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).clamp(min=1.) / 96. ** 2
        return idx[(cons * a ** -float(opts['area'])).argsort(descending=True)[:k]]
    if 'quota' in opts:
        q = [int(x) for x in opts['quota'].split('/')]
        sz = size(b) if len(b) else torch.zeros(0, dtype=torch.long)
        keep = [i for z in range(3) for i in (sz == z).nonzero()[:q[z], 0].tolist()]
        rest = [i for i in range(len(b)) if i not in keep]
        return idx[sorted(keep + rest[:max(k - len(keep), 0)])][:k] if len(b) else idx
    return idx[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--ann', default='data/v1_probe/coco_train_probe3000.json')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--num-known', type=int, default=20)
    ap.add_argument('--ss', default=None, help='selective-search boxes {image_id: [[x1, y1, x2, y2], ...]}')
    ap.add_argument('--rules', nargs='+', default=[
        'cons', 'area=0.25', 'area=0.5', 'area=1', 'quota=1/2/2', 'quota=1/3/1', 'quota=2/2/1', 'quota=0/3/2',
        'quota=1/2/2,min=0.7', 'area=0.5,min=0.7'])
    args = ap.parse_args()
    res = torch.load(args.dump)
    gt = json.load(open(args.ann))
    K = args.num_known
    anns, known = defaultdict(list), defaultdict(list)
    for a in gt['annotations']:
        (anns if a['category_id'] >= K else known)[a['image_id']].append(a)
    ssb = {int(i): torch.tensor(v, dtype=torch.float32).reshape(-1, 4) for i, v in json.load(open(args.ss)).items()} \
        if args.ss else {}
    gen = torch.Generator().manual_seed(0)
    print(f'{args.dump} | k={args.k} | images {len(res)}')
    print(f'  {"rule":22s} {"box/img":>7s} {"prec":>5s} {"recall":>6s} | recall S / M / L    | boxes S / M / L | prec S / M / L')
    for rule in args.rules:
        n_sz, rec_sz, kept_sz, hit_sz = torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(3)
        for iid, (b, _, cons, _) in res.items():
            gu = boxes_of(anns[iid])
            if rule == 'ssonly':
                c = ssb[iid]
                gk = boxes_of(known[iid])
                c = c[iou(c, gk).max(1).values < 0.5] if len(gk) and len(c) else c
                sel = c[torch.randperm(len(c), generator=gen)[:args.k]]
            else:
                sel = b[select(b, cons, args.k, rule, ssb.get(iid))]
            if len(gu):
                n_sz += torch.bincount(size(gu), minlength=3)
            if len(sel):
                kept_sz += torch.bincount(size(sel), minlength=3)
            if len(gu) and len(sel):
                on = iou(sel, gu) >= 0.5
                rec_sz += torch.bincount(size(gu)[on.any(0)], minlength=3)
                hit_sz += torch.bincount(size(sel)[on.any(1)], minlength=3)
        pc = lambda x, y: 100 * x / max(float(y), 1.)
        print(f'  {rule:22s} {kept_sz.sum() / len(res):7.2f} {pc(hit_sz.sum(), kept_sz.sum()):5.1f} '
              f'{pc(rec_sz.sum(), n_sz.sum()):6.1f} | ' + ' / '.join(f'{pc(r, n):4.1f}' for r, n in zip(rec_sz, n_sz))
              + '  | ' + ' / '.join(f'{pc(c, kept_sz.sum()):2.0f}%' for c in kept_sz)
              + ' | ' + ' / '.join(f'{pc(h, c):4.1f}' for h, c in zip(hit_sz, kept_sz)), flush=True)


if __name__ == '__main__':
    main()
