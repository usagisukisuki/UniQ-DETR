"""Upper bound of a per-image unknown weight w (analysis/UNK_MISS_ANALYSIS.md 5.13).

w (OWPostProcessor.unk_weight) sets how many of the 100 output slots go to 'unknown'; it is one value for the whole
test set. An oracle picks w per image from the number of unknown GT in it (which a learned head would have to predict):
  fixed w            the usual curve
  bin lo/hi          w = lo on images with no unknown GT, hi on the others
  tri lo/mid/hi      w = lo with 0 unknown GT, mid with 1-2, hi with >= 3
Every policy is scored on the whole test set (Known AP50 / U-Recall / WI / A-OSE); compare the policies at equal Known.

  uv run python tools/oracle_unk_weight.py -c configs/uniq_detr_g4_8.yml -r outputs/g4_8/best.pth
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

import owod.register  # noqa: F401,E402
from owod.eval.owod_eval import OWODEvaluator  # noqa: E402
from owod.zoo.ow_postprocessor import OWPostProcessor  # noqa: E402
from src.core import YAMLConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('-r', '--resume', required=True)
    ap.add_argument('--ws', type=float, nargs='+', default=[2, 4, 6, 8, 12, 16, 24, 48, 100])
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cfg = YAMLConfig(args.config, val_dataloader={'total_batch_size': args.bs})
    model = cfg.model
    model.load_state_dict(torch.load(args.resume, map_location='cpu')['ema']['module'])
    model = model.cuda().eval()
    base = dict(cfg.yaml_cfg['OWPostProcessor'])
    K = cfg.yaml_cfg['owod_eval']['num_known']
    pps = {w: OWPostProcessor(num_classes=cfg.yaml_cfg['num_classes'], **{**base, 'unk_weight': w}) for w in args.ws}
    gt = json.load(open(cfg.yaml_cfg['owod_eval']['gt_json']))
    n_unk = Counter(a['image_id'] for a in gt['annotations'] if a['category_id'] >= K and not a.get('difficult', 0))

    res = {w: {} for w in args.ws}
    with torch.no_grad():
        for x, tg in tqdm(cfg.val_dataloader, desc='test'):
            out = model(x.cuda())
            sizes = torch.stack([t['orig_size'] for t in tg]).cuda()
            ids = [t['image_id'].item() for t in tg]
            for w, pp in pps.items():
                for i, r in zip(ids, pp(out, sizes)):
                    res[w][i] = {k: v.cpu() for k, v in r.items() if torch.is_tensor(v)}

    ids = list(res[args.ws[0]])
    frac = sum(n_unk[i] > 0 for i in ids) / len(ids)
    print(f'{args.resume} | images {len(ids)} | with unknown GT {100 * frac:.1f}%')

    def score(name, w_of):
        ev = OWODEvaluator(gt, num_known=K, prev_known=cfg.yaml_cfg['owod_eval'].get('prev_known', 0))
        for i in ids:
            ev.update({i: res[w_of(i)][i]})
        ev.accumulate()
        st = ev.summarize(verbose=False)
        row = {'policy': name, **{k: st[k] for k in ('K_AP50', 'U_R50', 'WI', 'A_OSE', 'U_AP50')}}
        print(f"  {name:22s} Known {row['K_AP50']:5.2f}  U-Recall {row['U_R50']:5.2f}  WI {row['WI']:.4f}  "
              f"A-OSE {row['A_OSE']:6.0f}  U-AP {row['U_AP50']:.2f}", flush=True)
        return row

    rows = [score(f'fixed {w:g}', lambda i, w=w: w) for w in args.ws]
    for lo, hi in itertools.combinations(args.ws, 2):
        if lo <= 12 <= hi:
            rows.append(score(f'bin {lo:g}/{hi:g}', lambda i, lo=lo, hi=hi: hi if n_unk[i] else lo))
    for lo, mid, hi in itertools.product([4, 8], [12, 16], [24, 48]):
        if {lo, mid, hi} <= set(args.ws):
            rows.append(score(f'tri {lo:g}/{mid:g}/{hi:g}',
                              lambda i, lo=lo, mid=mid, hi=hi: lo if not n_unk[i] else (mid if n_unk[i] <= 2 else hi)))
    if args.out:
        json.dump(rows, open(args.out, 'w'), indent=1)
        print('saved', args.out)


if __name__ == '__main__':
    main()
