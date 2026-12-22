"""Distribution of the objectness distance d2/D (final decoder layer) on the test set, and o = exp(-tau * d2/D).

Queries are grouped by their predicted box (IoU with the test GT, difficult boxes ignored):
  known      the best-overlapping query of each known GT (IoU >= 0.5)
  unknown    the best-overlapping query of each unknown GT (IoU >= 0.5)
  background queries with IoU < 0.3 to every GT (known and unknown)

  CUDA_VISIBLE_DEVICES=1 uv run python tools/plot_obj_dist.py -c configs/uniq_detr.yml -r outputs/g4_16/best.pth \
      --max-images 2000 --out analysis/figs/obj_dist
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from tqdm import tqdm  # noqa: E402

import owod.register  # noqa: F401,E402
from src.core import YAMLConfig  # noqa: E402


def collect(args):
    cfg = YAMLConfig(args.config, val_dataloader={'total_batch_size': 16})
    model = cfg.model
    model.load_state_dict(torch.load(args.resume, map_location='cpu')['ema']['module'])
    model = model.cuda().eval()
    K = cfg.yaml_cfg['owod_eval']['num_known']
    gt = json.load(open(cfg.yaml_cfg['owod_eval']['gt_json']))
    anns = defaultdict(list)
    for a in gt['annotations']:
        if not a.get('difficult', 0):
            anns[a['image_id']].append(a)
    name = {i['id']: i.get('owod_name', i['id']) for i in gt['images']}
    seen, groups = set(), {'known': [], 'unknown': [], 'background': []}
    with torch.no_grad():
        for x, tg in tqdm(cfg.val_dataloader, desc='d2'):
            out = model(x.cuda())
            r = out['pred_obj'].float() / out['obj_dim']                       # [B, Q] d2 / D
            for j, t in enumerate(tg):
                iid = t['image_id'].item()
                if name[iid] in seen:
                    continue
                seen.add(name[iid])
                w, h = t['orig_size'].tolist()
                sc = torch.tensor([w, h, w, h], device=r.device, dtype=torch.float32)
                pd = torchvision.ops.box_convert(out['pred_boxes'][j].float(), 'cxcywh', 'xyxy') * sc
                A = anns[iid]
                if not A:
                    groups['background'].append(r[j].cpu())
                    continue
                G = torch.tensor([[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]]
                                  for a in A], dtype=torch.float32, device=r.device)
                gunk = torch.tensor([a['category_id'] >= K for a in A], device=r.device)
                io = torchvision.ops.box_iou(G, pd)                                   # [G, Q]
                bv, bq = io.max(1)
                for key, m in (('known', ~gunk), ('unknown', gunk)):
                    sel = m & (bv >= 0.5)
                    groups[key].append(r[j, bq[sel]].cpu())
                groups['background'].append(r[j, io.max(0).values < 0.3].cpu())
            if args.max_images and len(seen) >= args.max_images:
                break
    return {k: torch.cat(v).numpy() for k, v in groups.items()}, len(seen)


def plot(d, n_img, out, tau):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if 'NotoSansCJK-Regular' in f:
            font_manager.fontManager.addfont(f)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name()
            break
    ink, ink2, grid = '#1f1f1f', '#6b6b6b', '#e6e6e6'
    style = {'known': ('既知物体の代表クエリ', '#257de0'), 'unknown': ('未知物体の代表クエリ', '#f47230'),
             'background': ('背景のクエリ（全 GT と IoU < 0.3）', '#8a8a8a')}
    plt.rcParams.update({'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2, 'ytick.color': ink2,
                         'text.color': ink, 'font.size': 10})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.35, 1]})
    xmax = 3.0
    bins = np.linspace(0, xmax, 121)
    floor = -np.log(0.9)
    for k in ('background', 'unknown', 'known'):
        lab, c = style[k]
        v = d[k]
        h, e = np.histogram(np.clip(v, 0, xmax), bins=bins, density=True)
        a1.stairs(h, e, color=c, linewidth=2, label=f'{lab}  n={len(v):,}  中央値 {np.median(v):.2f}')
        a1.stairs(h, e, color=c, fill=True, alpha=0.12)
    for xv, t in ((floor, f'損失の下限 −log 0.9 = {floor:.3f}'), (1.0, 'd²/D = 1（学習中のバッチの全クエリの平均）')):
        a1.axvline(xv, color=ink2, linestyle=(0, (3, 3)), linewidth=1)
        a1.text(xv + 0.03, a1.get_ylim()[1] * 0.97, t, color=ink2, fontsize=8.5, va='top')
    a1.set_xlim(0, xmax)
    a1.set_xlabel('d²/D（BN 後の二乗ノルム ÷ 256、最終層）')
    a1.set_ylabel('密度')
    a1.set_title(f'(a) d²/D の分布（テスト {n_img:,} 枚、G4-16）', loc='left', fontsize=11)
    a1.legend(frameon=False, fontsize=8.5, loc='upper right', bbox_to_anchor=(1, 0.88))

    xs = np.linspace(0, xmax, 300)
    for t, lw, al in ((1.0, 1.2, 0.5), (tau, 2.0, 1.0), (2.0, 1.2, 0.5)):
        a2.plot(xs, np.exp(-t * xs), color=ink if t == tau else ink2, linewidth=lw, alpha=al,
                linestyle='-' if t == tau else (0, (4, 3)))
        a2.text(1.25, np.exp(-t * 1.25) + 0.015, f'τ = {t:g}', color=ink if t == tau else ink2, fontsize=9)
    for k in ('known', 'unknown', 'background'):
        lab, c = style[k]
        m = float(np.median(d[k]))
        o = float(np.exp(-tau * m))
        a2.plot([m], [o], 'o', ms=9, color=c, markeredgecolor='white', markeredgewidth=2, zorder=5)
        a2.annotate(f'{lab.split("（")[0]}\nd²/D {m:.2f} → o {o:.2f}', (m, o), xytext=(12, 6),
                    textcoords='offset points', fontsize=8.5, color=ink)
    a2.set_xlim(0, xmax)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel('d²/D')
    a2.set_ylabel('o = exp(−τ · d²/D)')
    a2.set_title('(b) o への変換（点は各グループの中央値、τ = 1.3）', loc='left', fontsize=11)
    for a in (a1, a2):
        a.grid(True, color=grid, linewidth=0.8)
        a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('-r', '--resume', required=True)
    ap.add_argument('--max-images', type=int, default=None)
    ap.add_argument('--tau', type=float, default=1.3)
    ap.add_argument('--out', default='analysis/figs/obj_dist')
    ap.add_argument('--npz', default='outputs/g4_16/obj_dist.npz')
    ap.add_argument('--replot', action='store_true', help='redraw from --npz without running the model')
    args = ap.parse_args()
    if args.replot:
        z = np.load(args.npz)
        d, n = {k: z[k] for k in ('known', 'unknown', 'background')}, int(z['n_img'])
    else:
        d, n = collect(args)
        np.savez(args.npz, **d, n_img=n)
    for k, v in d.items():
        q = np.percentile(v, [10, 25, 50, 75, 90])
        print(f'{k:10s} n={len(v):8d}  d2/D p10/25/50/75/90 = ' + ' / '.join(f'{x:.3f}' for x in q)
              + f'  o(median) = {np.exp(-args.tau * q[2]):.3f}')
    plot(d, n, args.out, args.tau)


if __name__ == '__main__':
    main()
