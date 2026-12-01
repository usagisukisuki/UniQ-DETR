"""Objects found in the top-100 vs the unknown weight w (analysis/UNK_MISS_ANALYSIS.md 5.14): known GT found by an entry of
its class, unknown GT (category >= 20) by an unknown entry, IoU >= 0.5, each image once.

  uv run python tools/hits_vs_w.py outputs/g4_8/best.pth [ann.json, default: the test set]
"""
import sys, json, torch, torchvision
from collections import defaultdict
sys.path.insert(0, '.')
import owod.register
from src.core import YAMLConfig
from owod.zoo.ow_postprocessor import OWPostProcessor
ws = [4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48]
ANN = sys.argv[2] if len(sys.argv) > 2 else None
cfg = YAMLConfig('configs/uniq_detr_g4_8.yml', val_dataloader={'total_batch_size': 32, **({'shuffle': False, 'dataset': {'ann_file': ANN, 'split': 'test'}} if ANN else {})})
m = cfg.model; m.load_state_dict(torch.load(sys.argv[1], map_location='cpu')['ema']['module']); m = m.cuda().eval()
base = dict(cfg.yaml_cfg['OWPostProcessor']); K = 20
pps = {w: OWPostProcessor(num_classes=cfg.yaml_cfg['num_classes'], **{**base, 'unk_weight': w}) for w in ws}
gt = json.load(open(ANN or cfg.yaml_cfg['owod_eval']['gt_json']))
anns = defaultdict(list)
for a in gt['annotations']:
    if not a.get('difficult', 0): anns[a['image_id']].append(a)
name = {i['id']: i.get('owod_name', i['id']) for i in gt['images']}
hk = defaultdict(float); hu = defaultdict(float); nk = nu = 0; seen = set()
with torch.no_grad():
    for x, tg in cfg.val_dataloader:
        out = m(x.cuda()); sizes = torch.stack([t['orig_size'] for t in tg]).cuda()
        rs = {w: pp(out, sizes) for w, pp in pps.items()}
        for j, t in enumerate(tg):
            iid = t['image_id'].item()
            if name[iid] in seen: continue
            seen.add(name[iid]); A = anns[iid]
            if not A: continue
            G = torch.tensor([[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]] for a in A]).cuda()
            gl = torch.tensor([min(a['category_id'], K) for a in A]).cuda()
            nk += int((gl < K).sum()); nu += int((gl == K).sum())
            for w in ws:
                r = rs[w][j]; io = torchvision.ops.box_iou(G, r['boxes'].float())
                hit = ((io >= 0.5) & (gl[:, None] == r['labels'][None])).any(1)
                hk[w] += float(hit[gl < K].sum()); hu[w] += float(hit[gl == K].sum())
print(f'known GT {nk}, unknown GT {nu}')
for w in ws:
    print(f'w {w:3d}  known found {hk[w]:7.0f} ({100*hk[w]/nk:5.2f}%)  unknown found {hu[w]:6.0f} ({100*hu[w]/nu:5.2f}%)  total {hk[w]+hu[w]:7.0f}')
