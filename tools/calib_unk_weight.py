"""Label-free unknown weight w (analysis/UNK_MISS_ANALYSIS.md 5.15): on KNOWN objects only, compare the unknown score
u(q) (as ranked, incl. area^a) with the known score p(c|q) of the same query; log w = median of log p - log u, so that
w * u is on the known-score scale. No unknown labels are used.

  uv run python tools/calib_unk_weight.py outputs/g4_8/best.pth [data/mowodb/t1_train.json]
"""
import sys, json, torch, torchvision
from collections import defaultdict
sys.path.insert(0, '.')
import owod.register
from src.core import YAMLConfig
ANN = sys.argv[2] if len(sys.argv) > 2 else None
vd = {'total_batch_size': 32, **({'shuffle': False, 'dataset': {'ann_file': ANN, 'split': 'test'}} if ANN else {})}
cfg = YAMLConfig('configs/uniq_detr_g4_8.yml', val_dataloader=vd)
m = cfg.model; m.load_state_dict(torch.load(sys.argv[1], map_location='cpu')['ema']['module']); m = m.cuda().eval()
pp = cfg.postprocessor; K = 20; a = pp.unk_area_exp
gt = json.load(open(ANN or cfg.yaml_cfg['owod_eval']['gt_json']))
anns = defaultdict(list)
for x in gt['annotations']:
    if x['category_id'] < K and not x.get('difficult', 0): anns[x['image_id']].append(x)
dl = {'best': [], 'all': []}; n = 0
with torch.no_grad():
    for x, tg in cfg.val_dataloader:
        out = m(x.cuda()); s = pp.scores(out).float()
        area = (out['pred_boxes'][..., 2] * out['pred_boxes'][..., 3]).float().clamp(min=1e-6)
        u = s[..., -1] * area ** a
        for j, t in enumerate(tg):
            A = anns[t['image_id'].item()]
            if not A: continue
            w_, h_ = t['orig_size'].tolist()
            B = torchvision.ops.box_convert(out['pred_boxes'][j].float(), 'cxcywh', 'xyxy') * torch.tensor([w_, h_, w_, h_], device='cuda')
            G = torch.tensor([[b['bbox'][0], b['bbox'][1], b['bbox'][0]+b['bbox'][2], b['bbox'][1]+b['bbox'][3]] for b in A], device='cuda')
            io = torchvision.ops.box_iou(G, B)
            for g, c in enumerate([b['category_id'] for b in A]):
                ok = io[g] >= 0.5
                if not ok.any(): continue
                pc = s[j, :, c]
                qb = torch.where(ok, pc, torch.full_like(pc, -1)).argmax()       # the query that detects it as its class
                dl['best'].append((pc[qb].clamp(min=1e-9).log() - u[j, qb].clamp(min=1e-9).log()).item())
                dl['all'].append((pc[ok].max().clamp(min=1e-9).log() - u[j][ok].max().clamp(min=1e-9).log()).item())
        n += len(tg)
        if ANN and n >= 5000: break
for k, v in dl.items():
    v = torch.tensor(v)
    print(f'{k:4s} known GT {len(v)}: w = exp(median) {v.median().exp():.2f}, exp(mean) {v.mean().exp():.2f}, '
          f'quartiles {v.quantile(0.25).exp():.2f} / {v.quantile(0.75).exp():.2f}')
