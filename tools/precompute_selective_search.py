"""CAT input-driven pseudo-labelling: selective-search proposals for the training images, precomputed offline.

Parameters follow the CAT/SKDF snippet (third_party/baselines_src/SKDF/models/test_selective_search.py:27-60):
selective_search(img, scale=500, sigma=0.9, min_size=200); drop duplicate rects, regions with size < 2000 pixels and
boxes with aspect ratio > 2. Output: {image_id: [[x1, y1, x2, y2], ...]} in original-image pixels.

  uv run python tools/precompute_selective_search.py --ann data/mowodb/t1_train.json --out data/mowodb/t1_train_ss.json -j 30
  # finer variant for the pseudo-label probe (analysis/UNK_MISS_ANALYSIS.md 5.12): the CAT filters drop every small box
  uv run python tools/precompute_selective_search.py --ann data/v1_probe/coco_train_probe3000.json \
      --out outputs/pseudo_probe/probe3000_ss_fine.json --scale 100 --min-size 50 --min-area 64 --max-aspect 4
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import selectivesearch
from PIL import Image


def run(item):
    iid, path, (scale, min_size, min_area, max_aspect) = item
    img = np.asarray(Image.open(path).convert('RGB'))
    _, regions = selectivesearch.selective_search(img, scale=scale, sigma=0.9, min_size=min_size)
    seen, boxes = set(), []
    for r in regions:
        if r['rect'] in seen:
            continue
        seen.add(r['rect'])
        if r['size'] < min_area:
            continue
        x, y, w, h = r['rect']
        if w == 0 or h == 0 or w / h > max_aspect or h / w > max_aspect:
            continue
        boxes.append([x, y, x + w, y + h])
    return iid, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('-j', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--scale', type=float, default=500)
    ap.add_argument('--min-size', type=int, default=200)
    ap.add_argument('--min-area', type=int, default=2000, help='drop regions with fewer pixels')
    ap.add_argument('--max-aspect', type=float, default=2)
    args = ap.parse_args()
    imgs = json.load(open(args.ann))['images'][:args.limit]
    prm = (args.scale, args.min_size, args.min_area, args.max_aspect)
    out = {}
    with Pool(args.j) as pool:
        for n, (iid, boxes) in enumerate(pool.imap_unordered(run, [(i['id'], i['file_name'], prm) for i in imgs], chunksize=8)):
            out[str(iid)] = boxes
            if n % 1000 == 0:
                print(f'{n}/{len(imgs)}', flush=True)
    json.dump(out, open(args.out, 'w'))
    nb = [len(v) for v in out.values()]
    print(f'saved {args.out}: {len(out)} images, boxes/image mean {np.mean(nb):.1f} min {min(nb)} max {max(nb)}')


if __name__ == '__main__':
    main()
