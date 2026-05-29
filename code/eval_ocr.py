"""Evaluate OCR prediction.json against XML ground truth."""
import argparse, json, os, sys
from collections import defaultdict, Counter
from pathlib import Path
import xml.etree.ElementTree as ET


def parse_xml(xml_path):
    xml_path = Path(xml_path)
    raw = xml_path.read_bytes()
    try:
        root = ET.fromstring(raw.decode("utf-16"))
    except (UnicodeDecodeError, ET.ParseError):
        try:
            root = ET.fromstring(raw.decode("utf-8"))
        except (UnicodeDecodeError, ET.ParseError) as e:
            print(f"  Warning: failed to parse {xml_path}: {e}")
            return xml_path.stem, []

    image_id = root.get("id", xml_path.stem)
    image_id = Path(image_id).stem
    items = []
    for char in root.iter("char"):
        pos = char.get("position", "")
        text = (char.text or "").strip()
        if not pos or not text:
            continue
        parts = pos.replace(";", ",").split(",")
        if len(parts) < 4:
            continue
        try:
            x1, y1, x2, y2 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        if w <= 0 or h <= 0:
            continue
        items.append({"bbox": [x, y, w, h], "text": text})
    return image_id, items


def load_ground_truth(gt_dir):
    xml_files = sorted(Path(gt_dir).rglob("*.xml"))
    print(f"Found {len(xml_files)} XML files")
    gt = {}
    for p in xml_files:
        img_id, items = parse_xml(p)
        if items:
            gt[img_id] = items
    print(f"Loaded GT: {len(gt)} images, {sum(len(v) for v in gt.values())} chars")
    return gt


def load_predictions(pred_path):
    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded predictions: {len(data)} images, {sum(len(v) for v in data.values())} chars")
    return data


def bbox_iou(box_a, box_b):
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b
    ix1, iy1 = max(xa, xb), max(ya, yb)
    ix2, iy2 = min(xa + wa, xb + wb), min(ya + ha, yb + hb)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    union = wa * ha + wb * hb - inter
    return inter / union if union > 0 else 0.0


def match_one_image(preds, gts, iou_thresh):
    det_matched = set()
    det_tp = 0
    for pbox, _ in preds:
        best_iou, best_gi = 0, -1
        for gi, (gbox, _) in enumerate(gts):
            if gi in det_matched:
                continue
            iou = bbox_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_thresh:
            det_tp += 1
            det_matched.add(best_gi)
    det_fp = len(preds) - det_tp
    det_fn = len(gts) - len(det_matched)

    e2e_matched = set()
    e2e_tp = 0
    confusion = []
    for pbox, ptext in preds:
        best_iou, best_gi = 0, -1
        for gi, (gbox, gtext) in enumerate(gts):
            if gi in e2e_matched:
                continue
            iou = bbox_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_thresh:
            gt_text = gts[best_gi][1]
            if ptext == gt_text:
                e2e_tp += 1
            else:
                confusion.append((gt_text, ptext))
            e2e_matched.add(best_gi)
    e2e_fp = len(preds) - e2e_tp
    e2e_fn = len(gts) - len(e2e_matched)
    return det_tp, det_fp, det_fn, e2e_tp, e2e_fp, e2e_fn, confusion


def evaluate(pred_path, gt_dir, iou_thresh=0.5, per_char=False, verbose=False):
    predictions = load_predictions(pred_path)
    ground_truth = load_ground_truth(gt_dir)
    all_ids = sorted(set(predictions) | set(ground_truth))

    det_tp = det_fp = det_fn = 0
    e2e_tp = e2e_fp = e2e_fn = 0
    all_confusion = []
    total_chars_gt = Counter()
    total_chars_pred = Counter()
    total_chars_correct = Counter()

    for img_id in all_ids:
        gts = [(it["bbox"], it["text"]) for it in ground_truth.get(img_id, [])]
        preds = [(it["bbox"], it["text"]) for it in predictions.get(img_id, [])]
        for _, t in gts:
            total_chars_gt[t] += 1
        for _, t in preds:
            total_chars_pred[t] += 1

        d_tp, d_fp, d_fn, e_tp, e_fp, e_fn, confusion = match_one_image(preds, gts, iou_thresh)
        det_tp += d_tp; det_fp += d_fp; det_fn += d_fn
        e2e_tp += e_tp; e2e_fp += e_fp; e2e_fn += e_fn
        all_confusion.extend(confusion)

        if per_char:
            e2e_matched = set()
            for pbox, ptext in preds:
                best_iou, best_gi = 0, -1
                for gi, (gbox, _) in enumerate(gts):
                    if gi in e2e_matched:
                        continue
                    iou = bbox_iou(pbox, gbox)
                    if best_iou >= iou_thresh and ptext == gts[best_gi][1]:
                        total_chars_correct[ptext] += 1
                        e2e_matched.add(best_gi)

        if verbose and (preds or gts):
            print(f"  {img_id}: det TP={d_tp} FP={d_fp} FN={d_fn}")

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f = 2 * p * r / (p + r) if p + r > 0 else 0.0
        return p, r, f

    det_p, det_r, det_f = prf(det_tp, det_fp, det_fn)
    e2e_p, e2e_r, e2e_f = prf(e2e_tp, e2e_fp, e2e_fn)

    print(f"\n{'='*65}")
    print(f"  OCR Evaluation Results  (IoU >= {iou_thresh})")
    print(f"{'='*65}")
    print(f"  Images: {len(all_ids)} ({len(ground_truth)} GT, {len(predictions)} pred)")
    print(f"  GT chars: {sum(len(ground_truth.get(i,[])) for i in all_ids)}")
    print(f"  Pred chars: {sum(len(predictions.get(i,[])) for i in all_ids)}")
    print()
    h = f"{'Metric':<22} {'TP':>6} {'FP':>6} {'FN':>6} {'Prec':>8} {'Rec':>8} {'F1':>8}"
    print(h); print("-" * len(h))
    print(f"{'Detection':<22} {det_tp:>6} {det_fp:>6} {det_fn:>6} {det_p:>8.4f} {det_r:>8.4f} {det_f:>8.4f}")
    print(f"{'End-to-end':<22} {e2e_tp:>6} {e2e_fp:>6} {e2e_fn:>6} {e2e_p:>8.4f} {e2e_r:>8.4f} {e2e_f:>8.4f}")
    print("-" * len(h))

    if per_char and total_chars_gt:
        print(f"\n  Per-Character Accuracy (top 30):")
        for char, count in total_chars_gt.most_common(30):
            acc = total_chars_correct.get(char, 0) / count
            print(f"  {char}: GT={count}, Acc={acc:.3f}")

    if all_confusion:
        print(f"\n  Top Confusions (GT -> Pred):")
        for (gt_text, pred_text), count in Counter(all_confusion).most_common(15):
            print(f"  {gt_text} -> {pred_text} ({count})")

    print(f"\n{'='*65}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCR predictions against XML ground truth")
    parser.add_argument("--pred", required=True, help="prediction.json")
    parser.add_argument("--gt", required=True, help="XML annotations directory")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--per-char", action="store_true", help="Per-character breakdown")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.pred):
        print(f"Error: {args.pred} not found"); sys.exit(1)
    if not os.path.isdir(args.gt):
        print(f"Error: {args.gt} not found"); sys.exit(1)

    evaluate(args.pred, args.gt, args.iou, args.per_char, args.verbose)


if __name__ == "__main__":
    main()
