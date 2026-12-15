"""
Part presence/absence checker: CAD render + CAD mask + real photo -> which parts are missing.

Usage:
  python detect_parts.py --real 0000_Real.jpeg --cad 0000_CAD.png \
      --mask 0000_Mask.png --json 0000_PartNamesToPixelMap.json --out results

Idea (classical CV, no training needed):
 1. Align the CAD render to the real photo (ECC on edge maps, homography).
 2. Warp the mask with the same transform (nearest neighbour keeps label ids intact).
 3. For every part in the JSON, take its mask region and ask:
    "do the CAD edges of this part also exist in the real photo?"
    (edge coverage score + local texture ratio). Missing bolt/nut -> flat panel -> low score.
 4. Parts with ~0 pixels in the mask are hidden in this view -> reported as NOT_VISIBLE.
"""
import argparse, json, os
import cv2
import numpy as np

MIN_AREA = 60          # px; smaller than this = part not visible in this view
EDGE_TOL = 4           # px tolerance when matching CAD edges to real edges
PRESENT_THR = 0.40     # combined score threshold (tune on the sample images)


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:                      # label may sit in any channel
        m = m[..., :3].max(axis=2)
    return m.astype(np.uint8)


def edges(gray, lo=40, hi=120):
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    return cv2.Canny(g, lo, hi)


def align_cad_to_real(cad_bgr, real_bgr, mask):
    """Estimate homography CAD->real with ECC on gradient magnitude. Falls back to identity."""
    h, w = real_bgr.shape[:2]
    cad = cv2.resize(cad_bgr, (w, h))
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    def grad(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (0, 0), 3).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 1, cv2.NORM_MINMAX)

    H = np.eye(3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
        _, H = cv2.findTransformECC(grad(real_bgr), grad(cad), H, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
    except cv2.error:
        print("[warn] ECC alignment failed, assuming CAD and real are already aligned")
    flags = cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP
    cad_w = cv2.warpPerspective(cad, H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    mask_w = cv2.warpPerspective(mask, H, (w, h), flags=flags)
    return cad_w, mask_w


def score_part(region, cad_edges, real_edges, real_gray, cad_gray):
    """Return (score, edge_cov, tex_ratio) for one part region (bool mask)."""
    ys, xs = np.where(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    reg = region[y0:y1, x0:x1]
    ce, re_ = cad_edges[y0:y1, x0:x1] > 0, real_edges[y0:y1, x0:x1] > 0
    ring = cv2.dilate(reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # include boundary edges
    ce &= ring
    if ce.sum() < 5:                      # part has almost no CAD edges (flat) -> use texture only
        edge_cov = 0.5
    else:
        real_d = cv2.dilate(re_.astype(np.uint8), np.ones((2 * EDGE_TOL + 1,) * 2, np.uint8)) > 0
        edge_cov = (ce & real_d).sum() / ce.sum()
    # texture: local std in real vs CAD (a bolt head has far more structure than a bare panel)
    rg = real_gray[y0:y1, x0:x1].astype(np.float32)[reg]
    cg = cad_gray[y0:y1, x0:x1].astype(np.float32)[reg]
    tex_ratio = float(np.clip((rg.std() + 1e-3) / (cg.std() + 1e-3), 0, 1.5) / 1.5)
    return 0.7 * edge_cov + 0.3 * tex_ratio, float(edge_cov), tex_ratio


def run(real_p, cad_p, mask_p, json_p, out_dir, thr=PRESENT_THR):
    os.makedirs(out_dir, exist_ok=True)
    real, cad = cv2.imread(real_p), cv2.imread(cad_p)
    mask = load_mask(mask_p)
    parts = list(json.load(open(json_p)).values())[0]

    cad_w, mask_w = align_cad_to_real(cad, real, mask)
    rg, cg = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (real, cad_w))
    re_, ce = edges(rg), edges(cg)

    overlay = real.copy()
    cad_overlay = cad_w.copy()
    report = []
    for p in parts:
        region = mask_w == p["StencilValue"]
        region = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if region.sum() < MIN_AREA:
            status, sc = "NOT_VISIBLE_IN_VIEW", None
        else:
            sc, ec, tr = score_part(region, ce, re_, rg, cg)
            status = "PRESENT" if sc >= thr else "ABSENT"
        report.append({"name": p["Name"], "stencil": p["StencilValue"], "status": status,
                       "score": None if sc is None else round(sc, 3), "area_px": int(region.sum())})
        if status == "NOT_VISIBLE_IN_VIEW":
            continue
        colour = (0, 200, 0) if status == "PRESENT" else (0, 0, 255)
        cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Big parts (box, covers) are drawn thin; small parts thick. ABSENT only drawn on real image.
        for img, draw in ((overlay, True), (cad_overlay, True)):
            if draw:
                cv2.drawContours(img, cnts, -1, colour, 3 if region.sum() < 20000 else 1)
        m = cv2.moments(region.astype(np.uint8))
        if m["m00"] > 0 and region.sum() < 20000:   # label only small parts to avoid clutter
            cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
            cv2.putText(overlay, p["Name"], (cx - 30, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

    n_p = sum(r["status"] == "PRESENT" for r in report)
    n_a = sum(r["status"] == "ABSENT" for r in report)
    banner = np.full((40, real.shape[1] * 2, 3), 30, np.uint8)
    cv2.putText(banner, f"CAD (green=present, red=absent)   |   REAL   present={n_p} absent={n_a}",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    combo = np.vstack([banner, np.hstack([cad_overlay, overlay])])
    cv2.imwrite(os.path.join(out_dir, "result.png"), combo)
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=2)
    print(f"PRESENT: {n_p}  ABSENT: {n_a}  NOT_VISIBLE: {len(report) - n_p - n_a}")
    for r in report:
        if r["status"] == "ABSENT":
            print("  missing ->", r["name"], r["score"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--cad", required=True)
    ap.add_argument("--mask", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--thr", type=float, default=PRESENT_THR)
    a = ap.parse_args()
    run(a.real, a.cad, a.mask, a.json, a.out, a.thr)
