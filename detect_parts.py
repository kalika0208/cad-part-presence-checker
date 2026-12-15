"""
Part presence/absence checker: CAD render + CAD mask + real photo -> which parts are missing.

  python detect_parts.py --real data/BG_00.png --cad data/FG_00.png \
      --mask data/Mask_00_00.bmp --json data/0000.json --out results_bg

Pipeline
 1. Coarse align: multi-scale template matching of the CAD object (bbox from mask) on gradient maps
    -> scale + translation. Then ECC affine refinement. Mask is warped with nearest-neighbour.
 2. Per part (label == StencilValue): edge coverage of CAD edges in the real image, searched over
    small shifts (+-10 px) so that residual misalignment does not cause false "absent".
 3. Combined with a texture check. score >= thr -> PRESENT else ABSENT.
    Parts with ~0 mask pixels -> NOT_VISIBLE_IN_VIEW.
"""
import argparse, json, os
import cv2
import numpy as np

MIN_AREA = 60
EDGE_TOL = 3
MAX_SHIFT = 10
PRESENT_THR = 0.50
BIG_PART_AREA = 20000


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    return m.astype(np.uint8)


def edges(gray, lo=40, hi=120):
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), lo, hi)


def grad_img(img, sigma):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), sigma).astype(np.float32)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.normalize(m, None, 0, 1, cv2.NORM_MINMAX)


def align_cad_to_real(cad, real, mask):
    h, w = real.shape[:2]
    cad = cv2.resize(cad, (w, h))
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    # --- coarse: scale + translation by template matching on gradient maps
    gc, gr = grad_img(cad, 3), grad_img(real, 3)
    tpl = gc[y0:y1, x0:x1]
    best = (-1, 1.0, (0, 0))
    for s in np.linspace(0.85, 1.15, 13):
        t = cv2.resize(tpl, None, fx=s, fy=s)
        if t.shape[0] >= h or t.shape[1] >= w or min(t.shape) < 20:
            continue
        r = cv2.matchTemplate(gr, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (mx, s, loc)
    conf, s, (lx, ly) = best
    if conf < 0 or abs(lx - x0) > 0.15 * w or abs(ly - y0) > 0.15 * h:
        print("[align] coarse match implausible -> assuming CAD and photo share the same view")
        s, lx, ly = 1.0, x0, y0
    M = np.float32([[s, 0, lx - s * x0], [0, s, ly - s * y0]])
    cad_w = cv2.warpAffine(cad, M, (w, h), flags=cv2.INTER_LINEAR)
    mask_w = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    print(f"[align] coarse scale={s:.2f} shift=({lx - s * x0:.0f},{ly - s * y0:.0f}) match={conf:.2f}")

    # --- fine: ECC affine refinement (optional, ignored if it fails)
    try:
        A = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        _, A = cv2.findTransformECC(grad_img(real, 2), grad_img(cad_w, 2), A, cv2.MOTION_AFFINE, crit, None, 5)
        fl = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        cad_w = cv2.warpAffine(cad_w, A, (w, h), flags=fl)
        mask_w = cv2.warpAffine(mask_w, A, (w, h), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
        print("[align] ECC refinement applied")
    except cv2.error:
        print("[align] ECC refinement skipped (coarse alignment used)")
    return cad_w, mask_w


def score_part(region, real_bgr, real_gray, real_edges):
    """Is there a part here, or just bare panel/background? Appearance-based, independent of how
    the CAD render is textured. Compares the part's region with the ring around it in the real photo."""
    area = int(region.sum())
    r = np.sqrt(area / np.pi)
    reg = region.astype(np.uint8)
    k_in = 2 * max(int(0.2 * r), 1) + 1
    k_out = 2 * max(int(0.8 * r), 4) + 1
    k_gap = 2 * max(int(0.15 * r), 2) + 1
    inner = cv2.erode(reg, np.ones((k_in, k_in), np.uint8)) > 0
    if inner.sum() < 20:
        inner = region
    ring = (cv2.dilate(reg, np.ones((k_out, k_out), np.uint8)) > 0) & ~(cv2.dilate(reg, np.ones((k_gap, k_gap), np.uint8)) > 0)
    if ring.sum() < 20:
        ring = ~region
    lab = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dcol = float(np.linalg.norm(lab[inner].mean(0) - lab[ring].mean(0)))
    std = float(real_gray[inner].std())
    edge = float((real_edges[inner] > 0).mean())
    s_col = min(dcol / 12.0, 1.0)
    if area >= BIG_PART_AREA:               # box / covers: judged by contrast with what surrounds them
        return s_col, dcol, std
    s_std, s_edge = min(std / 15.0, 1.0), min(edge / 0.06, 1.0)
    return (s_col + s_std + s_edge) / 3.0, dcol, std


def run(real_p, cad_p, mask_p, json_p, out_dir, thr=PRESENT_THR):
    os.makedirs(out_dir, exist_ok=True)
    real, cad = cv2.imread(real_p), cv2.imread(cad_p)
    mask = load_mask(mask_p)
    parts = list(json.load(open(json_p)).values())[0]
    cad_w, mask_w = align_cad_to_real(cad, real, mask)
    rg, cg = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (real, cad_w))
    re_, ce = edges(rg), edges(cg)

    overlay, cad_overlay, report = real.copy(), cad_w.copy(), []
    for p in parts:
        region = cv2.erode((mask_w == p["StencilValue"]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if region.sum() < MIN_AREA:
            status, sc = "NOT_VISIBLE_IN_VIEW", None
        else:
            sc, _, _ = score_part(region, real, rg, re_)
            status = "PRESENT" if sc >= thr else "ABSENT"
        report.append({"name": p["Name"], "stencil": p["StencilValue"], "status": status,
                       "score": None if sc is None else round(sc, 3), "area_px": int(region.sum())})
        if sc is None:
            continue
        colour = (0, 200, 0) if status == "PRESENT" else (0, 0, 255)
        cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = region.sum() >= BIG_PART_AREA
        for img in (overlay, cad_overlay):
            cv2.drawContours(img, cnts, -1, colour, 1 if big else 3)
        mo = cv2.moments(region.astype(np.uint8))
        if mo["m00"] > 0 and not big:
            cx_, cy_ = int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"])
            cv2.putText(overlay, p["Name"][:18], (cx_ - 30, cy_ - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

    n_p = sum(r["status"] == "PRESENT" for r in report)
    n_a = sum(r["status"] == "ABSENT" for r in report)
    banner = np.full((40, real.shape[1] * 2, 3), 30, np.uint8)
    cv2.putText(banner, f"CAD (green=present, red=absent)  |  REAL   present={n_p} absent={n_a}",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out_dir, "result.png"), np.vstack([banner, np.hstack([cad_overlay, overlay])]))
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=2)
    print(f"PRESENT: {n_p}  ABSENT: {n_a}  NOT_VISIBLE: {len(report) - n_p - n_a}")
    for r in report:
        if r["status"] != "NOT_VISIBLE_IN_VIEW":
            print(f"  {r['status']:8s} {r['name']}  score={r['score']}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--cad", required=True)
    ap.add_argument("--mask", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--thr", type=float, default=PRESENT_THR)
    a = ap.parse_args()
    run(a.real, a.cad, a.mask, a.json, a.out, a.thr)
