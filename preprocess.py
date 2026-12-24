"""상품 폴더 하나를 읽어 3D 단계가 받을 수 있는 입력으로 바꾼다.

사진: 회전 정보·투명 배경 처리, 배경 제거, 앞/뒤 분리와 배치, 화질·착용컷 검사
치수: 쇼핑몰 표를 그대로 읽어 부위 이름·표 방향·둘레/단면·인치를 통일하고 범위 검사
자신 없는 처리는 notes에 남기고, 쓸 수 없는 입력은 Reject로 돌려보낸다. 치수를 지어내지 않는다.
"""
import json, re
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

IMG = {".jpg", ".jpeg", ".png", ".webp"}
# 부위별 단면(평평하게 눕혀 잰 폭) 또는 길이로 있을 수 있는 범위(cm)
RANGE = dict(waist=(25, 65), hip=(35, 80), rise=(18, 45), thigh=(18, 50), hem=(10, 45), length=(60, 130))
NAMES = [("thigh", "허벅|thigh"), ("hip", "엉덩|힙|hip"), ("rise", "밑위|앞밑위|rise"), ("hem", "밑단|hem|leg ?opening"),
         ("waist", "허리|waist"), ("length", "총장|총 ?길이|기장|outseam|length")]
KID_RANGE = dict(waist=(18, 45), hip=(24, 65), rise=(14, 38), thigh=(13, 42), hem=(8, 40), length=(35, 105))
TOP = dict(length=(45, 90), shoulder=(33, 75), chest=(38, 85), sleeve=(45, 75), hem=(28, 85))
TOP_KID = dict(length=(30, 70), shoulder=(22, 58), chest=(28, 62), sleeve=(25, 60), hem=(20, 60))
TOP_NAMES = [("shoulder", "어깨|shoulder"), ("chest", "가슴|품|chest"), ("sleeve", "소매|sleeve"), ("hem", "밑단|hem"), ("length", "총장|총 ?길이|기장|length")]
TOP_KO = dict(length="총장", shoulder="어깨", chest="가슴", sleeve="소매", hem="밑단")
KO = dict(waist="허리", hip="엉덩이", rise="밑위", thigh="허벅지", hem="밑단", length="총장")
NEED = ("waist", "hip", "length")


class Reject(ValueError):
    """이 상품은 처리할 수 없다. 메시지는 사람이 고칠 수 있게 쓴다."""


# ---------- 치수 ----------
def part(text, names=NAMES):
    if re.search("안쪽|인심|inseam|뒤 ?밑위|back ?rise", text, re.I):      # 다른 부위로 잘못 읽히는 이름
        return None
    return next((k for k, p in names if re.search(p, text, re.I)), None)


def number(s):
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:cm|in|inch|인치|\")?\s*", s, re.I)
    return float(m[1]) if m else None


def read_sizes(text, kid=False):
    """붙여넣은 치수표 -> ({사이즈: {부위: cm}}, 메모). 가로/세로 방향 모두 읽는다."""
    rows = [[c.strip() for c in re.split(r"\t|,|\||\s{2,}", ln.strip().strip("|"))] for ln in text.splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) > 1 and not all(re.fullmatch(r":?-*:?", c) for c in r)]
    if not rows:
        raise Reject("치수표를 읽지 못함: 첫 줄에 부위 이름, 그 아래에 사이즈별 숫자를 넣어 주세요")
    if sum(part(c) is not None for c in rows[0][1:]) < 2:                  # 부위가 세로로 적힌 표
        w = max(map(len, rows)); rows = [list(c) for c in zip(*[r + [""] * (w - len(r)) for r in rows])]
    head = [part(c) for c in rows[0]]; raw = rows[0]; notes = []
    if sum(h is not None for h in head[1:]) < 2:
        raise Reject("치수표에서 허리·엉덩이·총장 같은 부위 이름을 찾지 못함")
    inch = bool(re.search(r"inch|인치|\bin\b", text, re.I)); sizes = {}
    for r in rows[1:]:
        name = re.sub(r"[^\w.]+", "-", r[0]).strip("-"); d = {}
        for i, k in enumerate(head[1:], 1):
            x = number(r[i]) if k and i < len(r) else None
            if x is None:
                continue
            x *= 2.54 if inch else 1
            if "둘레" in raw[i]:
                x /= 2
            d.setdefault(k, x)
        if name and d:
            if name in sizes:
                raise Reject(f"사이즈 이름이 겹침: {name}")
            sizes[name] = d
    if not sizes:
        raise Reject("치수표에 사이즈별 숫자가 없음")
    if inch:
        notes.append("인치를 cm로 바꿈")
    for k, (lo, hi) in (KID_RANGE if kid else RANGE).items():
        v = [d[k] for d in sizes.values() if k in d]
        if v and k not in ("rise", "length") and min(v) > hi and all(lo <= x / 2 <= hi for x in v):
            for d in sizes.values():
                if k in d:
                    d[k] /= 2
            notes.append(f"확인 필요: {KO[k]} 값이 단면으로는 너무 커서 둘레로 보고 절반으로 계산"); v = [x / 2 for x in v]
        if any(not lo <= x <= hi for x in v):
            raise Reject(f"{KO[k]} 값이 바지 범위({lo}~{hi}cm)를 벗어남: {', '.join(f'{x:g}' for x in v)}")
    for n, d in sizes.items():
        miss = [KO[k] for k in NEED if k not in d]
        if miss:
            raise Reject(f"{n} 사이즈에 {'·'.join(miss)} 실측이 없음: 핏을 판단할 수 없어 만들지 않음")
        if d["hip"] < d["waist"] * .9 or d.get("hem", 0) > d.get("thigh", 99) * 1.6:
            notes.append(f"확인 필요: {n} 사이즈의 부위별 비율이 이상함")
    est = [KO[k] for k in RANGE if any(k not in d for d in sizes.values())]
    if est:
        notes.append(f"{'·'.join(est)} 실측이 없어 사진 비율로 추정")
    return sizes, notes


def read_top_sizes(text, kid=False):
    """상의 치수표. 총장·어깨·가슴·소매는 반드시 있어야 하고, 밑단이 없으면 가슴의 0.76배로 추정해 기록한다."""
    rows = [[c.strip() for c in re.split(r"\t|,|\||\s{2,}", ln.strip().strip("|"))] for ln in text.splitlines() if ln.strip()]; rows = [r for r in rows if len(r) > 1 and not all(re.fullmatch(r":?-*:?", c) for c in r)]; P = lambda t: part(t, TOP_NAMES)
    if not rows: raise Reject("치수표를 읽지 못함")
    if sum(P(c) is not None for c in rows[0][1:]) < 2:
        w = max(map(len, rows)); rows = [list(c) for c in zip(*[r + [""] * (w - len(r)) for r in rows])]
    head = [P(c) for c in rows[0]]; sizes, notes, est = {}, [], False
    for r in rows[1:]:
        d = {k: number(r[i]) / (2 if "둘레" in rows[0][i] else 1) for i, k in enumerate(head) if i and k and i < len(r) and number(r[i]) is not None}; name = re.sub(r"[^\w.]+", "-", r[0]).strip("-")
        miss = [TOP_KO[k] for k in ("length", "shoulder", "chest", "sleeve") if k not in d]
        if miss: raise Reject(f"{name} 사이즈에 {'·'.join(miss)} 실측이 없음: 핏을 판단할 수 없어 만들지 않음")
        if "hem" not in d: d["hem"] = round(d["chest"] * .76, 1); est = True
        for k, (lo, hi) in (TOP_KID if kid else TOP).items():
            if not lo <= d[k] <= hi: raise Reject(f"{TOP_KO[k]} 값이 상의 범위({lo}~{hi}cm)를 벗어남: {d[k]:g}")
        sizes[name] = d
    if not sizes: raise Reject("치수표에 사이즈별 숫자가 없음")
    return sizes, ["밑단 실측이 없어 가슴 치수로 추정"] if est else notes


def read_fabric(info):
    """소재 문구 -> 시뮬레이션 원단. 신축성은 숫자로 적힌 경우만 인정한다."""
    text = f"{info.get('name', '')} {info.get('material', '')}"; f = info.get("fabric")
    if f:
        return f, []
    for f, p in (("denim", "데님|denim|청바지|진$|jean"), ("poly", "폴리|poly|레이온|rayon|나일론|nylon|울|wool"), ("cotton", "면|코튼|cotton|린넨|linen")):
        if re.search(p, text, re.I):
            return f, []
    return "cotton", ["확인 필요: 소재를 알 수 없어 면으로 계산"]


def read_cloth(info, fabric):
    """무게·두께·신축률 -> 웹캠에서 흔들리는 정도. 적힌 값만 쓰고, 없으면 소재별 기본값을 쓴다."""
    text = f"{info.get('name', '')} {info.get('material', '')} {info.get('note', '')}"; notes = []
    gsm = info.get("weight_gsm"); oz = re.search(r"(\d+(?:\.\d+)?)\s*(?:oz|온스)", text, re.I)
    if gsm is None and oz:
        gsm = float(oz[1]) * 33.906                       # 데님에 흔한 표기: 제곱야드당 온스
    st = info.get("max_stretch_pct"); out = {}
    if gsm is not None:
        if not 40 <= float(gsm) <= 900:
            raise Reject(f"원단 무게 {gsm:g}g/㎡가 옷감 범위(40~900)를 벗어남")
        thick = info.get("thickness_mm"); t = float(np.clip((float(gsm) - 100) / 400, 0, 1))
        if thick:                                         # 두꺼울수록 덜 펄럭임
            t = float(np.clip(.7 * t + .3 * np.clip((float(thick) - .2) / 1.3, 0, 1), 0, 1))
        out = dict(follow=round(.10 + .07 * t, 3), damp=round(.90 - .05 * t, 3), slack=round(.052 - .024 * t, 3), gsm=round(float(gsm)))
        notes.append(f"원단 무게 {gsm:.0f}g/㎡ 반영")
    if st:
        out["stretch"] = round(min(float(st), 60) / 100, 3); notes.append(f"신축률 {float(st):g}% 반영")
    return out, notes


# ---------- 사진 ----------
def load(path):
    im = ImageOps.exif_transpose(Image.open(path)); im.thumbnail((3000, 4000), Image.LANCZOS)
    alpha = None
    if "A" in im.getbands() or "transparency" in im.info:
        im = im.convert("RGBA"); alpha = np.asarray(im)[..., 3] > 128
        alpha = None if alpha.mean() > .98 else alpha
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return np.asarray(im.convert("RGB")), alpha


def foreground(rgb, alpha):
    """(옷 마스크, 배경색, 방법). 단색 배경은 색 차이로, 아니면 GrabCut으로 나눈다."""
    if alpha is not None:
        return alpha, None, "alpha"
    h, w = rgb.shape[:2]; b = max(3, min(h, w) // 100)
    side = [q.reshape(-1, 3).astype(int) for q in (rgb[b:2 * b], rgb[-2 * b:-b], rgb[:, b:2 * b], rgb[:, -2 * b:-b])]
    bg = np.median(np.vstack(side), 0); diff = np.abs(rgb.astype(int) - bg).max(2); side = [np.abs(q - bg).max(1) for q in side]
    flat = [q for q in side if (q < 14).mean() > .85]
    if len(flat) >= 3:                                    # 한 변은 캡처 테두리나 잘린 선이어도 봐준다
        edge = np.concatenate(flat)
        m = ndimage.binary_opening(diff > 28, iterations=2)
        if m.mean() > .08:
            return m, bg, "plain"
        t = max(5, np.percentile(edge, 90) + 3)          # 흰 배경의 흰 바지처럼 차이가 작은 경우
        return ndimage.binary_opening(ndimage.gaussian_filter(diff.astype(float), 1) > t, iterations=2), bg, "low"
    s = min(1, 700 / max(h, w)); sm = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = sm.shape[:2]; mk = np.zeros((H, W), np.uint8); cv2.setRNGSeed(0)
    cv2.grabCut(sm[..., ::-1].copy(), mk, (int(.04 * W), int(.02 * H), int(.92 * W), int(.96 * H)), np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    m = (mk == 1) | (mk == 3); r = max(3, W // 25)
    # GrabCut이 남긴 테두리 배경: 확실한 안쪽/바깥쪽 색 분포를 비교해 다시 가른다
    core, far = ndimage.binary_erosion(m, iterations=r), ~ndimage.binary_dilation(m, iterations=2)
    if core.any() and far.any():
        q = (sm // 16).astype(int); hist = []
        for z in (core, far):
            c = np.zeros((16,) * 3); np.add.at(c, tuple(q[z].T), 1); hist.append(ndimage.gaussian_filter(c / z.sum(), 1))
        like = [ndimage.gaussian_filter(c[tuple(np.moveaxis(q, 2, 0))], 1) for c in hist]
        m &= core | (like[0] > like[1])
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > .5
    return ndimage.binary_opening(m, iterations=2), None, "grabcut"


def pieces(rgb, alpha):
    m, bg, how = foreground(rgb, alpha); lab, n = ndimage.label(m)
    if not n:
        raise Reject("사진에서 옷을 찾지 못함")
    size = ndimage.sum(m, lab, range(1, n + 1)); big = [i for i in np.argsort(-size) if size[i] > .4 * size.max()]
    box = ndimage.find_objects(lab)
    return [dict(img=rgb[box[i]], mask=ndimage.binary_fill_holes(lab[box[i]] == i + 1) if how == "low" else lab[box[i]] == i + 1, y=box[i][0], x=box[i][1]) for i in big], bg, how


def skin_ratio(p):
    c = cv2.cvtColor(p["img"], cv2.COLOR_RGB2YCrCb)[p["mask"]].astype(int)
    return ((c[:, 0] > 70) & (c[:, 1] > 137) & (c[:, 1] < 175) & (c[:, 2] > 85) & (c[:, 2] < 126)).mean()


def prepare_photo(files, out, top=False):
    """사진 1장(앞, 또는 앞+뒤가 한 장) 또는 front/back 두 장 -> 위=앞, 아래=뒤 한 장."""
    notes, got = [], []
    for f in files:
        rgb, alpha = load(f); ps, bg, how = pieces(rgb, alpha)
        if len(ps) > 2 or (len(files) > 1 and len(ps) > 1):
            raise Reject(f"{f.name}: 옷이 {len(ps)}벌로 보임. 한 벌만 나온 사진이 필요함")
        if how == "grabcut":
            notes.append("확인 필요: 배경이 단색이 아니라 자동으로 분리함")
        if how == "low":
            notes.append("확인 필요: 옷과 배경 색이 비슷함")
        if len(ps) == 2:                                  # 위아래로 붙었으면 위가 앞, 좌우로 붙었으면 왼쪽이 앞
            side = min(ps[0]["y"].stop, ps[1]["y"].stop) - max(ps[0]["y"].start, ps[1]["y"].start) > .5 * ps[0]["img"].shape[0]
            ps.sort(key=lambda p: p["x"].start if side else p["y"].start)
        else:
            side = False
        got += [dict(p, how=how) for p in ps]; keep = len(files) == 1 and how == "plain" and not side
    for p in got:
        h, w = p["mask"].shape; s = skin_ratio(p); mid = p["mask"][int(.85 * h):int(.97 * h), int(.35 * w):int(.65 * w)]
        if not top and h < 1.15 * w and mid.all(1).mean() > .5:
            raise Reject("바지가 아님(다리 갈라짐 없음): 상의면 product.json의 category를 top으로 적어 주세요")
        if .05 < s < (.25 if top else .6):                    # 갈색·노란 니트는 옷 전체가 피부색 범위에 들어가므로 상의는 일부만 피부색일 때만 거른다
            raise Reject("모델 착용 사진으로 보임(피부색 감지): 옷만 펼쳐 놓은 상품 사진이 필요함")
        if h < 250:
            raise Reject(f"사진이 너무 작음: 옷 높이 {h}px (250px 이상 필요)")
        if h < 700:
            notes.append(f"확인 필요: 해상도가 낮아 질감이 흐릴 수 있음(옷 높이 {h}px)")
    if keep:                                              # 이미 알맞은 사진은 화소를 건드리지 않는다
        Image.fromarray(rgb).save(out)
        return list(dict.fromkeys(notes))
    # 옷 색과 가장 다른 단색 배경 위에 앞, 뒤 순서로 다시 놓는다
    med = np.median(np.vstack([p["img"][p["mask"]] for p in got]), 0)
    bg = max(((244, 244, 244), (12, 12, 12)), key=lambda c: np.abs(np.array(c) - med).max())
    H = max(p["img"].shape[0] for p in got); tiles = []
    for p in got:
        k = H / p["img"].shape[0]; sz = (max(1, round(p["img"].shape[1] * k)), H)
        im = p["img"].copy(); near = ndimage.distance_transform_edt(~ndimage.binary_erosion(p["mask"], iterations=2), return_distances=False, return_indices=True)
        im = im[near[0], near[1]]                         # 가장자리에 묻은 배경색 제거
        im = cv2.resize(im, sz, interpolation=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
        mk = cv2.resize(p["mask"].astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
        tiles.append(np.where(mk[..., None], im, np.array(bg, np.uint8)))
    pad = max(30, H // 20); W = max(t.shape[1] for t in tiles) + 2 * pad
    sheet = np.full((sum(t.shape[0] + pad for t in tiles) + pad, W, 3), bg, np.uint8); y = pad
    for t in tiles:
        x = (W - t.shape[1]) // 2; sheet[y:y + H, x:x + t.shape[1]] = t; y += H + pad
    Image.fromarray(sheet).save(out)
    return list(dict.fromkeys(notes))


def prepare(folder, out):
    """상품 폴더 -> dict(id, name, gender, sizes, fabric, stretch, image, notes)."""
    folder = Path(folder); j = folder / "product.json"
    if not j.exists():
        raise Reject("product.json이 없음")
    try:
        info = json.loads(j.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise Reject(f"product.json 형식 오류: {e}")
    g = str(info.get("gender", "")).lower(); g = {"여": "f", "여자": "f", "여성": "f", "남": "m", "남자": "m", "남성": "m", "공용": "fm", "남녀공용": "fm", "mf": "fm", "아동": "k", "유아": "k", "키즈": "k", "kids": "k"}.get(g, g)
    if g not in ("f", "m", "fm", "k"):
        raise Reject('gender는 "f", "m", "fm"(공용), "k"(아동) 중 하나여야 함')
    table = next((folder / n for n in ("size.txt", "size.csv", "size.tsv") if (folder / n).exists()), None)
    if table is None:
        raise Reject("치수표(size.txt)가 없음")
    top = info.get("category") == "top"
    if info.get("category") not in (None, "pants", "top"): raise Reject(f"아직 지원하지 않는 품목: {info['category']} (가능: pants, top)")
    sizes, notes = (read_top_sizes if top else read_sizes)(table.read_text(encoding="utf-8-sig"), g == "k")
    imgs = {p.stem.lower(): p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG}; close = imgs.pop("fabric", None)
    files = [imgs[k] for k in ("front", "back") if k in imgs] if "front" in imgs else list(imgs.values())
    if not files or ("front" not in imgs and len(files) > 1):
        raise Reject("사진 1장 또는 front.jpg/back.jpg가 필요함")
    fabric, n2 = read_fabric(info); cloth, n3 = read_cloth(info, fabric); n2 = n2 + n3; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    image = out / f"{folder.name}.png"; notes += n2 + prepare_photo(files, image, top)
    st = info.get("max_stretch_pct")
    return dict(id=folder.name, name=info.get("name") or folder.name, gender=g, sizes=sizes, fabric=fabric, cloth=cloth, stretch=st, kind="top" if top else "pants", closeup=str(close.resolve()) if close else None, closeup_cm=float(info.get("fabric_cm", 8)),
                material=info.get("material", ""), note=info.get("note", ""), image=str(image.resolve()), notes=notes)
