"""상품이 들어오고 바뀌는 상황을 실제 3D 생성까지 돌려 확인한다. 상품 사진 대신 그려 만든 바지를 쓴다.  실행: pytest -q"""
import json, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pipeline as P
from preprocess import Reject, read_sizes, read_fabric

HEAD = "사이즈\t허리단면\t엉덩이단면\t밑위\t허벅지단면\t밑단단면\t총장\n"
S, M, L = "S\t38\t51\t28.4\t32.4\t21.5\t104\n", "M\t40.5\t53.5\t29.2\t33.7\t22\t105.5\n", "L\t43\t56\t30\t35\t22.5\t107\n"


def pants(color=(40, 50, 80), bg=(240, 240, 240)):
    im = Image.new("RGB", (640, 1200), bg); d = ImageDraw.Draw(im)
    d.polygon([(190, 60), (450, 60), (500, 380), (530, 1140), (350, 1140), (322, 430), (318, 430), (290, 1140), (110, 1140), (140, 380)], fill=color)
    return im


@pytest.fixture
def shop(tmp_path):
    f = tmp_path / "products"; d = f / "a"; d.mkdir(parents=True); pants().save(d / "front.png")
    (d / "size.txt").write_text(HEAD + S + M); (d / "product.json").write_text(json.dumps(dict(name="A", gender="f", material="면 100%")))
    st = P.Store(tmp_path / "store"); cfg = [b for b in json.loads((ROOT / "config.json").read_text())["bodies"] if b["id"] == "f"]
    bodies = [dict(P.body_glb(b), standard=True) for b in cfg]; log = []
    run = lambda: P.sync(st, f, bodies, 2, log.append)
    return d, st, bodies[0], run, log


def test_changes(shop):
    d, st, body, run, log = shop; act = lambda: st.product("a")["active"]; state = lambda: st.product("a")["state"]
    r = run(); assert (r["built"], act(), state()) == (2, 1, "active")
    assert run()["skipped"] == 1                                               # 그대로면 아무것도 안 함
    (d / "size.txt").write_text(HEAD + S + M + L); r = run()                   # 사이즈 추가 -> 그것만
    assert (r["built"], r["reused"], act()) == (1, 2, 2) and "사이즈 추가 L" in log[-2]
    (d / "size.txt").write_text(HEAD + S + M.replace("40.5", "41") + L); r = run()   # 치수 정정 -> 그 사이즈만
    assert (r["built"], act()) == (1, 3) and "허리 40.5→41.0" in log[-2]
    info = json.loads((d / "product.json").read_text()); info["name"] = "B"; (d / "product.json").write_text(json.dumps(info)); r = run()
    assert (r["built"], act()) == (0, 4) and P.get(st, "a", "M", body)["name"] == "B"      # 이름만 -> 3D 안 만듦
    good = (d / "size.txt").read_text(); (d / "size.txt").write_text(HEAD + "M\t400\t53\t29\t33\t22\t105\n"); run()
    assert (state(), act()) == ("failed", 4)                                   # 잘못된 값 -> 이전 버전 유지, 표시
    g = P.get(st, "a", "M", body); assert g["outdated"] and Path(g["glb"]).exists()
    (d / "size.txt").write_text(good); run(); assert (state(), act()) == ("active", 4)
    pants((120, 40, 40)).save(d / "front.png"); r = run(); assert (r["built"], act()) == (3, 5)     # 사진 교체 -> 전부
    pants().save(d / "front.png"); r = run(); assert (r["built"], r["reused"], act()) == (0, 3, 6)  # 원래 사진 -> 재사용
    pants((250, 250, 250), (232, 232, 232)).save(d / "front.png"); run()       # 자신 없는 입력 -> 사람이 승인해야 공개
    assert (state(), act()) == ("review", 6)
    d.rename(d.parent.parent / "gone"); run(); assert state() == "inactive"    # 판매 종료
    with pytest.raises(ValueError):
        P.get(st, "a", "M", body)
    (d.parent.parent / "gone").rename(d); r = run(); assert r["built"] == 0 and act() == 6 and state() == "review"   # 재판매


def test_one_bad_product_does_not_stop_others(shop):
    d, st, body, run, log = shop; b = d.parent / "b"; b.mkdir(); (b / "product.json").write_text("{")
    run(); assert st.product("a")["state"] == "active" and st.product("b")["state"] == "failed"


def test_exact_size(shop):
    d, st, body, run, log = shop; run(); g = P.get(st, "a", "M", body)
    assert g["cached"] and abs(g["fit"]["waist"]["garment"] - 81) < .11 and abs(g["fit"]["hip"]["garment"] - 107) < .11


def test_size_tables():
    a, _ = read_sizes(HEAD + S); assert a["S"] == dict(waist=38, hip=51, rise=28.4, thigh=32.4, hem=21.5, length=104)
    b, _ = read_sizes("부위,S\n허리둘레,76\n엉덩이 단면,51\n앞밑위,28.4\n뒷밑위,38\n허벅지,32.4\n밑단,21.5\n총장,104"); assert b == a      # 세로 표, 둘레, 뒷밑위 무시
    c, n = read_sizes("사이즈|허리|힙|총장\nS|76|102|104"); assert (c["S"]["waist"], c["S"]["hip"]) == (38, 51) and any("확인 필요" in x for x in n)
    e, _ = read_sizes("size(inch),waist,hip,length\nS,15,20,41"); assert abs(e["S"]["waist"] - 38.1) < .01
    for bad in ("", "안녕하세요", HEAD + "M\t40\t\t\t\t\t\n", HEAD + S + S):
        with pytest.raises(Reject):
            read_sizes(bad)


def test_fabric():
    assert read_fabric(dict(name="와이드 데님", material="면 100%"))[0] == "denim" and read_fabric(dict(material="폴리에스터 65"))[0] == "poly"
    assert read_fabric({})[1]
