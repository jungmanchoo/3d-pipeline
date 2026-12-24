"""지연 측정 기록을 SQLite 파일(lag.db) 하나에 모은다. 화면이 측정을 끝낼 때마다 studio.py 를 거쳐 저장한다.

  python3 lag.py            최근 기록을 표로 본다
  python3 lag.py --csv      전부 CSV 로 낸다
"""
import sqlite3, sys, json, math; from datetime import datetime; from pathlib import Path
DB = Path(__file__).resolve().parent / "lag.db"
NUM = dict(fps="화면 속도(장/초)", broken_pct="34ms 넘게 걸린 장면(%)", cloth_ms="옷 계산 한 번(ms)", late_ms="옷이 몸보다 늦은 시간(ms)", e2e_ms="촬영에서 화면까지(ms)", e2e_p95_ms="촬영에서 화면까지, 느린 5%(ms)", camera_ms="카메라 도착(ms)", pose_ms="자세 인식(ms)", pose_hz="자세를 읽은 횟수(번/초)", hand_pct="손을 알아본 비율(%)", hand_ms="손 인식(ms)", err_cm="옷이 관절에서 벗어난 거리(cm)", elbow_cm="팔꿈치(cm)", knee_cm="무릎(cm)", ankle_cm="발목(cm)", shake_cm="옷 떨림(cm)", lbs_ms="뼈대 연결(ms)", pbd_ms="옷 흔들림(ms)", draw_ms="그리기 명령(ms)")
TXT = ("mode", "motion", "version", "top", "pants")


def db(path=None):
    c = sqlite3.connect(path or DB, timeout=5); c.row_factory = sqlite3.Row
    c.execute(f"""CREATE TABLE IF NOT EXISTS lag(id INTEGER PRIMARY KEY, run TEXT NOT NULL, at TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('avatar','webcam')), motion TEXT NOT NULL, version TEXT NOT NULL, top TEXT, pants TEXT, {", ".join(k + " REAL" for k in NUM)}, UNIQUE(run, motion))""")
    return c


def save(d, path=None):
    """d: {run, mode, version, top, pants, rows:[{motion, fps, ...}]}. 같은 run 을 다시 보내도 한 번만 저장된다"""
    if d.get("mode") not in ("avatar", "webcam") or not isinstance(d.get("rows"), list) or not 0 < len(d["rows"]) <= 30 or not d.get("run"): raise ValueError("측정 형식이 다르다")
    s = lambda v, n=40: str(v)[:n] if v not in (None, "") else None
    now = datetime.now().isoformat(" ", "seconds"); rows = []
    for r in d["rows"]:
        v = [r.get(k) for k in NUM]; rows.append([s(d["run"]), now, d["mode"], s(r.get("motion")) or "-", s(d.get("version")) or "-", s(d.get("top")), s(d.get("pants")), *[float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None for x in v]])
    c = db(path)
    try:
        with c: n = c.executemany(f"INSERT OR IGNORE INTO lag(run,at,mode,motion,version,top,pants,{','.join(NUM)}) VALUES({','.join('?' * (7 + len(NUM)))})", rows).rowcount
        return n
    finally: c.close()


def summary(path=None):
    """버전·동작마다 몇 번 쟀고 평균이 얼마인지. last: 방식마다 마지막 측정"""
    c = db(path)
    try:
        avg = [dict(r) for r in c.execute(f"SELECT mode,version,motion,COUNT(*) n,MIN(id) first,{','.join(f'AVG({k}) {k}' for k in NUM)} FROM lag GROUP BY mode,version,motion ORDER BY first")]
        last = {m: [dict(r) for r in c.execute("SELECT * FROM lag WHERE run=(SELECT run FROM lag WHERE mode=? ORDER BY id DESC LIMIT 1) ORDER BY id", (m,))] for m in ("avatar", "webcam")}
        return dict(avg=avg, last=last)
    finally: c.close()


if __name__ == "__main__":
    c = db(); R = c.execute("SELECT * FROM lag ORDER BY id" + ("" if "--csv" in sys.argv else " DESC LIMIT 30")).fetchall()
    if "--csv" in sys.argv:
        import csv; w = csv.writer(sys.stdout); w.writerow(R[0].keys() if R else []); w.writerows(tuple(r) for r in R)
    else:
        for r in R: print(r["at"], r["mode"], r["version"], r["motion"], " ".join(f"{k}={r[k]:.1f}" for k in NUM if r[k] is not None))
