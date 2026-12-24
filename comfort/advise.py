"""사이즈별 압력을 견줘 추천 사이즈와 이유 문장을 만든다. 추천은 허리로 고정되는 옷만 한다(윗옷은 덜 조이는 것을 고르면 늘 가장 큰 사이즈가 된다). 화면은 이 문장을 그대로 보여 주기만 하면 된다.
압력은 사이즈끼리 견주는 데만 쓴다. 규칙은 임시이고, 사람이 입어 본 결과로 바꿔야 한다.
"""
SMALL,DROP,SAME,LOOSE,ROOMY=-2.,3.,1.15,.35,8.     # 허리·가슴이 이만큼(cm) 작으면 못 입음 / 가장 작은 사이즈보다 이만큼(cm) 더 내려오면 뺌 / 이 배수 안쪽은 비슷함 / 가장 센 곳도 이보다 약하면(kPa) 모두 넉넉한 옷 / 가슴 여유가 모두 이보다 크면(cm) 넉넉한 옷
WHEN={"서기":"서 있을 때","걷기":"걸을 때","계단":"계단에서","앉기":"앉으면","뛰기":"뛸 때","팔 앞으로":"팔을 뻗으면"}
def josa(w,a,b): return w+(a if w and "가"<=w[-1]<="힣" and (ord(w[-1])-0xAC00)%28 else b)
def tight(s):
    """가장 조이는 곳 (kPa, 부위, 동작). 어깨는 옷 무게가 걸리는 곳이라, 아래팔은 소매통이 치수표에 없어 추정한 값이라 뺀다"""
    v=[(q["kPa"],p,n) for n,r in s["poses"].items() for p,q in r.items() if p not in ("어깨","아래팔") and q.get("use")]; return max(v) if v else (0,"","")
def slip(s): return s["poses"].get("서기",{}).get("허리",{}).get("slip_cm")
def times(k): return "훨씬" if k>=3 else f"약 {k:.1f}배".replace(".0","") if k>=1.3 else "조금"
def advise(sizes):
    """sizes: {사이즈: {"poses":…, "ease":cm 또는 없음}} 작은 사이즈부터"""
    T={z:tight(s) for z,s in sizes.items()}; S={z:slip(s) for z,s in sizes.items()}; E={z:s.get("ease") for z,s in sizes.items()}; order=list(sizes); lo=order[0]; belt=S[lo] is not None
    small=[z for z in order if E[z] is not None and E[z]<SMALL]; drop=[z for z in order if belt and S[z]-S[lo]>DROP]; ok=[z for z in order if z not in small and z not in drop]; plain=not belt and (max(t[0] for t in T.values())<LOOSE or all(E[z] is not None and E[z]>=ROOMY for z in order))
    best=None if not belt or not ok else min(ok,key=lambda z:T[z][0]); out={}
    for z in order:
        L=[]; e=E[z]; part="허리" if belt else "가슴"; ref=best if best and z!=best else next((o for o in reversed(order[:order.index(z)])),None) or next((o for o in order[order.index(z)+1:]),None)
        if e is not None: L.append(f"{part} 치수가 몸과 거의 같아요" if abs(e)<.3 else f"{josa(part,'이','가')} 몸보다 {-e:.1f}cm 작아요" if e<0 else f"{part}에 {e:.1f}cm 여유가 있어요")
        if plain: L.append("움직여도 조이는 곳이 거의 없어요")
        elif ref and z not in drop:                              # 흘러내린 옷은 엉덩이에 걸려 눌리는 값이라 조임을 견주지 않는다
            a,b=T[z],T[ref]
            if a[0]>=.1 or b[0]>=.1:
                k=a[0]/max(b[0],.01); w=WHEN[(a if k>=1 else b)[2]]; p=(a if k>=1 else b)[1]; L.append(f"{w} {josa(p,'을','를')} {ref}보다 {times(k)} 더 조여요" if k>SAME else f"{w} {josa(p,'을','를')} {ref}보다 덜 조여요" if k<1/SAME else f"조이는 정도는 {ref} 사이즈와 비슷해요")
        if belt and ref and z!=best and S[z]-S[ref]>=1.5: L.append("허리에 걸리지 않고 벗겨져요" if S[z]-S[ref]>10 else f"{ref}보다 {S[z]-S[ref]:.0f}cm 더 내려와요")
        elif belt and z==best and drop: L.append(f"{drop[0]}보다 덜 내려와요")
        if belt and z==best and S[z]>=DROP: L.append(f"허리선이 {S[z]:.0f}cm쯤 내려와요")
        out[z]=dict(label="작아요" if z in small else "추천" if z==best else "흘러내려요" if z in drop else "입을 수 있어요",reasons=L)
    why=None if best else "모든 사이즈가 넉넉해서 압력으로는 고를 수 없어요. 원하는 길이와 핏으로 고르세요" if plain else "맞는 사이즈가 없어요" if belt else "조임만 비교했어요. 길이와 핏은 직접 고르세요"
    return dict(size=best,note=why,sizes=out,rule="임시 규칙. 천의 뻣뻣함과 마찰은 가정한 값이고 입어 보고 확인하지 않았다")
