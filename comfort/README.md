# comfort: 옷이 몸을 얼마나 조이는지 재는 엔진

옷과 몸을 넣으면 **동작별 압력, 추천 사이즈, 이유 문장**이 나온다. 화면은 문장을 그대로 보여 주면 된다.

```bash
pip install numpy scipy pillow opencv-python-headless       # C 컴파일러(cc)도 필요. GPU는 쓰지 않는다
python3 comfort/shop.py out                                  # 등록된 상품 전부 -> out/comfort.json
python3 comfort/comfort.py artifacts/live/<reg_id> --root <t-man-fit 경로>   # 이전 팀원의 등록 폴더 -> 사이즈마다 comfort.json
```

입력이나 코드가 바뀐 것만 다시 계산한다.

## 다른 옷을 넣으려면

```python
import press as PR
몸 = PR.Body("몸.glb")                    # Anny 몸. 점 순서가 같은 다른 체형은 Body(glb, V, T)
옷 = PR.cloth(X, tri, corner, gsm)        # X 점(m), tri 삼각형, corner 삼각형마다 재단 위치(m, 없으면 지금 모양이 재단 크기)
PR.measure(옷, 몸, "앉기", band)           # band: 허리에 묶이는 점. 어깨에 걸리는 옷은 생략
```

고무줄은 `cloth(..., soft=천 대비 뻣뻣함, elastic=고무줄 삼각형)`으로 넣는다.

## comfort.json 읽기

- `advice["f/slacks"]`: `size` 추천 사이즈(없으면 null), `note` 추천이 없는 이유, `sizes[사이즈]`의 `label`과 `reasons`
- `items["f/slacks_066"].poses["앉기"]["허리"]`: `kPa` 압력, `use` 믿고 써도 되는지, `slip_cm` 내려온 거리

## 파일

| 파일 | 하는 일 |
|---|---|
| `press.py` | 옷 한 벌, 동작 하나의 압력 계산 (공통 엔진) |
| `shop.py`, `comfort.py` | 상품 폴더, 이전 팀원의 등록 폴더를 읽어 엔진에 넣는다 |
| `advise.py` | 사이즈끼리 견줘 추천과 이유 문장을 만든다 |
| `fold.py`, `gwn.c` | 앉을 때 겹치는 살을 편다. 몸과 자세마다 한 번만 계산해 저장한다 |

## 한계

- 천의 뻣뻣함, 고무줄, 마찰은 가정한 값이다. 입어 보고 확인하지 않았다. 사이즈끼리 비교하는 데만 쓴다.
- 추천은 허리로 고정되는 옷만 한다. 추천 규칙은 임시다.
- 맨몸 위에 한 겹만 입은 것으로 잰다. 만세와 달리기는 재지 않는다. 아동 체형은 뺐다.
