# hoodie: 후드와 집업 만들기

이전 팀원의 t-man-fit(커밋 a2e3532)에서 후드와 집업에 필요한 부분만 가져왔다. 폴더 구조와 코드는 그대로 두었다.

| 단계 | 파일 | 필요한 것 | 확인 (12월 24일) |
|---|---|---|---|
| 재단 | `calculators/garmentcode/pattern.py`(후드), `tops.py`(집업) | CPU | 돌려 봄. S, M, L 모두 치수표와 같음 |
| 입히기 | `calculators/garmentcode/cli.py` | NVIDIA GPU | 아직 돌려 보지 않음 |
| 주름 마무리 | `calculators/nedo/cli.py` | NVIDIA GPU | 아직 돌려 보지 않음 |

## 재단해 보기

`third_party/GarmentCodeRC`에 [GarmentCode](https://github.com/maria-korosteleva/GarmentCode)를 받고, `calculators/garmentcode/env.lock.txt`의 버전으로 설치한다. numpy는 1.26.4를 쓴다. 2 버전에서는 오류가 난다.

```
python calculators/garmentcode/pattern.py --request req.json --out out/hoodie
python calculators/garmentcode/tops.py    --request req.json --out out/zipup
```

`req.json` 예시. 집업은 `garment`를 `zipup`으로 바꾼다. 단위는 cm이고 가슴은 둘레다.

```json
{"garment": "hoodie", "sizes": {"M": {"total_length": 68, "shoulder_width": 53, "chest_circumference": 118, "sleeve_length": 60}}}
```

GPU 환경 설치는 `docs/TOOLING.md`를 본다.

## 남은 일

1. AWS GPU에서 후드 M 한 벌을 입혀 본다.
2. 입힌 옷을 `comfort/show.py`로 화면용 파일로 바꾼다.
3. 체형 10종(`bodies/types/`)에 입힌다.

GarmentCode의 천 시뮬레이터는 비상업용이다. 판매를 시작하기 전에 바꿔야 한다.
