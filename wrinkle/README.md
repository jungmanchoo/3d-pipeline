# wrinkle: 옷을 저장할 때 NeDO로 주름 더하기

3d-pipeline이 만든 옷에 NeDO로 섬세한 주름을 더한다. 원래 옷은 그대로 두고 `_fine.glb`를 따로 만든다.

| 순서 | 명령 | 어디서 |
|---|---|---|
| 1 | `python wrinkle/wrinkle.py prepare out/f/slacks_066.glb work/slacks_066 --fabric poly` | 아무 컴퓨터 |
| 2 | `python wrinkle/wrinkle.py run work/slacks_066 --nedo ~/nedo` | **NVIDIA GPU 서버** |
| 3 | `python wrinkle/wrinkle.py finish out/f/slacks_066.glb work/slacks_066 out/f/slacks_066_fine.glb` | 아무 컴퓨터 |

1번과 3번에는 `pip install numpy scipy pillow warp-lang`이 필요하다. 2번은 NeDO의 설치 방법을 따른다. 이전 팀원이 쓴 버전은 `hoodie/calculators/nedo/env.lock.txt`에 있다.

3번은 천이 늘어났거나 몸을 뚫었으면 저장하지 않는다. 그때는 원래 옷을 쓴다.

## 확인한 것 (12월 24일)

- 바지 6종은 1번을 통과했다. 천끼리 겹친 곳이 0~20곳이다.
- 니트와 맨투맨은 500곳 넘게 겹쳐 아직 NeDO에 넣을 수 없다. 원피스는 이 코드가 아직 읽지 못한다.
- 2번은 돌려 보지 않았다. 3번은 가짜 결과를 넣어 저장과 검사가 되는 것만 확인했다.

## 가져온 것

`tools.py`와 NeDO 설정값은 이전 팀원의 t-man-fit(a2e3532)에서 가져왔다.
