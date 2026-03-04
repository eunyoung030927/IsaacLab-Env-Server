# Forge / Forge2 / Forge3 데이터 품질 비교 분석

## 1. 배경

forge(기본) 데이터로 학습한 BC 모델에서 **데이터가 많을수록 성능이 떨어지는** 역전 현상이 발생했다.

| Task (forge) | Algorithm | Success Rate | Reward |
|---|---|---|---|
| GearMesh_50 | diffusionbc | **100%** | 225.9 ± 29.9 |
| GearMesh_100 | diffusionbc | 97.5% | 149.2 ± 66.4 |
| GearMesh_200 | diffusionbc | **40%** | 14.2 ± 80.5 |

이 문제를 분석하고 해결하기 위해 forge2, forge3 데이터를 수집했다.

---

## 2. 세 데이터셋 개요

| | **forge** (기본) | **forge2** (첫 재수집) | **forge3** (최종 재수집) |
|---|---|---|---|
| 디렉토리 | `datasets/forge/` | `datasets/forge2/` | `datasets/forge3/` |
| 수집 일자 | Feb 28 | Feb 19 | Mar 3 |
| 수집 스크립트 | `run_collect_data.sh` | `collect_forge_datasets.sh` | `run_collect_forge3.sh` |
| **terminate_on_success** | **True** | **False** | **False** |
| success_only | True | True (default) | True (default) |
| num_envs | 50 | 50 | 50 |
| Checkpoint | Forge.pth (동일) | Forge.pth (동일) | Forge.pth (동일) |

### Task별 max_episode_length

| Task | forge | forge2 | forge3 |
|------|-------|--------|--------|
| GearMesh | 100 | 120 | 100 |
| NutThread | 130 | 150 | 120 |
| PegInsert | 50 | 60 | 60 |

> **참고**: forge2/PegInsert_200와 forge3/PegInsert_200는 동일한 파라미터(max_ep=60, no terminate_on_success)로 수집되어 **bit-for-bit 동일한 데이터**이다.

---

## 3. 데이터셋 통계 비교 (200 에피소드 기준)

### 3-1. 에피소드 길이

| Task | forge | forge2 | forge3 |
|------|-------|--------|--------|
| GearMesh | 52.4 ± **30.6** [17~237] | 119.0 ± **0.0** [고정] | 99.0 ± **0.0** [고정] |
| NutThread | 101.0 ± **17.2** [64~147] | 149.0 ± **0.0** [고정] | 119.0 ± **0.0** [고정] |
| PegInsert | 24.8 ± **14.2** [10~97] | 59.0 ± **0.0** [고정] | 59.0 ± **0.0** [고정] |

- **forge**: 에피소드 길이가 극심하게 가변 (terminate_on_success 때문)
- **forge2/forge3**: 모든 에피소드가 `max_episode_length - 1`로 균일

### 3-2. 총 Transitions 수

| Task | forge | forge2 | forge3 |
|------|-------|--------|--------|
| GearMesh | 10,471 | **23,800** | 19,800 |
| NutThread | 20,191 | **29,800** | 23,800 |
| PegInsert | 4,953 | **11,800** | **11,800** |

동일한 200 에피소드인데 forge2/forge3이 forge 대비 약 1.2~2.4배 데이터.
forge2가 max_episode_length가 가장 커서 transitions도 가장 많다.

### 3-3. 에피소드 누적 리워드

| Task | forge | forge2 | forge3 |
|------|-------|--------|--------|
| GearMesh | 35.5 ± 23.7 | **233.0 ± 53.5** | 178.3 ± 44.6 |
| NutThread | 100.0 ± 37.1 | **230.0 ± 54.4** | 157.2 ± 38.7 |
| PegInsert | 12.3 ± 5.4 | **107.3 ± 28.7** | **107.3 ± 28.7** |

- forge2가 누적 리워드가 가장 높음 (에피소드가 가장 길어서 reward 축적이 많음)
- forge3은 에피소드가 약간 짧지만 여전히 forge 대비 압도적
- forge는 조기 종료로 reward 축적이 크게 부족

### 3-4. 에피소드 Max Reward (step 단위)

| Task | forge | forge2 | forge3 |
|------|-------|--------|--------|
| GearMesh | 1.400 ± 0.214 | **2.883 ± 0.121** | **2.862 ± 0.127** |
| NutThread | 1.418 ± 0.324 | **2.780 ± 0.214** | **2.685 ± 0.307** |
| PegInsert | 1.529 ± 0.124 | **2.789 ± 0.128** | **2.789 ± 0.128** |

- forge: step당 최대 reward가 ~1.4~1.5에서 cap → **완전 삽입에 도달하지 못함**
- forge2/forge3: ~2.8~2.9까지 도달 → **완전 삽입(task 완료)까지 진행**

---

## 4. 배치별 품질 비교

`num_envs=50`, `num_demos=200` → 4개 배치. 배치별 total_reward 비교:

### GearMesh

| Batch | forge | forge2 | forge3 |
|-------|-------|--------|--------|
| Batch 0 (ep 0-49) | 41.9 ± 22.3 | 246.5 ± 43.0 | 190.2 ± 40.7 |
| Batch 1 (ep 50-99) | 32.6 ± 19.8 | 224.8 ± 51.8 | 171.3 ± 47.6 |
| Batch 2 (ep 100-149) | 35.9 ± 26.2 | 229.4 ± 61.2 | 175.7 ± 41.4 |
| Batch 3 (ep 150-199) | 31.6 ± 24.5 | 231.4 ± 53.8 | 175.9 ± 45.9 |
| **배치 간 편차** | **중간** | **작음** | **작음** |

### NutThread

| Batch | forge | forge2 | forge3 |
|-------|-------|--------|--------|
| Batch 0 (ep 0-49) | **134.6** ± 27.1 | 257.2 ± 52.1 | 177.8 ± 46.6 |
| Batch 1 (ep 50-99) | 94.0 ± 30.1 | 224.1 ± 36.8 | 151.2 ± 35.3 |
| Batch 2 (ep 100-149) | 80.5 ± 36.5 | 215.6 ± 61.0 | 143.6 ± 28.7 |
| Batch 3 (ep 150-199) | 90.8 ± 28.9 | 223.2 ± 54.9 | 156.1 ± 33.3 |
| **배치 간 편차** | **큼 (Batch 0 돌출)** | **작음** | **중간** |

### PegInsert

| Batch | forge | forge2 | forge3 |
|-------|-------|--------|--------|
| Batch 0 (ep 0-49) | 13.2 ± 4.7 | 114.2 ± 26.6 | 114.2 ± 26.6 |
| Batch 1 (ep 50-99) | 10.9 ± 3.5 | 98.5 ± 31.2 | 98.5 ± 31.2 |
| Batch 2 (ep 100-149) | 13.6 ± 7.8 | 101.1 ± 24.6 | 101.1 ± 24.6 |
| Batch 3 (ep 150-199) | 11.4 ± 4.3 | 115.3 ± 27.7 | 115.3 ± 27.7 |
| **배치 간 편차** | **중간** | **중간** | **중간 (=forge2)** |

**핵심 관찰**:
- forge2/forge3은 배치 간 품질이 비교적 균일
- forge는 NutThread에서 Batch 0이 돌출 (134.6 vs 80~94)
- forge2와 forge3의 Batch 0이 다른 배치보다 약간 높은 것은 **초기 조건의 자연적 편차** (정상 범위)

---

## 5. 근본 원인 분석

### 원인 1: `terminate_on_success`에 의한 에피소드 조기 종료 (★ 핵심)

`collect_data.py`에서 `--terminate_on_success=True`의 동작:

```
개별 env가 success 판정 → 해당 env의 action=0으로 고정, 데이터 기록 중단
                         → 다른 env들은 계속 실행
                         → 전체 env가 success되면 global reset
```

**Success 판정 기준** (`factory_env.py:359-374`):
- XY 중심 정렬: < 2.5mm
- Z 깊이: `fixed_asset.height × success_threshold`

| Task | height/pitch | success_threshold | 실제 허용 거리 | 의미 |
|------|-------------|-------------------|-------------|------|
| PegInsert | 25mm (hole) | 0.04 | 1.0mm | 96% 삽입 |
| GearMesh | 20mm (gear) | 0.05 | 1.0mm | 95% 체결 |
| NutThread | 2mm (pitch) | 0.65 | 1.3mm | 매우 느슨 |

PegInsert/GearMesh는 임계값이 엄격(96~95%)이지만, **데이터 기록이 중단되는 시점**이 문제:
- 실제로 z ≈ -0.020 (부분 삽입) 시점에서 success 판정
- z ≈ -0.025 (완전 삽입, reward ≈ 2.9)까지 아직 진행 중인데 잘림

```
forge:  [시작] ── gear 접근 ── 부분 삽입 ── [종료] reward ≈ 1.9
                                             ↑ 여기서 잘림

forge2: [시작] ── gear 접근 ── 부분 삽입 ── 완전 삽입 ── idle ── [종료] reward ≈ 2.9
forge3: [시작] ── gear 접근 ── 부분 삽입 ── 완전 삽입 ── [종료] reward ≈ 2.9
```

### 원인 2: `max_episode_length` 무시 버그

`terminate_on_success=True`일 때, locked env의 `episode_steps`가 동결되어
`global_timeout` 조건이 영구적으로 False가 됨:

```python
# collect_data.py — 버그 코드
global_timeout = all(episode_steps[env_id] >= args_cli.max_episode_length
                     for env_id in range(num_envs))
# locked env의 episode_steps가 17~30에서 동결 → 절대 100 도달 불가 → timeout 안 됨
```

forge의 GearMesh에 **237 steps 에피소드**가 존재 (max=100 설정했는데).

> forge2/forge3은 `terminate_on_success=False`라 이 버그의 영향을 받지 않음.

### 원인 3: 배치별 품질 불균일

forge에서 NutThread Batch 0(total_r=134.6)이 Batch 1-3(80~94)보다 현저히 높음.
forge2/forge3에서는 이 편차가 크게 줄어듦.

원인: `terminate_on_success=True`에서 빠르게 성공하는 env는 짧고 고품질,
느리게 성공하는 env는 길지만 reward가 낮음 → 초기 조건에 따라 배치 품질 결정.
`terminate_on_success=False`에서는 모든 env가 동일 길이만큼 실행 → 균일화.

---

## 6. forge2 vs forge3: 어느 것이 나은가?

두 데이터셋 모두 `terminate_on_success=False`로 핵심 문제는 해결됨.
차이는 `max_episode_length`에서 비롯:

| 항목 | forge2 | forge3 | 비고 |
|------|--------|--------|------|
| GearMesh ep length | 119 | 99 | forge2가 20 steps 더 김 |
| NutThread ep length | 149 | 119 | forge2가 30 steps 더 김 |
| GearMesh total_r | **233.0** | 178.3 | forge2가 더 높음 |
| NutThread total_r | **230.0** | 157.2 | forge2가 더 높음 |
| GearMesh max_r | **2.883** | 2.862 | 거의 동일 |
| NutThread max_r | **2.780** | 2.685 | 유사 |
| 배치 균일성 | 균일 | 균일 | 둘 다 양호 |

**forge2가 수치상 더 좋은 이유**: 에피소드가 더 길어서 reward 축적량이 많음.

**하지만 BC 학습 관점에서**:
- max_r이 거의 동일 → 두 데이터 모두 완전 삽입까지 도달
- forge2의 긴 에피소드는 성공 후 **idle/drift 구간**이 더 많을 수 있음
- idle 구간의 action이 BC에 노이즈가 될 수 있음
- forge3의 더 짧은 에피소드가 오히려 signal-to-noise 비율이 나을 수 있음

→ **max_r이 2.8 이상으로 동일한 한, 에피소드 길이 차이는 큰 영향 없을 것**.
  실제 BC 학습 결과로 비교해야 결론 가능.

---

## 7. 종합 비교 요약

```
                forge (기본)           forge2                 forge3
                ─────────────         ─────────────         ─────────────
terminate       True                  False                  False
ep length       가변 (17~237)          고정 (119~149)          고정 (99~119)
total reward    낮음 (35~100)          높음 (107~233)          높음 (107~178)
max reward      ~1.4 (불완전)          ~2.8 (완전)             ~2.8 (완전)
배치 균일성      불균일                  균일                    균일
transitions     적음 (5K~20K)          많음 (12K~30K)          중간 (12K~24K)
BC 성능         ✗ (40%~)              미측정                   측정 필요

문제 요약:
  forge:  terminate_on_success → 조기 종료 → 불완전 demonstration → BC 실패
  forge2: 해결됨 (긴 에피소드, max_ep_length 큼)
  forge3: 해결됨 (적절한 에피소드 길이, 최신 수집)
```

---

## 8. 결론

### forge가 실패한 이유
**`--terminate_on_success` 플래그 하나**가 근본 원인.
- success_threshold(1mm)가 task 완료보다 훨씬 이른 시점에 발동
- 에피소드가 진행 중에 잘려서 완전한 demonstration이 없음
- max_episode_length 버그 + 배치 초기조건 편차가 문제를 악화
- 결과: 데이터가 많을수록 저품질 에피소드 비율 증가 → 역전 현상

### forge2/forge3이 해결한 것
`terminate_on_success=False`로 수집하면:
- 모든 에피소드가 task 완료(reward ≈ 2.8~2.9)까지 진행
- 고정 길이로 배치 간 품질 균일
- max_episode_length 버그도 자동 회피

### 남은 이슈
1. **NutThread 저품질 에피소드**: success_threshold=0.65가 관대하여 사실상 실패인 에피소드도 포함 (worst total_r=1.7)
2. **Post-success idle**: 완전 삽입 후 남은 step에서의 idle action이 BC 노이즈가 될 수 있음
3. **forge2 vs forge3 BC 성능**: 두 데이터 모두 max_r ≈ 2.8로 유사하나, 에피소드 길이 차이가 BC에 미치는 영향은 실험으로 확인 필요

**Policy(checkpoint)는 세 데이터셋 모두 동일. 수집 옵션 하나의 차이가 BC 성능을 결정했다.**
