# OULAD 교육 도메인 외부검증 결과 README

이 디렉토리는 교육 플랫폼 기반 공개 데이터셋인 **OULAD**를 점수 노후화 실험 프레임워크에 적용한 외부 도메인 검증 결과 패키지입니다.

논문 내 역할은 리테일 중심 검증의 한계를 줄이고, 점수 노후화가 고객 유지뿐 아니라 교육 플랫폼의 위험 학생/등록 단위 개입 의사결정에서도 유사하게 발생함을 보이는 것입니다.

---

## 1. 현재 디렉토리 상태

압축본 기준으로 다음이 포함되어 있습니다.

```text
OULAD_Experiment/
├── artifacts/results/paper_latency/
│   ├── block_level_metrics.csv
│   └── summary_metrics.csv
├── results/
│   ├── 01_summary_clean.csv
│   ├── 02_by_scenario_policy.csv
│   ├── 03_policy_overall.csv
│   ├── 04_latency_effect.csv
│   ├── 05_budget_effect.csv
│   ├── 06_block_stats.csv
│   ├── 07_policy_vs_full_refresh.csv
│   └── README.md
├── scripts/
├── src/
└── main.py
```

중요한 점은, 현재 압축본에는 **OULAD 원본 변환 스크립트와 raw_grid 원본 데이터가 포함되어 있지 않다**는 것입니다. 즉, 이 패키지는 결과 해석과 논문 반영에는 바로 사용할 수 있지만, OULAD 원본 ZIP에서 처음부터 재현하는 전체 실행 패키지는 아닙니다.

---

## 2. 실험 목적

OULAD 실험의 핵심 질문은 다음입니다.

1. 리테일이 아닌 교육 도메인에서도 점수 지연이 평균 가치보다 대상 목록 불안정성과 위험 대상 누락에서 더 뚜렷하게 나타나는가?
2. 제한된 최신 점수 재계산 호출만으로 partial re-optimization이 운영 지표를 회복할 수 있는가?
3. 합성·리테일·교육 로그 환경에 동일한 신선도-정책 평가 프레임워크를 적용할 수 있는가?

OULAD에서는 학생-강좌 등록 단위를 고객 단위에 대응시키고, 향후 비활동 또는 중도탈락 위험을 이탈/위험 라벨에 대응시키는 방식으로 해석합니다.

---

## 3. 포함된 결과의 실험 격자

`artifacts/results/paper_latency/block_level_metrics.csv` 기준입니다.

| 축 | 값 |
|---|---|
| seed | `141,142,143` |
| scenario_family | `complaint-heavy`, `promotion-heavy`, `dormancy-heavy`, `seasonal-shift` |
| budget | `220,000`, `390,000`, `560,000` |
| latency | `0,1,3,7` |
| decision date | 2023-03-26 ~ 2023-07-09, 총 16개 주 |
| block-level rows | 4,032 |
| summary rows | 84 |

여기서 budget은 교육 개입 예산에 해당하며, 최신 점수 호출비용과는 다릅니다.

---

## 4. 결과 파일 설명

### 4.1 원본 결과

```text
artifacts/results/paper_latency/block_level_metrics.csv
artifacts/results/paper_latency/summary_metrics.csv
```

| 파일 | 의미 |
|---|---|
| `block_level_metrics.csv` | seed × scenario × decision date × budget × policy × latency 단위 세부 결과 |
| `summary_metrics.csv` | bootstrap 평균 및 신뢰구간 요약 |

### 4.2 논문용 정리 파일

```text
results/01_summary_clean.csv
results/02_by_scenario_policy.csv
results/03_policy_overall.csv
results/04_latency_effect.csv
results/05_budget_effect.csv
results/06_block_stats.csv
results/07_policy_vs_full_refresh.csv
```

| 파일 | 용도 |
|---|---|
| `01_summary_clean.csv` | 원본 summary를 읽기 쉬운 단위로 정리 |
| `02_by_scenario_policy.csv` | 시나리오 × 정책 평균 |
| `03_policy_overall.csv` | 정책별 전체 평균 |
| `04_latency_effect.csv` | latency 증가에 따른 base-stale 변화 |
| `05_budget_effect.csv` | 예산별 정책 성능 |
| `06_block_stats.csv` | block-level 변동성 |
| `07_policy_vs_full_refresh.csv` | full-refresh 대비 상대 정책 가치 |

---

## 5. 핵심 결과 요약

### 5.1 정책별 전체 평균

| 정책 | 평균 정책가치 | 상대 가치 손실률 | TO | MaR | 평균 선택 수 |
|---|---:|---:|---:|---:|---:|
| base-stale | 897,198 | -1.53% | 88.18% | 21.08% | 75.79 |
| full-refresh | 886,048 | 0.00% | 100.00% | 0.00% | 76.15 |
| stronger-but-stale | 891,450 | -0.04% | 77.54% | 38.84% | 77.11 |
| weaker-but-fresh | 665,668 | 25.27% | 57.80% | 41.50% | 108.13 |

OULAD에서는 full-refresh 대비 가치 차이만 보면 base-stale이 크게 나빠 보이지 않지만, TO와 MaR는 분명히 악화됩니다. 이는 논문의 핵심 주장인 “평균 가치만으로는 노후화 비용이 과소평가된다”를 교육 도메인에서도 지지합니다.

### 5.2 latency 효과

`base-stale` 기준입니다.

| latency | TO | MaR | VL | window miss |
|---:|---:|---:|---:|---:|
| 0 | 100.00% | 0.00% | 0.00% | 0.00% |
| 1 | 89.12% | 18.14% | -1.17% | 0.16% |
| 3 | 84.38% | 28.07% | -1.74% | 0.23% |
| 7 | 79.20% | 38.10% | -3.21% | 0.52% |

OULAD는 latency가 커질수록 TO 감소와 MaR 증가가 비교적 선명하게 나타납니다. 특히 L=7에서 TO는 약 79.20%, MaR는 약 38.10%입니다.

### 5.3 L=7 동일 비용 기준선 비교

`policy_kind == base-stale`, `latency_days == 7` 기준 평균입니다.

| 방법 | 호출비율 | 가치보전율 | TO 회복률 | MaR 회복률 |
|---|---:|---:|---:|---:|
| Random refresh | 11.98% | 102.71% | 8.59% | 9.19% |
| Top-risk refresh | 11.98% | 101.53% | 49.41% | 56.63% |
| Top-value refresh | 11.98% | 103.17% | 13.58% | -1.83% |
| Partial re-optimization | 11.98% | 98.79% | 42.87% | 59.63% |

OULAD에서는 top-risk가 TO 회복률에서 partial보다 높게 나오는 구간이 있으므로, “partial이 모든 운영 지표에서 항상 1위”라고 쓰면 안 됩니다. 안전한 결론은 다음입니다.

```text
OULAD에서 partial re-optimization은 약 12% 호출비율로 98.79%의 가치보전율을 유지하면서 MaR 회복률 59.63%를 달성하였다. 이는 위험 고객 누락 완화 측면에서 가장 강한 결과이며, TO 회복률에서도 top-risk와 함께 상위권이다. 따라서 partial은 단순 가치 우선 갱신보다 가치보전과 위험 누락 완화를 균형 있게 달성하는 선택적 갱신 규칙으로 해석된다.
```

---

## 6. 재실행 관련 주의

현재 압축본의 `scripts/run_full_paper.sh`, `scripts/run_smoke_paper.sh`, `scripts/run_theta_sensitivity.sh`는 기본 synthetic/dunnhumby 실험 설정을 상당 부분 유지하고 있습니다. 또한 OULAD 원본 변환 스크립트가 포함되어 있지 않으므로, 이 스크립트만으로는 현재 포함된 OULAD 결과를 처음부터 재생성한다고 보장할 수 없습니다.

따라서 이 압축본에서 권장되는 사용 방식은 다음입니다.

```text
1. 포함된 결과 CSV 확인
2. results/ 요약 파일로 논문 표·그림 작성
3. 필요 시 별도 OULAD 변환 패키지 또는 raw_grid가 있는 디렉토리에서 재실행
```

재실행을 하려면 다음 중 하나가 필요합니다.

- OULAD 원본 `anonymisedData.zip`을 raw_grid로 변환하는 별도 스크립트
- 이미 생성된 `artifacts/raw_grid/seed_141`, `seed_142`, `seed_143`
- OULAD 전용 budget 계산 및 prepare 스크립트

---

## 7. 논문에 쓰기 좋은 표현

```text
교육 플랫폼 기반 OULAD 실험에서도 L=7 조건에서 평균 가치 손실률보다 대상 목록 변동과 위험 대상 누락이 더 뚜렷하게 나타났다. base-stale의 TO는 약 79.20%까지 낮아지고 MaR는 약 38.10%까지 증가하였다. 동일 호출비용 기준선 비교에서 부분 재최적화는 약 11.98%의 호출비율로 98.79%의 가치보전율을 유지하면서 MaR 회복률 59.63%를 달성하였다. 이는 점수 노후화로 인한 운영적 불안정성과 선택적 갱신의 효과가 리테일 이외의 교육 도메인에서도 관찰됨을 보여준다.
```

---

## 8. 자주 발생하는 실수

1. 이 패키지를 OULAD 원본 재현 패키지로 오해하지 마세요. 현재 압축본은 결과 해석 중심입니다.
2. `results/README.md`의 수치와 `artifacts/results/paper_latency/summary_metrics.csv`의 수치가 다를 경우, 원본 CSV인 `summary_metrics.csv`를 우선하세요.
3. 가치보전율이 100%를 넘는 기준선은 “full-refresh보다 항상 우월”로 해석하지 말고, 정책 가치 추정과 선택 결과의 변동으로 설명하세요.
4. OULAD에서는 partial이 MaR 회복률에서 특히 강하지만, TO 회복률은 top-risk가 더 높을 수 있습니다. 따라서 “균형 잡힌 운영 지표 회복”으로 표현하는 것이 안전합니다.
