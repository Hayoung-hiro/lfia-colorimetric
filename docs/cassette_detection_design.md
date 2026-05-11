# Cassette Detection Redesign

> **Status**: Design agreed (2026-05-08), prototype phase
> **Replaces**: `strip_detector.py` (Sobel-Y peak detection + ink-flattening pipeline)
> **Author of decisions**: Hayoung Lee (interactive grilling session)

## 1. 문제 정의

LFIA 카세트 이미지에서 멤브레인 영역을 안정적으로 crop 하는 것이 목표.
test_0506 데이터셋의 4개 케이스에서 다음 실패가 관찰됨:

| 케이스 | 카세트 검출 | 멤브레인 영역 검출 |
|--------|-------------|---------------------|
| 260428_test_1_15min | 3/3 OK | 1/3 OK (C1만) |
| 260428_test_3_15min | 3/3 OK | 3/3 OK |
| 260430_r2b4_85ul_15min | **부분 카세트 간섭으로 실패** | N/A |
| 260430_r4b2_85ul_20min | 3/3 OK | 0/3 OK |

**총 12개 멤브레인 중 4개만 박사가 의도한 영역 검출 (33%)**

## 2. 근본 원인

### 2-1. 카세트 검출 (`detect_cassettes`)
- 한 사진 안에 부분 카세트가 같이 노출되면 정상 카세트의 bbox 추출이 교란됨
- 흰 blob의 `_select_top_cassettes`가 면적 score만 사용해서 부분 카세트가 채택될 수 있음

### 2-2. 멤브레인 영역 검출 (`robust_membrane_crop`의 Sobel-Y)
- 라벨/handwriting의 가로 edge에 latch되어 잘못된 위치 검출
- bounds-check (`_WINDOW_TOP_FRAC_MIN/MAX`) 통과 영역 안에서 잘못 잡혀도 채택됨
- ink-flattening이 멤브레인 일부 신호도 손실시킴 (HSV 100-140 영역)

### 2-3. 핵심 통찰
**카세트 검출만 안정적이면 멤브레인은 물리 비율 기반 fixed-fraction crop으로 충분.**
카세트의 W:H, 멤브레인 위치 fraction 등은 모두 물리적으로 일정.
픽셀 크기는 사진마다 다르지만 **비율은 일정**.

## 3. 설계 결정사항 (그릴링 결과)

### 3-1. 멤브레인 ROI 정의
**선택: 옵션 A — 카세트 투명 관찰창 전체 + 여유 공간**

이유:
- 박사가 성공 사례로 지목한 4건 모두 옵션 A 형태
- 투명창은 모든 카세트가 동일한 물리 위치/크기 → robust anchor
- 후속 `band_analyzer.detect_lines()`의 spacing-aware peak detection이
  여유 공간을 자동 처리, baseline 추정에도 유리
- 옵션 B/C는 옅은 농도 케이스에서 detection이 무너짐

### 3-2. 카세트 검출 자유도
- **사용자가 임의로 놓아도 작동해야 함** (자동 보정)
- 단, 90°/180° 회전은 발생하지 않음 (±소각도 기울기만)
- 동일 제조사/모델 가정

### 3-3. Anchor 우선순위 chain
사진 안에서 가장 unique한 신호부터 시도:

| 우선순위 | Anchor | 검출 방법 | 이유 |
|---------|--------|----------|------|
| 1차 | **분홍 멤브레인 영역** | HSV pink mask | 사진에서 분홍은 멤브레인뿐 (글씨/잉크와 절대 혼동 없음) |
| 2차 | **S 샘플 웰** | 어두운 사각 hole (V<80, S<50, area 200-3000, aspect 0.5-2.0) | 분홍 검출 실패 시 카세트 위치 역산 가능 |
| 3차 | **흰 outline** | 현 `detect_cassettes` (white-on-black threshold) | 두 anchor 모두 실패 시 마지막 폴백 |

### 3-4. 검증 패턴: Hypothesize-and-Verify

```
1. 후보 anchor 모두 수집
2. 각 anchor에 대해 가설 카세트 bbox 생성 (fixed-ratio expansion)
3. 가설 bbox 주변에서 expected landmarks 검증 (constellation check)
4. Score >= ACCEPT_THRESHOLD 통과한 카세트 채택
5. 부족분은 다음 우선순위 anchor로 fallback
```

### 3-5. Landmark constellation

LFIA 카세트의 물리 구조:

```
┌──────────────┐
│   라벨 영역    │  ← 위 ~25% (handwriting OK)
│  ▢ ▢ ▢      │  ← landmark #1: 작은 사각 hole 3개 (멤브레인 위쪽)
│              │
│  ▓ 분홍 ▓    │  ← landmark #2: 분홍 멤브레인 (3 bands 포함)
│              │
│   라벨 영역    │  ← 라벨 (handwriting OK)
│              │
│   ▢ S 웰     │  ← landmark #3: 어두운 사각 hole (큰 사각형)
└──────────────┘

물리 비율 (카세트 H 기준):
  - 위쪽 3 hole 위치: ~0.18·H
  - 분홍 멤브레인 중심: ~0.46·H, 높이 ~0.32·H (즉 [0.30·H, 0.62·H])
  - S 웰 중심: ~0.85·H
  - 카세트 W:H ≈ 1:2.2
  - 좌우 padding: 멤브레인 좌우 기준 0.15·W
```

### 3-6. 가짜 분홍 reject 규칙

멤브레인 위쪽의 3 hole이 옅은 분홍으로 잘못 검출되는 케이스 처리:

**규칙 A (Lowest pink in column)**: 같은 x 컬럼에서 분홍 후보가 여러 개면 가장 아래 채택
**규칙 B (Constellation cross-check)**:
- 진짜 멤브레인: 위쪽 ~0.10·H에 3 hole 패턴 존재, 아래 ~0.20·H에 S 웰 존재
- 가짜 멤브레인 (3 hole): 자기 아래 ~0.20·H에 또 다른 분홍 영역 존재 → 페널티

### 3-7. 검증 점수 체계

총 16점 만점 (시작값, 실데이터 calibration 대상):

| 항목 | 점수 | 설명 |
|------|------|------|
| 후보 자체 종횡비 + 크기 | +2 | 40-60w × 200-280h 이내 |
| Horizontal band structure | +3 | Sobel-Y에 horizontal peak 1개 이상 |
| 위 0.10·H 거리에 3 hole | +4 | 작은 사각 hole 3개 패턴 |
| 아래 0.20·H 거리에 S 웰 | +5 | 어두운 사각 hole |
| **자기 아래 또 다른 분홍** | **−5** | 가짜 reject (3 hole이 자기 아래에 진짜 멤브레인 봄) |
| **이미지 edge 접촉** | **−2** | 부분 카세트 페널티 |

**ACCEPT_THRESHOLD = 6점** (시작값)
- 옅은 농도 케이스 놓침 최소화 (false negative 우선 회피)
- 위·아래 cross-check로 false positive 자동 차단

### 3-8. 옅은 멤브레인 처리 (Fallback chain)

```
Step 1: 분홍 anchor 시도 (높은 saturation 임계값)
        ↓ 후보 부족 / score 낮음
Step 2: S 웰 anchor로 카세트 위치 역산
        - S 웰 위치에서 위로 fixed offset → 카세트 bbox 추정
        - 추정 영역에 fixed-fraction으로 멤브레인 crop (검증 우회)
        ↓ S 웰도 검출 안 됨
Step 3: 흰 outline 기반 (현 detect_cassettes)
        - 카세트 boundary에서 fixed-fraction crop (검증 우회)
```

### 3-9. 실패 시 정책 (5-3 (a)+(c))

**판독 성공률을 최우선으로 하므로 silent failure 금지.**

| 점수 구간 | 동작 |
|----------|------|
| Score ≥ 8 (high confidence) | 정상 출력 + debug 저장 |
| Score 4 ~ 7 (low confidence) | **출력 + debug에 "low confidence" 마킹** |
| Score < 4 또는 모든 anchor 실패 | **마지막 fallback (흰 outline + fixed-fraction)으로 출력 + 강한 경고** |

항상 결과를 출력하되 신뢰도를 명시 → 박사가 debug 이미지로 수동 검토 가능.

### 3-10. 기울기(Tilt) 처리 — **T1**

**선택: 기울기 무시 + 여유 마진**

이유:
- 옵션 A (관찰창 + 여유 마진)와 spacing-aware peak detection 조합이
  ±5-7° 기울기를 자연스럽게 흡수
- 회전 보정은 새로운 실패 지점 도입 (anchor 둘 다 검출 필요)
- test_0506의 4개 케이스 모두 ±2° 이내로 보임
- ±10° 이상 빈번하게 나타나면 그때 T2 (anchor 좌표로 각도 산출) 추가

### 3-11. Fixed-fraction 멤브레인 crop

```python
def crop_membrane_window(cassette_bgr):
    h, w = cassette_bgr.shape[:2]
    y_top = int(h * 0.30)
    y_bot = int(h * 0.62)
    pad_x = int(w * 0.15)
    return cassette_bgr[y_top:y_bot, pad_x:w-pad_x].copy()
```

기존 `_WINDOW_TOP_FRAC_DEFAULT = 0.34`보다 약간 더 여유 있게 [0.30, 0.62] 적용.

## 4. 제거되는 코드

`strip_detector.py`에서 deprecate 후 v2로 교체:

- `_compute_membrane_profile` (Sobel-Y on cleaned image)
- `_detect_window_y` (peak prominence selection)
- `_is_window_in_bounds` (bounds check)
- `robust_membrane_crop` (Sobel + default fallback)
- `debug_visualize_membrane_crop`
- ink-flattening 로직 + `_INK_BLUE_LOWER/UPPER`, `_PLASTIC_GREY` 상수
- bounds 상수들 (`_WINDOW_TOP_FRAC_MIN/MAX`, `_WINDOW_HEIGHT_FRAC_MIN/MAX` 등)
- `_refine_membrane_crop` 보조 함수
- `_trim_white_edges` 보조 함수
- `detect_membranes_directly` (anchor #1로 흡수됨)

**총 ~150줄 제거 예상**

## 5. 새 모듈 구조 (strip_detector_v2.py)

```
# Anchor detection
def find_pink_anchors(image_bgr) -> list[Anchor]
def find_dark_holes(image_bgr, area_range, aspect_range) -> list[Anchor]
def find_white_outlines(image_bgr) -> list[bbox]      # 현 detect_cassettes 재사용

# Constellation verification
def verify_cassette_structure(image, hypothetical_bbox, primary_anchor) -> float

# Cassette assembly
def expand_to_cassette_from_pink(pink_anchor) -> bbox
def expand_to_cassette_from_s_well(s_well_anchor) -> bbox

# Main pipeline
def detect_cassettes_v2(image, n_cassettes=3) -> list[CassetteDetection]
def crop_membrane_window(cassette_bgr) -> np.ndarray   # fixed-fraction
def process_tif_v2(image_path, n_cassettes=3) -> list[MembraneROI]

# Debug
def visualize_detection(image, detections, save_path)  # debug7 출력
```

`CassetteDetection` data class:
```python
@dataclass
class CassetteDetection:
    bbox: tuple              # (x, y, w, h)
    score: float             # verification score
    anchor_type: str         # "pink" | "s_well" | "outline"
    confidence: str          # "high" | "low" | "fallback"
    landmarks: dict          # detected landmark positions for debug
```

## 6. 검증 계획

### 6-1. 회귀 테스트 데이터셋
test_0506의 4개 케이스 (12개 멤브레인):
- 260428_test_1_15min (3 cassettes, 1 success → target 3)
- 260428_test_3_15min (3 cassettes, 3 success → keep 3)
- 260430_r2b4_85ul_15min (cassette detection failure → target 3)
- 260430_r4b2_85ul_20min (3 cassettes, 0 success → target 3)

### 6-2. 출력 위치
`test_0506/debug7/` (debug6와 비교 가능)

각 케이스에 대해:
- `<name>_overlay.png` — 원본 + bbox + score 표시
- `<name>_C{i}_membrane.png` — 최종 cropped 멤브레인
- `<name>_C{i}_landmarks.png` — anchor + 검증된 landmark 위치

### 6-3. 성공 기준
- **카세트 검출**: 4/4 케이스에서 정상 카세트 모두 탐지, 부분 카세트 reject
- **멤브레인 ROI**: 12개 중 ≥ 11개 (~92%) 박사 의도와 일치
- **저신뢰 케이스**: 모두 "low confidence" 또는 "fallback" 마킹으로 사용자에게 명시

### 6-4. Threshold calibration 절차
1. 4개 케이스에서 각 verify_structure 점수 분포 출력
2. 진짜 vs 가짜 후보의 score gap 확인
3. ACCEPT_THRESHOLD를 진짜 최저점과 가짜 최고점 사이로 조정
4. 옅은 멤브레인 케이스에서 분홍 anchor의 saturation threshold 조정

### 6-5. 실측 calibration 결과 (2026-05-08)

r2b4_15min의 단일 정상 카세트(부분 카세트와 분리된 케이스)를 ground
truth로 측정:

| 측정 항목 | 측정값 | 적용 상수 |
|----------|-------|-----------|
| 카세트 dimensions | 210w × 485h (aspect 2.30) | `CASSETTE_W_OVER_H = 1/2.30` |
| 분홍 영역 dimensions | 46w × 279h | `PINK_W_RANGE=(25,100), PINK_H_RANGE=(220,350)` |
| 분홍 height fraction | 0.575 (279/485) | `PINK_HEIGHT_FRAC = 0.58` |
| 분홍 center fraction | 0.593 | `PINK_CENTER_FRAC = 0.59` |
| 분홍 width fraction | 0.219 | (informational) |
| S 웰 search region V min | 103 | `DARK_HOLE_VAL_MAX = 150` (was 80) |
| S 웰 위치 fraction | ~0.93 of cassette H | `S_WELL_CENTER_FRAC = 0.93` |

**검증 결과**: 4개 테스트 케이스 (test_1, test_3, r2b4, r4b2) 12개
membrane 모두 정확히 crop. 카세트 검출 성공률 12/12 (100%) — 이전 33%
대비 크게 향상.

### 6-6. 설계 변경 (실측 후 조정)

원 설계 §3-7의 점수 체계 일부 수정:

- **3-hole landmark 제거**: 측정 결과 3-hole은 어두운 hole이 아니라
  옅은 분홍처럼 보이는 features. 그러나 strict pink anchor filter
  (PINK_MIN_AREA=2500, PINK_SAT_MIN=25)에서 이미 false positive로
  자동 reject되므로, 별도 landmark 검증 없이도 안전. 코드 단순화.
- **SCORE_PINK_DIMS**: 2 → 6 (strict filter 통과 자체가 강한 신호)
- **PENALTY_EDGE**: -2 → -8 (edge-truncated 부분 카세트 강력 차단)
- **HIGH_CONFIDENCE**: 8 → 9 (S웰 detection도 통과해야 high)

이로써 정상 카세트는 score 8 (low) 또는 11 (high)로 분류되며,
부분 카세트는 음수 score로 자동 제외됨.

### 6-7. S well 미작동 후속 결정 (2026-05-08)

실측 결과 `DARK_HOLE_VAL_MAX = 150`으로도 test_0506에서 S well이
0건 검출됨. 그러나 pink anchor만으로 12/12 (100%) 정확 검출 달성.

**결정**: S well 검출 함수와 fallback chain은 보존하되, scoring 재조정.

- **HIGH_CONFIDENCE**: 9 → **8**. Pink + band structure 통과
  (score 8) 자체로 high confidence 인정. S well은 bonus로 처리.
- **이유**: S well 검출은 추가 calibration 데이터(다양한 조명/카메라
  조건)가 필요한데 현재 1개 케이스 측정만 보유. 데이터 누적 후 추후
  threshold 재조정.
- **Fallback chain은 유지**: 옅은 농도 멤브레인이나 다른 카세트
  모델에서 pink anchor가 실패할 경우의 안전망.

## 7. Migration 경로

1. ~~**P3 (현재)**: `strip_detector_v2.py` 별도 파일로 prototype~~ ✅ 2026-05-08 완료
2. ~~**검증**: test_0506 26 파일 78 카세트 100% 검출~~ ✅ 완료
3. ~~**승격**: `strip_detector_v2.py` → `strip_detector.py`로 교체~~ ✅ 2026-05-08 완료
4. ~~**legacy 보존**: 기존 `strip_detector.py` → `strip_detector_legacy.py`로 백업~~ ✅ 완료

main.py 변경 없이 새 framework로 작동 확인 (test_0506 회귀 검증 통과).

### 7-1. 최종 검증 결과 (2026-05-08, 전체 데이터셋)

| 데이터셋 | 카세트 검출 | Pink anchor (high) | Outline fallback |
|---------|------------|-------------------|------------------|
| test_0506 (26 files, 78 cassettes) | **78/78 (100%)** | 78/78 (100%) | 0 |
| test (16 files, 48 cassettes) | **48/48 (100%)** | 48/48 (100%) | 0 |
| **Combined** | **126/126 (100%)** | **126/126** | **0** |

**개선 1 — Edge penalty 보정 (anchor-only 적용)**:
이전엔 derived cassette bbox가 이미지 가장자리에 클리핑되면 페널티
-8이 발동. test_0506의 3건 (test_4_15min C0, r2.26b5.33_20min C2,
r4b4_20min C2)이 영향. Pink anchor 자체가 edge에 닿을 때만 penalty
적용하도록 수정 → 모두 pink anchor + high confidence로 회복.

**개선 2 — Tall pink blob recovery**:
빨강/분홍 손글씨가 멤브레인 pink와 vertical morphology(75px)로 연결
되어 한 blob (h=652)으로 검출되는 케이스. test 폴더의 1건이 영향.
Blob h > PINK_H_RANGE[1] × 1.15 (=402) 일 때, 하단 285px (= canonical
membrane height) 영역만 재추출하여 anchor로 등록. 멤브레인은 항상
카세트 하단에 위치하므로 안전한 가정.

**개선 3 — Pink anchor에 한해 edge penalty 제거**:
Pink가 PINK_H_RANGE strict filter (220-350)를 통과하면 full-height
멤브레인이 보장됨. Edge column에 pink가 spillover하더라도 partial
cassette가 아님. test 폴더의 4건 → 0건으로 감소.

## 8. 미해결 / 향후 작업

- **T2 (anchor 기반 회전 보정)**: ±10° 이상 기울기가 빈번하면 추가
- **카세트 모델 다변화**: 현재 single-model 가정. 다른 제조사 추가 시 KitSpec 신규 instance 정의 (§9)
- **3 hole의 물리적 용도**: 박사도 미상. 다른 카세트 모델에서 패턴 변형 가능성 있음

## 9. Kit Specification (2026-05-11)

한 LFIA 카세트 모델의 **순수 물리 비율 (A 그룹)**을 단일 frozen
dataclass에 묶어, 다른 kit 모델 지원이나 일시 calibration이 한 곳에서
이루어지도록 정리. 이전엔 동일한 물리 사실이 `strip_detector.py`와
`band_analyzer.py` 두 모듈에 분산되어 있었음 (어디를 수정해야 하는지
모호).

### 9-1. 포함 범위

A 그룹 11개 필드만 포함 (`kit_spec.KitSpec`):

| 필드 | 의미 |
|------|------|
| `cassette_w_over_h` | 카세트 외곽 W/H |
| `membrane_y_frac` | (top, bot) — fallback fixed-fraction membrane crop |
| `membrane_x_pad_frac` | membrane crop horizontal padding |
| `pink_y_center_frac`, `pink_height_frac` | pink anchor 위치 |
| `s_well_y_center_frac`, `s_well_region_frac`, `s_well_x_range` | S-well 검색 영역 |
| `band_line_fracs` | (L1, L2, L3) y-fraction (membrane H 기준) |
| `band_gap_px_range`, `band_gap_ratio_range` | spacing 검증 범위 |

**제외 범위** (각 모듈에 유지):
- HSV 색역/조명 threshold (카메라·조명 의존)
- 픽셀-단위 size filter (`PINK_W_RANGE` 등; 해상도 의존)
- Algorithm robustness (`PEAK_STRENGTH_FRAC`, `BAND_FRACTION_MIN` 등)
- Verification scoring (`ACCEPT_THRESHOLD`, `PENALTY_*`)

### 9-2. Swap 패턴 — frozen + named + replace

```python
from kit_spec import LFIA_STANDARD, KitSpec
from dataclasses import replace

# 기본 사용
rois = process_tif(image, kit=LFIA_STANDARD)

# 일시 calibration
kit_b = replace(LFIA_STANDARD, pink_y_center_frac=0.62)
rois = process_tif(image, kit=kit_b)

# 새 카세트 모델
NEW_KIT = KitSpec(cassette_w_over_h=1/2.50, ...)
```

### 9-3. Function signature 영향

`kit` parameter는 top-level public 함수만 받음 (helper는 개별
field 받음 — signature가 깔끔해짐):

- `strip_detector.process_tif(..., kit=LFIA_STANDARD)`
- `strip_detector.detect_cassettes(..., kit=LFIA_STANDARD)`
- `strip_detector.visualize_detection(..., kit=LFIA_STANDARD)`
- `band_analyzer.analyze_membrane(..., kit=LFIA_STANDARD)`
- `band_analyzer.detect_lines(..., kit=LFIA_STANDARD)`
