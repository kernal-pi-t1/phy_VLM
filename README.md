# TK — 전자제품 반품 물류 VLM 판정 모듈

Qwen-VL 기반으로 반품 물류 스테이션에서 물체의 파손 여부를 자동 판정하는 모듈입니다.

## 동작 방식

- **Input**: 물체의 다각도 이미지 (앞/옆/뒤 등 2~4장), 반품 물체 이름, 반품 사유 텍스트
- **Output**:
  - `RETURN_APPROVED` — 파손 없음 → 반품 가능
  - `RETURN_REJECTED` — 파손 있음 → 반품 불가

## 설치

```bash
pip install -r requirements.qwen-vl.txt
```

## 실행

```bash
python qwen_vl_test_simple.py
```
