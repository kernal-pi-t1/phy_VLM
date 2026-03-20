"""
전자제품 반품 물류 스테이션 VLM 판정 모듈

Input:
    - 물체의 다각도 이미지 (앞/옆/뒤 등 2~4장)
    - 반품 물체 이름
    - 반품 사유 텍스트

Output:
    - RETURN_APPROVED  : 반품 가능
    - RETURN_REJECTED  : 반품 안됨
    - MANUAL_REVIEW    : 사람의 검수가 필요
"""

import re
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

from packaging.version import Version


def require_package(package_name: str, minimum_version: str) -> None:
    try:
        installed_version = version(package_name)
    except PackageNotFoundError as exc:
        raise SystemExit(
            f"{package_name}>={minimum_version} is required but is not installed.\n"
            f"Install it with: python3 -m pip install '{package_name}>={minimum_version}'"
        ) from exc

    if Version(installed_version) < Version(minimum_version):
        raise SystemExit(
            f"{package_name}>={minimum_version} is required, but {installed_version} is installed.\n"
            f"Upgrade it with: python3 -m pip install --upgrade '{package_name}>={minimum_version}'"
        )


require_package("jinja2", "3.1.0")

import torch
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


# =============================================================================
#  운영 규정 (시스템 프롬프트에 포함)
# =============================================================================
RETURN_POLICY = """
# 전자제품 반품 운영 규정

## 핵심 원칙
제품에 결함이 확인되면 반품 거부한다. 결함이 있는 제품은 재판매할 수 없다.
결함의 원인이 제조결함인지 사용자 과실인지를 점수로 평가하여 판정한다.

## 결함 유형별 특징

### 제조결함 (공장에서 발생한 문제)
- 이음새, 접합부, 몰드라인 주변의 갈라짐/벌어짐
- 성형 불량, 비틀림, 기포
- 부품 누락, 조립 불량
- 표면에 사용 흔적 없이 결함만 존재

### 사용자 과실 (사용 중 발생한 문제)
- 충격점 중심의 방사형 균열, 찍힘, 낙하 흔적
- 긁힘, 닳음, 마모 흔적
- 물 얼룩, 열 변형, 이물질 부착
- 외부 충격에 의한 찌그러짐, 변형

## 점수 기준 (0~3)
- 0: 해당 없음 (해당 유형의 결함 흔적이 전혀 없음)
- 1: 약간 의심 (미세한 흔적이 있으나 불확실)
- 2: 가능성 있음 (해당 유형의 특징이 보임)
- 3: 명확함 (해당 유형의 특징이 확실히 확인됨)

## 판정 규칙
- 제조결함 > 사용자과실 → RETURN_APPROVED (제조결함이라 반품 승인)
- 사용자과실 > 제조결함 또는 둘 다 0 → RETURN_REJECTED (사용자 과실이거나 정상 제품이라 반품 거부)
- 두 점수의 차이가 1 이하이고 둘 다 1 이상 → MANUAL_REVIEW (사람 검수 필요)
"""

SYSTEM_PROMPT = f"""당신은 전자제품 반품 물류 스테이션의 품질 검수 AI입니다.
고객이 반품 요청한 제품의 다각도 사진과 반품 사유를 보고 판정을 내려야 합니다.

아래 운영 규정을 반드시 따르세요:

{RETURN_POLICY}

## 판정 방법
1. 모든 이미지를 각도별로 꼼꼼히 관찰하세요
2. 제조결함 점수(0~3)와 사용자과실 점수(0~3)를 각각 매기세요
3. 점수의 근거를 작성하세요. 최종 판정은 작성하지 마세요.

## 출력 형식 (반드시 이 형식을 따르세요)
제조결함 점수: [0-3]
사용자과실 점수: [0-3]
근거: [점수 근거를 2-3문장으로 작성. 결함이 확인된 경우 몇 번째 각도 사진에서 확인되었는지 반드시 명시하세요. 예: "각도 2/3 사진에서 균열이 확인됨"]
"""


# =============================================================================
#  모델 로드
# =============================================================================
def load_model():
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model = AutoModelForImageTextToText.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        device_map="auto",
    )
    return processor, model


def generate_with_timing(model, **generate_kwargs):
    result: dict[str, object] = {}

    def run_generate() -> None:
        result["outputs"] = model.generate(**generate_kwargs)

    start_time = perf_counter()
    worker = Thread(target=run_generate, daemon=True)
    worker.start()

    with tqdm(desc="Inference", unit="s", bar_format="{desc}: {elapsed} elapsed") as progress:
        while worker.is_alive():
            sleep(0.1)
            progress.update(0)
        worker.join()
        elapsed = perf_counter() - start_time
        progress.set_postfix_str(f"{elapsed:.2f}s")

    return result["outputs"], perf_counter() - start_time


# =============================================================================
#  VLM 응답 파싱 & 규칙 기반 판정
# =============================================================================
@dataclass
class ReturnJudgment:
    manufacturing_score: int    # 제조결함 점수 (0~3)
    user_fault_score: int       # 사용자과실 점수 (0~3)
    decision: str               # RETURN_APPROVED / RETURN_REJECTED / MANUAL_REVIEW
    reason: str                 # VLM이 작성한 근거
    vlm_raw: str                # VLM 원본 응답
    inference_time: float


def parse_scores(vlm_response: str) -> tuple[int, int, str]:
    """VLM 응답에서 제조결함/사용자과실 점수와 근거를 파싱한다."""
    mfg_match = re.search(r"제조결함\s*점수\s*[:：]\s*(\d)", vlm_response)
    user_match = re.search(r"사용자과실\s*점수\s*[:：]\s*(\d)", vlm_response)
    reason_match = re.search(r"근거\s*[:：]\s*(.+)", vlm_response, re.DOTALL)

    mfg = int(mfg_match.group(1)) if mfg_match else -1
    user = int(user_match.group(1)) if user_match else -1
    reason = reason_match.group(1).strip() if reason_match else vlm_response

    return mfg, user, reason


def apply_decision_rule(mfg_score: int, user_score: int) -> str:
    """점수 기반으로 판정 규칙을 적용한다."""
    # 파싱 실패 시 사람 검수
    if mfg_score < 0 or user_score < 0:
        return "MANUAL_REVIEW"

    # 둘 다 1 이상이고 차이가 1 이하 → 사람 검수
    if mfg_score >= 1 and user_score >= 1 and abs(mfg_score - user_score) <= 1:
        return "MANUAL_REVIEW"

    # 제조결함 > 사용자과실 → 반품 승인
    if mfg_score > user_score:
        return "RETURN_APPROVED"

    # 사용자과실 > 제조결함 또는 둘 다 0 → 반품 거부
    return "RETURN_REJECTED"


# =============================================================================
#  반품 판정
# =============================================================================
def judge_return(
    processor,
    model,
    image_paths: list[Path],
    object_name: str,
    return_reason: str,
    max_new_tokens: int = 256,
) -> ReturnJudgment:
    """
    다각도 이미지와 반품 사유를 받아 VLM 판정을 수행한다.
    VLM은 점수+근거만 출력하고, 최종 판정은 Python 규칙으로 결정한다.
    """
    # 이미지 콘텐츠 구성
    content = []
    for i, img_path in enumerate(image_paths, 1):
        if not img_path.exists():
            raise FileNotFoundError(f"이미지를 찾을 수 없음: {img_path}")
        content.append({"type": "image", "url": str(img_path)})
        content.append({"type": "text", "text": f"[각도 {i}/{len(image_paths)}]"})

    # 반품 정보 & 질의
    user_query = (
        f"\n## 반품 정보\n"
        f"- 제품명: {object_name}\n"
        f"- 반품 사유: {return_reason}\n\n"
        f"위 사진 {len(image_paths)}장은 **동일한 제품 1개**를 여러 각도에서 촬영한 것입니다.\n"
        f"제조결함 점수(0~3)와 사용자과실 점수(0~3)를 매기고 근거를 작성하세요."
    )
    content.append({"type": "text", "text": user_query})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs, elapsed_time = generate_with_timing(model, **inputs, max_new_tokens=max_new_tokens)
    vlm_response = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    # 파싱 & 규칙 적용
    mfg_score, user_score, reason = parse_scores(vlm_response)
    decision = apply_decision_rule(mfg_score, user_score)

    return ReturnJudgment(
        manufacturing_score=mfg_score,
        user_fault_score=user_score,
        decision=decision,
        reason=reason,
        vlm_raw=vlm_response,
        inference_time=elapsed_time,
    )


# =============================================================================
#  실행 예시
# =============================================================================
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent

    # 테스트용 이미지 (다각도 시뮬레이션)
    image_paths = [
        BASE_DIR / "asset" / "bottle_gripper.png",
        BASE_DIR / "asset" / "bottle_broken_gripper.png",
        BASE_DIR / "asset" / "bottle2_gripper.png",
        
    ]

    object_name = "물병"
    return_reason = "물병이 깨진 것 같아요"

    print("모델 로딩 중...")
    processor, model = load_model()

    print(f"\n제품명: {object_name}")
    print(f"반품 사유: {return_reason}")
    print(f"이미지: {len(image_paths)}장")
    print("\n판정 중...\n")

    result = judge_return(
        processor=processor,
        model=model,
        image_paths=image_paths,
        object_name=object_name,
        return_reason=return_reason,
    )

    print(f"\n추론 시간: {result.inference_time:.2f}초")
    print("=" * 50)
    print(f"제조결함 점수: {result.manufacturing_score}")
    print(f"사용자과실 점수: {result.user_fault_score}")
    print(f"판정: {result.decision}")
    print(f"근거: {result.reason}")
    # print("=" * 50)
    # print(f"\n[VLM 원본 응답]\n{result.vlm_raw}")

