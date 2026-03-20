"""
전자제품 반품 물류 스테이션 VLM 판정 모듈 (경량 버전 - 3B AWQ)

Input:
    - 물체의 다각도 이미지 (앞/옆/뒤 등 2~4장)
    - 반품 물체 이름
    - 반품 사유 텍스트

Output:
    - RETURN_APPROVED  : 파손 없음 → 반품 가능
    - RETURN_REJECTED  : 파손 있음 → 반품 안됨
    - MANUAL_REVIEW    : 애매함 → 사람 검수 필요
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


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# =============================================================================
#  시스템 프롬프트
# =============================================================================
SYSTEM_PROMPT = """당신은 전자제품 반품 물류 스테이션의 품질 검수 AI입니다.
고객이 반품 요청한 제품의 다각도 사진과 반품 사유를 보고 파손 여부만 판단하세요.

## 규칙
- 파손(깨짐, 찌그러짐, 균열, 변형, 긁힘, 부품 누락 등)이 하나라도 보이면 → 파손 있음
- 모든 각도에서 파손이 전혀 보이지 않으면 → 파손 없음
- 파손 여부를 판단하기 어려우면 → 애매함

## 출력 형식 (반드시 이 형식을 따르세요)
파손 여부: [있음 / 없음 / 애매함]
근거: [2-3문장으로 작성. 파손이 확인된 경우 몇 번째 각도 사진에서 확인되었는지 명시. 예: "각도 2/3 사진에서 균열이 확인됨"]
"""


# =============================================================================
#  모델 로드
# =============================================================================
def load_model():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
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
#  VLM 응답 파싱 & 판정
# =============================================================================
@dataclass
class ReturnJudgment:
    damage_status: str          # 있음 / 없음 / 애매함
    decision: str               # RETURN_APPROVED / RETURN_REJECTED / MANUAL_REVIEW
    reason: str                 # VLM이 작성한 근거
    vlm_raw: str                # VLM 원본 응답
    inference_time: float


def parse_response(vlm_response: str) -> tuple[str, str]:
    """VLM 응답에서 파손 여부와 근거를 파싱한다."""
    damage_match = re.search(r"파손\s*여부\s*[:：]\s*(있음|없음|애매함)", vlm_response)
    reason_match = re.search(r"근거\s*[:：]\s*(.+)", vlm_response, re.DOTALL)

    status = damage_match.group(1) if damage_match else "애매함"
    reason = reason_match.group(1).strip() if reason_match else vlm_response

    return status, reason


def apply_decision_rule(damage_status: str) -> str:
    """파손 여부 → 판정"""
    if damage_status == "없음":
        return "RETURN_APPROVED"
    if damage_status == "있음":
        return "RETURN_REJECTED"
    return "MANUAL_REVIEW"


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
    파손 있음 → RETURN_REJECTED, 파손 없음 → RETURN_APPROVED, 애매함 → MANUAL_REVIEW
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
        f"제품에 파손이 있는지 판단하세요."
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

    # 파싱 & 판정
    status, reason = parse_response(vlm_response)
    decision = apply_decision_rule(status)

    return ReturnJudgment(
        damage_status=status,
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

    print(f"모델 로딩 중... ({MODEL_ID})")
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
    print(f"파손 여부: {result.damage_status}")
    print(f"판정: {result.decision}")
    print(f"근거: {result.reason}")
