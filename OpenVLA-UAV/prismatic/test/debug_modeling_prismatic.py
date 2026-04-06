from pathlib import Path
import sys
import inspect

import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticProcessor


def register_openvla_to_hf():
    try:
        AutoConfig.register("openvla", OpenVLAConfig)
    except ValueError:
        pass
    try:
        AutoImageProcessor.register(OpenVLAConfig, PrismaticProcessor)
    except ValueError:
        pass
    try:
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    except ValueError:
        pass
    try:
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    except ValueError:
        pass


def test_parse_only():
    print("\n=== test_parse_only ===")
    print("local OpenVLAForActionPrediction source:", inspect.getsourcefile(OpenVLAForActionPrediction))
    texts = [
        "51 49 49 52",
        "0 0 0 0",
        "98 98 98 98",
        "49 49 49 49",
    ]

    for text in texts:
        bins = OpenVLAForActionPrediction._parse_action_text(text)
        actions = OpenVLAForActionPrediction._dequantize_action(bins)
        print("input text:", repr(text))
        print("parsed bins:", bins, bins.dtype, bins.shape)
        print("dequantized actions:", actions)
        print("-" * 60)


def test_parse_errors():
    print("\n=== test_parse_errors ===")
    bad_texts = [
        "51 49 49",
        "51 aa 49 52",
        "120 49 49 52",
    ]

    for text in bad_texts:
        try:
            OpenVLAForActionPrediction._parse_action_text(text)
            print(f"unexpected success: {text!r}")
        except Exception as exc:
            print(f"expected failure: {text!r} -> {type(exc).__name__}: {exc}")


def build_inputs(processor, prompt: str, image_path: str, device: torch.device):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(prompt, image, return_tensors="pt")

    # Keep token tensors as integer types; only cast pixel values to bf16.
    inputs = {k: v.to(device) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    return inputs


def test_predict_action(model_path: str, image_path: str, device: str = "cuda:0"):
    print("\n=== test_predict_action ===")
    register_openvla_to_hf()

    device = torch.device(device)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to(device)
    model.eval()
    print("loaded model class:", model.__class__)
    print("loaded model source:", inspect.getsourcefile(model.__class__))

    proprio = [0.0, 0.0, 0.0, 0.0]
    proprio_str = ",".join(str(round(x, 1)) for x in proprio)
    instruction = "approach the streetlight from the right side"
    prompt = f"In: Current State: {proprio_str}, What action should the uav take to {instruction}?\nOut:"

    print("model_path:", model_path)
    print("image_path:", image_path)
    print("prompt:", prompt)

    inputs = build_inputs(processor, prompt, image_path, device)

    with torch.inference_mode():
        pred_action = model.predict_action(
            **inputs,
            unnorm_key="sim",
            tokenizer=processor.tokenizer,
            do_sample=False,
        )

    print("final predicted action:", pred_action)


if __name__ == "__main__":
    MODEL_PATH = r"/home/Newdisk/wzq/UAV-Flow-main/model"
    IMAGE_PATH = r"./debug.jpg"

    # test_parse_only()
    # test_parse_errors()

    # Fill in MODEL_PATH and IMAGE_PATH, then uncomment:
    test_predict_action(MODEL_PATH, IMAGE_PATH)
