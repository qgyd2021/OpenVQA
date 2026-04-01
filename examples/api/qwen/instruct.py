#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
"""
import argparse
import os
import sys

pwd = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(pwd, "../../../"))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
import torch
from project_settings import project_path, temp_directory


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_model_name_or_path",
        default="Qwen/Qwen3-VL-2B-Instruct",
        type=str
    )
    parser.add_argument(
        "--model_cache_dir",
        default=(temp_directory / "hub_models").as_posix(),
        type=str,
    )
    args = parser.parse_args()
    return args


def main():
    args = get_args()

    torch.manual_seed(1234)

    model: Qwen3VLForConditionalGeneration = Qwen3VLForConditionalGeneration.from_pretrained(
        args.pretrained_model_name_or_path,
        dtype="auto",
        device_map="auto",
        cache_dir=args.model_cache_dir,
    )
    processor: Qwen3VLProcessor = AutoProcessor.from_pretrained(
        args.pretrained_model_name_or_path,
        cache_dir=args.model_cache_dir,
    )

    print(f"type: {type(model)}")
    print(f"type: {type(processor)}")

    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {
    #                 "type": "image",
    #                 "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
    #             },
    #             {"type": "text", "text": "Describe this image."},
    #         ],
    #     }
    # ]

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": (project_path / "data/images/keyboard/pattern2/keyboard1.jpg").as_posix(),
                },
                {"type": "text", "text": "图中键盘上的键帽是透明的吗."},
            ],
        }
    ]

    inputs: torch.Tensor = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    print(output_text)
    return


if __name__ == "__main__":
    main()
