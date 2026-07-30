#!/usr/bin/env python3
"""
环境检查 + 双模型加载验证脚本。

用法：
    python check_and_load.py            # 仅环境检查
    python check_and_load.py --load     # 环境检查 + 加载两个模型
    python check_and_load.py --load --infer  # 加载 + 推理验证
"""

import sys
import os
import time
import argparse

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LLM_PATH = os.path.join(PROJECT_ROOT, "models", "llm", "Qwen--Qwen3-VL-4B-Instruct")
VLA_PATH = os.path.join(PROJECT_ROOT, "models", "vla")


def check_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def check_status(ok: bool, msg: str) -> bool:
    status = "✅" if ok else "❌"
    print(f"  {status} {msg}")
    return ok


# ============================================================
# 1. 基础环境检查
# ============================================================

def check_python() -> bool:
    check_section("1. Python 版本")
    v = sys.version_info
    return check_status(v.major == 3 and v.minor >= 10,
                        f"Python {v.major}.{v.minor}.{v.micro} (需要 ≥3.10)")


def check_pytorch() -> bool:
    check_section("2. PyTorch + GPU")
    try:
        import torch
        ver = torch.__version__
        ok = check_status(True, f"PyTorch {ver}")

        cuda_avail = torch.cuda.is_available()
        ok &= check_status(cuda_avail, "CUDA/ROCm 可用")

        if cuda_avail:
            count = torch.cuda.device_count()
            for i in range(count):
                name = torch.cuda.get_device_name(i)
                props = torch.cuda.get_device_properties(i)
                # ROCm 兼容：total_memory vs total_mem
                mem_bytes = getattr(props, "total_memory",
                                    getattr(props, "total_mem", 0))
                mem_gb = mem_bytes / (1024**3)
                ok &= check_status(True, f"  GPU[{i}]: {name} ({mem_gb:.1f} GB)")

            # 检查显存是否 ≥ 24GB
            total_gb = sum(
                getattr(torch.cuda.get_device_properties(i), "total_memory",
                        getattr(torch.cuda.get_device_properties(i), "total_mem", 0))
                for i in range(count)
            ) / (1024**3)
            ok &= check_status(total_gb >= 24,
                               f"总显存: {total_gb:.1f} GB (需要 ≥24 GB)")
        return ok
    except ImportError:
        return check_status(False, "PyTorch 未安装！请先安装")
    except Exception as e:
        return check_status(False, f"PyTorch 检查异常: {e}")


def check_dependencies() -> bool:
    check_section("3. 依赖库")
    ok = True

    for lib, import_name in [
        ("transformers", "transformers"),
        ("bitsandbytes (可选, 用于4bit量化)", "bitsandbytes"),
        ("accelerate", "accelerate"),
        ("PIL (Pillow)", "PIL"),
        ("numpy", "numpy"),
        ("cv2 (opencv)", "cv2"),
    ]:
        try:
            __import__(import_name)
            ok &= check_status(True, f"{lib} 已安装")
        except ImportError:
            if "可选" in lib:
                ok &= check_status(True, f"{lib} (将使用 bfloat16 替代)")
            else:
                ok &= check_status(False, f"{lib} 未安装")

    # LeRobot 单独检查（不是必需的，但需要时得有）
    try:
        import lerobot
        ok &= check_status(True, f"lerobot {lerobot.__version__}")
    except ImportError:
        ok &= check_status(False, "lerobot 未安装（加载 SmolVLA 需要）")

    return ok


def check_model_files() -> bool:
    check_section("4. 模型文件")
    ok = True

    # Qwen3-VL-4B
    ok &= check_status(os.path.isdir(LLM_PATH), f"LLM 目录: {LLM_PATH}")
    if os.path.isdir(LLM_PATH):
        required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        for f in required:
            exists = os.path.exists(os.path.join(LLM_PATH, f))
            ok &= check_status(exists, f"  {f}")
        # 检查 safetensors
        import glob
        safetensors = glob.glob(os.path.join(LLM_PATH, "*.safetensors"))
        ok &= check_status(len(safetensors) > 0,
                           f"  safetensors: {len(safetensors)} 个文件")

    # SmolVLA
    ok &= check_status(os.path.isdir(VLA_PATH), f"VLA 目录: {VLA_PATH}")
    if os.path.isdir(VLA_PATH):
        required = ["config.json", "model.safetensors"]
        for f in required:
            exists = os.path.exists(os.path.join(VLA_PATH, f))
            ok &= check_status(exists, f"  {f}")

    return ok


# ============================================================
# 2. 模型加载
# ============================================================

def load_qwen3_vl() -> bool:
    """加载 Qwen3-VL-4B。优先 4-bit 量化，不可用时回退 bfloat16。"""
    check_section("5. 加载 Qwen3-VL-4B-Instruct")

    import torch

    # 检测 bitsandbytes 可用性
    try:
        import bitsandbytes as bnb
        bnb_avail = True
    except ImportError:
        bnb_avail = False

    if bnb_avail:
        print("  使用 bitsandbytes NF4 量化加载 (预计 ~4-5GB)")
        load_kwargs = {
            "load_in_4bit": True,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }
    else:
        print("  bitsandbytes 不可用，使用 bfloat16 全精度加载 (预计 ~8GB)")
        print("  在 24GB 显存下仍安全：8GB(LLM) + 2GB(VLA) = 10GB ≤ 12GB 预算")
        load_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }

    try:
        import torch
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

        t0 = time.time()

        print("  正在加载 processor...")
        processor = AutoProcessor.from_pretrained(LLM_PATH, trust_remote_code=True)
        print(f"  Processor 加载完成: {type(processor).__name__}")

        print("  正在加载模型...")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            LLM_PATH,
            **load_kwargs,
        )
        load_time = time.time() - t0

        mem_used = torch.cuda.memory_allocated() / (1024**3)
        mem_reserved = torch.cuda.memory_reserved() / (1024**3)

        print(f"  加载耗时: {load_time:.1f}s")
        print(f"  显存占用: {mem_used:.2f} GB (reserved: {mem_reserved:.2f} GB)")
        print(f"  模型参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

        # 验证推理
        print("  正在测试纯文本推理...")
        messages = [
            {"role": "system", "content": "You are a robotic arm controller. Output only natural language instructions."},
            {"role": "user", "content": "Pick up the red cube on the table."},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=32, temperature=0.3, do_sample=False)

        response = processor.decode(outputs[0], skip_special_tokens=True)
        # 取 assistant 回复部分
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()

        print(f"  LLM 输出: \"{response}\"")

        del outputs, inputs
        torch.cuda.empty_cache()

        return True, model, processor, mem_used

    except Exception as e:
        check_status(False, f"加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None, None, 0


def load_smolvla():
    """加载 SmolVLA base 模型。"""
    check_section("6. 加载 SmolVLA base")

    try:
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        t0 = time.time()

        print("  正在加载 SmolVLA policy...")
        policy = SmolVLAPolicy.from_pretrained(VLA_PATH)
        policy.to("cuda")

        load_time = time.time() - t0
        mem_used = torch.cuda.memory_allocated() / (1024**3)

        print(f"  加载耗时: {load_time:.1f}s")
        print(f"  当前显存占用: {mem_used:.2f} GB")

        # 构造一个 observation 测试推理
        print("  正在测试推理...")
        import numpy as np

        # 手动 tokenize task（模拟 LeRobot preprocessing pipeline）
        from transformers import AutoTokenizer
        vlm_name = policy.config.vlm_model_name  # "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(vlm_name)
        task_text = "Pick up the red cube.\n"  # SmolVLA 要求 \n 结尾
        tokens = tokenizer(
            task_text,
            max_length=48,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        obs = {
            "observation.state": torch.from_numpy(
                np.zeros(6, dtype=np.float32)
            ).unsqueeze(0).to("cuda"),
            "observation.images.camera1": torch.randn(1, 3, 256, 256, device="cuda"),
            "observation.images.camera2": torch.randn(1, 3, 256, 256, device="cuda"),
            "observation.images.camera3": torch.randn(1, 3, 256, 256, device="cuda"),
            "observation.language.tokens": tokens["input_ids"].to("cuda"),
            "observation.language.attention_mask": tokens["attention_mask"].to(dtype=torch.bool, device="cuda"),
        }

        with torch.no_grad():
            action = policy.select_action(obs)

        print(f"  推理输出 shape: {action.shape}")
        print(f"  推理输出: {action[0, :3].cpu().numpy()}...")

        return True, policy, mem_used

    except ImportError as e:
        check_status(False, f"导入失败: {e}")
        return False, None, 0
    except Exception as e:
        check_status(False, f"加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None, 0


def load_both():
    """同时加载两个模型，验证常驻共存。"""
    check_section("7. 双模型常驻共存验证")

    import torch

    mem_before = torch.cuda.memory_allocated() / (1024**3)

    ok_llm, model, processor, mem_llm = load_qwen3_vl()
    if not ok_llm:
        print("\n  ❌ Qwen3-VL 加载失败，跳过 SmolVLA 加载")
        return

    ok_vla, policy, mem_vla = load_smolvla()
    if not ok_vla:
        print("\n  ⚠️ SmolVLA 加载失败，但 Qwen3-VL 已常驻 GPU")

    mem_total = torch.cuda.memory_allocated() / (1024**3)

    print(f"\n  总显存占用: {mem_total:.2f} GB")
    print(f"  Qwen3-VL 占用: {mem_llm:.2f} GB")
    if ok_vla:
        print(f"  SmolVLA 占用: {mem_vla:.2f} GB")

    if mem_total <= 12:
        check_status(True, f"总显存 {mem_total:.1f} GB ≤ 12 GB ✅")
    elif mem_total <= 22:
        check_status(True, f"总显存 {mem_total:.1f} GB ≤ 22 GB (含 KV Cache 余量) ✅")
    else:
        check_status(False, f"总显存 {mem_total:.1f} GB 超过预期！")

    return ok_llm and ok_vla


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="双脑系统环境检查与模型加载验证")
    parser.add_argument("--load", action="store_true", help="加载两个模型到 GPU")
    parser.add_argument("--infer", action="store_true", help="加载后进行推理验证")
    parser.add_argument("--both", action="store_true", help="同时加载两个模型验证常驻共存")
    args = parser.parse_args()

    print("=" * 60)
    print("  SmolVLA + Qwen3-VL-4B 双脑系统 — 环境检查")
    print("=" * 60)

    ok = True
    ok &= check_python()
    ok &= check_pytorch()
    ok &= check_dependencies()
    ok &= check_model_files()

    if not ok:
        print(f"\n{'='*60}")
        print("  ⚠️  环境检查未通过，请先修复上述问题")
        print(f"{'='*60}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("  ✅ 环境检查全部通过")
    print(f"{'='*60}")

    if args.both:
        load_both()
    elif args.load:
        ok_llm, model, processor, _ = load_qwen3_vl()
        if ok_llm:
            ok_vla, policy, _ = load_smolvla()
    elif args.infer:
        # 加载 + 推理
        ok_llm, model, processor, _ = load_qwen3_vl()
        if ok_llm:
            ok_vla, policy, _ = load_smolvla()
    else:
        print("\n  跳过模型加载（使用 --load / --both / --infer 加载）")


if __name__ == "__main__":
    main()
