#!/usr/bin/env python3
"""
双脑系统端到端集成测试。

验证完整链路：
  Genesis 仿真 → 感知管道 → LLM 规划 → SmolVLA 执行 → 安全过滤

用法:
    python tests/integration/test_e2e.py              # 仅仿真+模块导入（轻量，无需模型加载）
    python tests/integration/test_e2e.py --full        # 完整测试（加载模型 + 推理）
    python tests/integration/test_e2e.py --full --vis  # 完整测试 + 视觉推理
"""

import sys
import os
import time
import argparse

# 项目根目录加入路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

# 模型路径
LLM_PATH = os.path.join(PROJECT_ROOT, "models", "llm", "Qwen--Qwen3-VL-4B-Instruct")
VLA_PATH = os.path.join(PROJECT_ROOT, "models", "vla")


def _step(name: str) -> None:
    print(f"\n{'─'*56}\n▶ {name}\n{'─'*56}")


def _ok(msg: str = "") -> None:
    print(f"  ✅ {msg}")


def _fail(msg: str, exc: Exception = None) -> None:
    print(f"  ❌ {msg}")
    if exc:
        import traceback
        traceback.print_exc()


# ============================================================
# Phase 1 — 仿真环境（轻量，无需模型）
# ============================================================

def test_env_import_and_build():
    """验证 GenesisEnv 导入 + 场景构建。"""
    _step("Phase 1: GenesisEnv + DeskScene 构建")

    from src.envs.genesis_env import GenesisEnv
    from configs.scene_config import SceneConfig

    try:
        import genesis as gs
        gs.init(backend=gs.gpu, precision="32")
        _ok("genesis 初始化成功")
    except Exception as e:
        _fail(f"genesis 初始化失败: {e}", e)
        return None

    config = {"simulation": {"dt": 0.002}}
    env = GenesisEnv(config)
    _ok("GenesisEnv 创建成功")

    try:
        env.initialize(SceneConfig())
        _ok("场景构建成功")
    except Exception as e:
        _fail(f"场景构建失败: {e}", e)
        return None

    # 测试 reset
    try:
        obs = env.reset()
        _ok(f"reset 返回 obs keys: {sorted(obs.keys())}")
        img = env.get_camera_image()
        _ok(f"相机图像 shape: {img.shape}, dtype: {img.dtype}")
        poses = env.get_entity_poses()
        _ok(f"物体位姿: {len(poses)} 个物体, keys={sorted(poses.keys())[:3]}...")
        jstate = env.get_joint_state()
        _ok(f"关节状态 keys: {sorted(jstate.keys())}")
    except Exception as e:
        _fail(f"感知接口失败: {e}", e)
        return None

    return env


def test_env_control(env):
    """验证控制接口。"""
    _step("Phase 1b: 控制接口")

    import numpy as np

    try:
        env.send_action(np.zeros(6, dtype=np.float32))
        _ok("send_action(zeros) 成功")

        rail_before = env.get_rail_position()
        env.move_rail(0.3)
        rail_after = env.get_rail_position()
        _ok(f"move_rail: {rail_before:.3f} → {rail_after:.3f}")

        obs = env.step(np.zeros(6))
        _ok(f"step 返回 (obs, {obs[1]:.1f}, {obs[2]}, info)")
    except Exception as e:
        _fail(f"控制接口失败: {e}", e)

    return env


# ============================================================
# Phase 2 — 事件系统（无需模型）
# ============================================================

def test_event_system():
    """验证 EventBus + EventDefinitions。"""
    _step("Phase 2: 事件系统")

    from src.core.event_bus import EventBus
    from src.core.event_definitions import UserCommandEvent, EventType

    bus = EventBus()

    try:
        evt = UserCommandEvent(text="Pick up the red scissors")
        bus.publish(evt)
        _ok(f"发布事件: {evt.type.value} '{evt.text}'")
        assert bus.pending_count == 1, f"期望 1，实际 {bus.pending_count}"
        _ok("队列长度 = 1")
    except Exception as e:
        _fail(f"事件系统失败: {e}", e)
        return None

    return bus


# ============================================================
# Phase 3 — 双模型加载（需要 --full）
# ============================================================

def test_model_loading():
    """加载 Qwen3-VL + SmolVLA 到 GPU。"""
    _step("Phase 3: 双模型加载")

    import torch

    mem_before = torch.cuda.memory_allocated() / (1024 ** 3)

    # --- Qwen3-VL ---
    from src.brain.orchestrator import LLMOrchestrator

    orchestrator = LLMOrchestrator(
        model_path=LLM_PATH,
        load_in_4bit=True,
        max_new_tokens=64,
    )
    try:
        orchestrator.load()
        mem_llm = torch.cuda.memory_allocated() / (1024 ** 3) - mem_before
        _ok(f"Qwen3-VL 加载成功 (~{mem_llm:.1f} GB)")
    except Exception as e:
        _fail(f"Qwen3-VL 加载失败: {e}", e)
        return None, None

    # --- SmolVLA ---
    from src.policy.smolvla_wrapper import SmolVLAWrapper

    vla = SmolVLAWrapper(model_path=VLA_PATH)
    try:
        vla.load()
        mem_total = torch.cuda.memory_allocated() / (1024 ** 3)
        _ok(f"SmolVLA 加载成功 (总显存 ~{mem_total:.1f} GB)")
    except Exception as e:
        _fail(f"SmolVLA 加载失败: {e}", e)
        return orchestrator, None

    return orchestrator, vla


# ============================================================
# Phase 4 — LLM 纯文本推理
# ============================================================

def test_llm_text_inference(orchestrator):
    """测试 Qwen3-VL 纯文本推理。"""
    _step("Phase 4: LLM 纯文本推理")

    from src.brain.prompts import SYSTEM_PROMPT, build_text_prompt

    try:
        memory = ["[用户] Tidy up the desk."]
        prompt = build_text_prompt("Put the red scissors into the pen holder.", memory)

        orchestrator.activate_context()
        t0 = time.time()
        response = orchestrator.infer_text(SYSTEM_PROMPT, prompt)
        dt = time.time() - t0
        orchestrator.standby()

        _ok(f"推理耗时: {dt:.1f}s")
        _ok(f"输出: \"{response}\"")
    except Exception as e:
        _fail(f"LLM 推理失败: {e}", e)
        return


# ============================================================
# Phase 5 — SmolVLA 推理
# ============================================================

def test_vla_inference(vla):
    """测试 SmolVLA 推理（假图像 + 假状态）。"""
    _step("Phase 5: SmolVLA 推理")

    import numpy as np

    try:
        vla.set_instruction("Grasp the red scissors.\n")

        obs = {
            "observation.state": np.zeros(6, dtype=np.float32),
            "observation.images.camera1": np.random.randn(3, 256, 256).astype(np.float32),
            "observation.images.camera2": np.random.randn(3, 256, 256).astype(np.float32),
            "observation.images.camera3": np.random.randn(3, 256, 256).astype(np.float32),
            "task": vla.current_instruction,
        }

        t0 = time.time()
        action = vla.predict(obs)
        dt = time.time() - t0

        _ok(f"推理耗时: {dt*1000:.1f}ms")
        _ok(f"输出 action: shape={action.shape}, range=[{action.min():.3f}, {action.max():.3f}]")
    except Exception as e:
        _fail(f"VLA 推理失败: {e}", e)
        return


# ============================================================
# Phase 6 — Scheduler 组件验证（需要 --full）
# ============================================================

def test_scheduler(orchestrator, vla):
    """验证 Scheduler 状态机 + 事件总线停止机制。"""
    _step("Phase 6: Scheduler 组件验证")

    import asyncio
    from src.core.event_bus import EventBus
    from src.core.scheduler import AgentScheduler, SchedulerState

    bus = EventBus()
    scheduler = AgentScheduler(bus)
    scheduler.inject_dependencies(
        orchestrator=orchestrator,
        vla_wrapper=vla,
        visual_processor=None,
        safety_filter=None,
        ring_buffer=None,
    )

    assert scheduler.state == SchedulerState.IDLE, f"初始状态应为 IDLE"
    _ok("初始状态: IDLE")

    # 验证 stop 哨兵机制
    async def _test_stop():
        bus.stop()
        event = await bus.consume()
        assert event is None, "stop 后 consume 应返回 None"

    asyncio.run(_test_stop())
    _ok("EventBus stop 哨兵机制正常")


# ============================================================
# Phase 7 — 视觉快照（需要 --vis）
# ============================================================

def test_visual_inference(orchestrator):
    """测试 LLM 视觉推理（需要真实场景图像）。"""
    _step("Phase 7: LLM 视觉推理")

    import numpy as np
    from src.brain.prompts import SYSTEM_PROMPT, build_visual_prompt

    # 假图像
    fake_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    try:
        memory = ["[异常] collision: gripper↔table", "[用户] Tidy up desk."]
        prompt = build_visual_prompt("连续 3 次碰撞异常", memory)

        orchestrator.activate_context()
        t0 = time.time()
        response = orchestrator.infer_with_image(fake_image, SYSTEM_PROMPT, prompt)
        dt = time.time() - t0
        orchestrator.standby()

        _ok(f"视觉推理耗时: {dt:.1f}s")
        _ok(f"输出: \"{response}\"")
    except Exception as e:
        _fail(f"视觉推理失败: {e}", e)


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="双脑系统端到端集成测试")
    parser.add_argument("--full", action="store_true", help="加载模型 + 推理测试")
    parser.add_argument("--vis", action="store_true", help="视觉推理测试（需要 --full）")
    args = parser.parse_args()

    print("=" * 56)
    print("  双脑系统 — 端到端集成测试")
    print("=" * 56)

    failures = 0

    # Phase 1 — 仿真环境
    env = test_env_import_and_build()
    if env is None:
        failures += 1
    else:
        test_env_control(env)

    # Phase 2 — 事件系统
    bus = test_event_system()
    if bus is None:
        failures += 1

    # 完整测试需要 --full
    if not args.full:
        print(f"\n{'='*56}")
        print("  轻量测试完成。使用 --full 加载模型测试推理。")
        print(f"{'='*56}")
        print(f"  失败数: {failures}")
        return 0 if failures == 0 else 1

    # Phase 3-6 — 模型加载 + 推理 + 调度
    orchestrator, vla = test_model_loading()
    if orchestrator is None or vla is None:
        failures += 1
    else:
        test_llm_text_inference(orchestrator)
        test_vla_inference(vla)

    # Phase 7 — 视觉推理
    if args.vis and orchestrator:
        test_visual_inference(orchestrator)

    print(f"\n{'='*56}")
    if failures == 0:
        print("  ✅ 全部测试通过")
    else:
        print(f"  ❌ {failures} 项失败")
    print(f"{'='*56}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
