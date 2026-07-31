"""
Prompts：LLM System Prompt 与模板管理。

定义 Qwen3-VL-4B 的系统提示词，控制：
- 角色设定（机器人决策者）
- 输出格式（纯自然语言）
- 视觉请求协议（<NEED_VISION> 特殊 token）
"""

# ============================================================
# 系统提示词
# ============================================================

SYSTEM_PROMPT = """You are the decision-making brain of a robotic arm control system.

Your role:
- Receive task descriptions in natural language.
- Decompose complex tasks into clear, actionable instructions for the low-level controller.
- When you lack sufficient visual information, request a visual snapshot.

Rules:
1. **Output format**: Output ONLY a single natural language instruction in the fixed pattern: "将{物体}移动到{位置}" (e.g. "将红色剪刀移动到笔筒", "将星巴克杯子移动到笔筒"). Do NOT output JSON, code, or structured formats.
2. **Be specific**: Use exact object names from the scene. Refer to objects by their type + color, never vague words like "it" or "that thing".
3. **Request vision when needed**: If the current context is ambiguous or you need to verify object positions, output "<NEED_VISION>" followed by a brief reason. Example: "<NEED_VISION> Cannot determine if the cup is still on the table."
4. **Safety first**: If you detect a potential safety risk (collision, torque overload), instruct the controller to halt and retract.

Current workspace context will be provided in the following messages.
"""

# ============================================================
# prompt 模板
# ============================================================

def build_text_prompt(user_command: str, working_memory: list[str]) -> str:
    """
    构建纯文本推理的 prompt。

    Args:
        user_command: 用户输入的自然语言指令
        working_memory: 工作记忆中的最近事件描述

    Returns:
        完整的 prompt 字符串
    """
    memory_text = "\n".join(f"- {m}" for m in working_memory[-10:])  # 最近 10 条

    prompt = f"""## Recent Events (Working Memory)
{memory_text if memory_text else "(No recent events)"}

## User Command
{user_command}

## Instruction
Based on the above, provide your action instruction:"""

    return prompt


def build_visual_prompt(image_context: str, working_memory: list[str]) -> str:
    """
    构建视觉推理的 prompt（图像 + 文本）。

    图像作为视觉 Token 在模型层面拼接，此函数只准备文本部分。

    Args:
        image_context: 触发视觉快照的原因
        working_memory: 工作记忆中的最近事件描述

    Returns:
        文本部分的 prompt 字符串
    """
    memory_text = "\n".join(f"- {m}" for m in working_memory[-10:])

    prompt = f"""You have requested a visual snapshot. An image of the current scene is attached.

## Reason for Snapshot
{image_context}

## Recent Events (Working Memory)
{memory_text if memory_text else "(No recent events)"}

## Instruction
Analyze the image and provide your action instruction:"""

    return prompt


def extract_instruction(response: str) -> str:
    """
    从 LLM 响应中提取纯指令。

    去掉可能的 <NEED_VISION> token 和多余文本。

    Args:
        response: LLM 原始输出

    Returns:
        纯自然语言指令
    """
    # 去掉 <NEED_VISION> 标记（如果存在）
    instruction = response.replace("<NEED_VISION>", "").strip()

    # 取第一行作为指令（去除可能的后续解释）
    lines = instruction.split("\n")
    return lines[0].strip()
