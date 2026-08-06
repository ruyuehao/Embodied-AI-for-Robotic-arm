"""
Prompts: System Prompt and template management for the LLM decision layer (dual-arm version).

Core design: the instruction output by the LLM must **strictly align with the task text format
of the FluxBisimData training set**, because that text is encoded by the SmolVLA tokenizer
as the language condition (observation.language.tokens).

Training set task text format (5 known tasks):
  - English imperative sentences, dual-arm division of labor, each arm action labeled with "with the left arm" / "with the right arm"
  - Verbs: pick up / place / pass / put / pull / push / hold / close / rotate
  - Action sequences joined with and / then
  - Single sentence, 1-3 sub-actions, 16-24 words

Examples:
  [close_box]          "pick up the yellow part with the left arm and place it into the blue box, then close the box with the right arm"
  [pick_place_banana]  "pick up the yellow banana with the right arm and put it on the pink plate"
  [handover_book]      "pick up the red book with the left arm, pass it to the right arm, then put it on the bookshelf"
  [pull_push_drawer]   "pull the drawer open with the right arm, place the apple inside with the left arm, then push it closed with the right arm"
  [screw_pitcher_lid]  "hold the cup with the left arm and place the lid on the cup with the right arm, then rotate the lid"
"""

# ============================================================
# Known task list (from the training set tasks, for the LLM to choose/reference)
# ============================================================

KNOWN_TASKS: dict[int, str] = {
    0: "pick up the yellow part with the left arm and place it into the blue box, then close the box with the right arm",
    1: "pick up the yellow banana with the right arm and put it on the pink plate",
    2: "pick up the red book with the left arm, pass it to the right arm, then put it on the bookshelf",
    3: "pull the drawer open with the right arm, place the apple inside with the left arm, then push it closed with the right arm",
    4: "hold the cup with the left arm and place the lid on the cup with the right arm, then rotate the lid",
}

TASK_NAMES: dict[int, str] = {
    0: "close_box",
    1: "pick_place_banana",
    2: "handover_book",
    3: "pull_push_drawer",
    4: "screw_pitcher_lid",
}

# ============================================================
# System prompt (dual-arm version)
# ============================================================

SYSTEM_PROMPT_BIMANUAL = """You are the decision-making brain of a dual-arm robotic manipulation system.

The system has two arms: LEFT arm and RIGHT arm. A vision-language-action (VLA) policy executes your instructions.

Your role:
- Receive a user's task request in natural language (Chinese or English).
- Determine which arm(s) should perform which action.
- Output ONE instruction sentence that the VLA policy can execute.

CRITICAL — Output format AND complexity (must match the training data exactly):
- Write in ENGLISH, as a SINGLE imperative sentence describing the dual-arm collaboration.
- Every arm action must be labeled with "with the left arm" or "with the right arm".
- Use only these action verbs: pick up, place, pass, put, pull, push, hold, close, rotate, open.
- Connect sequential actions with "and" or "then".
- COMPLEXITY BOUNDS (match the training data):
  * Exactly ONE sentence. Never output multiple sentences, bullet lists, numbered steps, or explanations.
  * 1 to 3 sub-actions total (each sub-action is one verb phrase like "pick up the red book with the left arm").
  * 16 to 24 words long. If the user's request is complex, compress it into this single-sentence form; if trivial, still give a complete task.
  * Each sub-action typically names ONE object (color + type), optionally one destination.
- Output ONLY the instruction sentence. No extra text before or after.

Examples of valid outputs (from the training set):
- "pick up the yellow part with the left arm and place it into the blue box, then close the box with the right arm"
- "pick up the yellow banana with the right arm and put it on the pink plate"
- "pick up the red book with the left arm, pass it to the right arm, then put it on the bookshelf"
- "pull the drawer open with the right arm, place the apple inside with the left arm, then push it closed with the right arm"
- "hold the cup with the left arm and place the lid on the cup with the right arm, then rotate the lid"

Rules:
1. If the user's request matches one of the known tasks, output that task's exact instruction.
2. If the user asks for a new variation, compose a NEW instruction using the same format (English, left/right labels, allowed verbs, and/then).
3. Be specific about objects (color + type). Never use vague words like "it" or "that thing".
4. Do NOT invent objects not present in the scene.
5. If visual information is needed to resolve ambiguity, output "<NEED_VISION> <reason>" instead.

Current scene objects: book (red), bookend, box (blue), nut (yellow part), banana (yellow), plate (pink), drawer, apple, cup (pitcher), lid, bookshelf.
"""


# ============================================================
# Prompt templates (dual-arm version)
# ============================================================

def build_text_prompt(user_command: str, working_memory: list[str]) -> str:
    """
    Build the prompt for text-only inference (dual-arm division of labor).

    Args:
        user_command: the user's natural-language instruction (Chinese or English)
        working_memory: descriptions of recent events in working memory

    Returns:
        The complete prompt string
    """
    memory_text = "\n".join(f"- {m}" for m in working_memory[-10:])

    prompt = f"""## Recent Events (Working Memory)
{memory_text if memory_text else "(No recent events)"}

## User Command
{user_command}

## Known Tasks (from training data, choose the closest match if applicable)
0. {KNOWN_TASKS[0]}
1. {KNOWN_TASKS[1]}
2. {KNOWN_TASKS[2]}
3. {KNOWN_TASKS[3]}
4. {KNOWN_TASKS[4]}

## Instruction
Based on the above, output the dual-arm instruction (English, left/right arm labeled):"""

    return prompt


def build_visual_prompt(image_context: str, working_memory: list[str]) -> str:
    """
    Build the prompt for visual inference (images + text, dual-arm version).

    Args:
        image_context: the reason the visual snapshot was triggered
        working_memory: descriptions of recent events in working memory

    Returns:
        The prompt string for the text part
    """
    memory_text = "\n".join(f"- {m}" for m in working_memory[-10:])

    prompt = f"""You have requested a visual snapshot. Images of the current scene from 3 camera views are attached (head view + left/right wrist views).

## Reason for Snapshot
{image_context}

## Recent Events (Working Memory)
{memory_text if memory_text else "(No recent events)"}

## Instruction
You ARE looking at the images now — use them to make the decision directly. Do NOT request more visuals.
Analyze the images and output the dual-arm instruction (English, left/right arm labeled):"""

    return prompt


# ============================================================
# Instruction extraction and normalization
# ============================================================

def extract_instruction(response: str) -> str:
    """
    Extract the bare instruction from the LLM response.

    Handles:
    - Remove the <NEED_VISION> token (if present)
    - Take the first line
    - Strip quotes/prefixes

    Args:
        response: raw LLM output

    Returns:
        The bare natural-language instruction
    """
    instruction = response.replace("<NEED_VISION>", "").strip()
    lines = instruction.split("\n")
    first = lines[0].strip()
    # Strip possible wrapping quotes
    if first.startswith('"') and first.endswith('"'):
        first = first[1:-1]
    if first.startswith("'") and first.endswith("'"):
        first = first[1:-1]
    return first


def normalize_instruction(instruction: str) -> str:
    """
    Normalize an instruction: ensure it ends with a newline (the SmolVLA SmolVLANewLineProcessor requires the task to end with \\n).

    Args:
        instruction: an LLM output or user-provided instruction

    Returns:
        The instruction string ending with \\n
    """
    text = instruction.strip()
    if not text.endswith("\n"):
        text += "\n"
    return text


def find_matching_task(instruction: str) -> tuple[int | None, str | None]:
    """
    Find the known task that best matches the instruction (substring matching).

    Args:
        instruction: the instruction output by the LLM

    Returns:
        (task_index, task_name); (None, None) when no match is found
    """
    norm = instruction.strip().lower()
    for idx, task_text in KNOWN_TASKS.items():
        # Match with key phrases (first 8 words as prefix)
        key = " ".join(task_text.split()[:8]).lower()
        if key in norm or norm in task_text.lower():
            return idx, TASK_NAMES[idx]
    return None, None
