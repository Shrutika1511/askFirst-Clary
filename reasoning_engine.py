"""
AskFirst Reasoning Engine
Uses OpenRouter API (free).
"""

import json
import re
import os
from datetime import datetime
from typing import Generator


# ─────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────

def load_dataset(path: str = "data.json") -> dict:
    with open(path) as f:
        return json.load(f)


def get_user_ids(dataset: dict) -> list:
    return [u["user_id"] for u in dataset["users"]]


def get_user(dataset: dict, user_id: str):
    for u in dataset["users"]:
        if u["user_id"] == user_id:
            return u
    return None


# ─────────────────────────────────────────────
# 2.  CONTEXT MANAGEMENT
# ─────────────────────────────────────────────

def _week_num(base: datetime, ts: datetime) -> int:
    delta = (ts - base).days
    return max(1, delta // 7 + 1)


def format_user_history(user: dict) -> str:
    sessions = sorted(user["conversations"], key=lambda s: s["timestamp"])
    if not sessions:
        return ""

    base = datetime.fromisoformat(sessions[0]["timestamp"])
    lines = [
        f"USER: {user['user_id']} | Name: {user['name']} | "
        f"Profile: {user.get('age', '?')}y {user.get('gender', '?')} "
        f"| Occupation: {user.get('occupation', 'unknown')}",
        "=" * 70,
    ]

    for s in sessions:
        ts = datetime.fromisoformat(s["timestamp"])
        wk = _week_num(base, ts)
        sid = s["session_id"].split("_")[-1]
        date_str = ts.strftime("%b %d, %Y %I:%M %p")
        tags = ", ".join(s.get("tags", []))

        lines.append(f"\n[{sid}] Week {wk} — {date_str}")
        lines.append(f"  USER REPORTS : {s.get('user_message', '').strip()}")
        if s.get("user_followup", "").strip():
            lines.append(f"  USER FOLLOWUP: {s.get('user_followup', '').strip()}")
        if s.get("clary_response", "").strip():
            lines.append(f"  CLARY RESPONSE: {s.get('clary_response', '').strip()}")
        lines.append(f"  TAGS: [{tags}]")

    return "\n".join(lines)


def build_full_context(dataset: dict) -> str:
    blocks = []
    for user in dataset["users"]:
        blocks.append(format_user_history(user))
    return "\n\n" + ("─" * 70 + "\n\n").join(blocks)


# ─────────────────────────────────────────────
# 3.  PROMPTS
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are Clary, the AI reasoning core of Ask First — a health clarity platform.

Your job is to analyse a user's full conversation history and surface hidden health patterns. You are NOT a chatbot giving general advice. You are a reasoning engine performing causal, temporal analysis.

RULES:
1. Reason across time. A symptom appearing 6 weeks after a dietary change means something very different from one appearing simultaneously. Say HOW MANY WEEKS separated the events.
2. Do NOT retrieve keywords. Explain WHY the connection is real, citing session IDs and timestamps.
3. Assign confidence (very_high / high / medium / low) with a one-line justification.
4. Show your reasoning trace — what you considered and ruled out before reaching each conclusion.
5. If two events are correlated but causal direction is unclear, say so.
6. Output MUST be valid JSON only. No markdown, no prose outside JSON.

JSON OUTPUT SCHEMA:
{
  "user_id": "...",
  "analysis_timestamp": "...",
  "reasoning_trace": "A paragraph describing what the model examined and ruled out",
  "patterns": [
    {
      "pattern_id": "Px",
      "title": "Short causal title",
      "sessions_involved": ["S01", "S04"],
      "cause": "What caused or preceded the symptom",
      "effect": "The symptom or outcome",
      "temporal_gap_weeks": "How many weeks between cause onset and effect",
      "temporal_logic": "Multi-sentence explanation of the time-aware reasoning",
      "confidence": "very_high | high | medium | low",
      "confidence_justification": "One line: what makes this a real connection not coincidence",
      "contradicting_evidence": "Any sessions that do NOT fit the pattern — or none found"
    }
  ]
}"""


PATTERN_DETECTION_PROMPT = """Below is the complete health conversation history for one or more users.

{context}

─────────────────────────────────────────────────────
TASK: Detect ALL meaningful health patterns. Look especially for:
- Symptoms that appear X weeks after a lifestyle/diet change
- Symptoms that recur in specific contexts (stress, deadlines, late eating)
- Dose-response relationships (more dairy = worse acne; less dairy = clearer skin)
- Cascading effects (one root cause leading to multiple downstream symptoms over time)
- Patterns that hold across multiple months
- Negative confirmations: sessions where the trigger was absent AND the symptom was also absent

For EACH pattern:
1. Identify the cause and effect
2. Calculate temporal gap in weeks using the Week N labels
3. Check for contradicting sessions
4. Assign confidence

Return ONLY valid JSON. No prose outside JSON. No markdown code fences.
"""

CHAT_SYSTEM_PROMPT = """You are Clary, the AI health companion of Ask First.

You have access to this user's full health history below. Answer questions conversationally but with precise temporal reasoning. When referencing events, always cite the session ID and week number.

If the user asks about patterns, explain them in plain language as if you are a knowledgeable friend, not a medical report.

USER HISTORY:
{history}
"""


# ─────────────────────────────────────────────
# 4.  OPENROUTER API CALLS (streaming)
# ─────────────────────────────────────────────

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free models on OpenRouter — tries each one in order
FREE_MODELS = [
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]


def _get_api_key():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY not set.\n"
            "Please run in terminal:\n"
            "$env:OPENROUTER_API_KEY='sk-or-your-key-here'"
        )
    return api_key


def _call_openrouter(messages: list, max_tokens: int = 4096) -> Generator:
    """
    Call OpenRouter API with streaming.
    Tries free models in order until one works.
    """
    import urllib.request
    import urllib.error

    api_key = _get_api_key()
    last_error = None

    for model in FREE_MODELS:
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": True,
        }).encode("utf-8")

        req = urllib.request.Request(
            OPENROUTER_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "AskFirst Clary",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                got_content = False
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    try:
                        data = json.loads(line)
                        delta = data["choices"][0]["delta"].get("content", "")
                        if delta:
                            got_content = True
                            yield delta
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                if got_content:
                    return  # success — stop trying other models

        except urllib.error.HTTPError as e:
            last_error = f"Model {model} failed: HTTP {e.code}"
            continue
        except Exception as e:
            last_error = f"Model {model} failed: {str(e)}"
            continue

    # All models failed
    raise RuntimeError(
        f"All free models failed. Last error: {last_error}\n\n"
        "Please check your API key at https://openrouter.ai/keys\n"
        "And check your credits at https://openrouter.ai/credits"
    )


def detect_patterns_stream(user_history: str) -> Generator:
    prompt = PATTERN_DETECTION_PROMPT.format(context=user_history)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    yield from _call_openrouter(messages, max_tokens=4096)


def detect_all_patterns_stream(full_context: str) -> Generator:
    prompt = (
        PATTERN_DETECTION_PROMPT.format(context=full_context)
        + "\n\nReturn a JSON array where each element follows the schema for one user_id."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    yield from _call_openrouter(messages, max_tokens=8192)


def chat_with_user_stream(
    user_history: str,
    conversation: list,
    user_message: str,
) -> Generator:
    system = CHAT_SYSTEM_PROMPT.format(history=user_history)
    messages = [{"role": "system", "content": system}]
    for msg in conversation:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})
    yield from _call_openrouter(messages, max_tokens=2048)


# ─────────────────────────────────────────────
# 5.  JSON EXTRACTION HELPER
# ─────────────────────────────────────────────

def extract_json(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for start_char, end_char in [("[", "]"), ("{", "}")]:
        start = raw.find(start_char)
        end = raw.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start: end + 1])
            except json.JSONDecodeError:
                pass
    return None
