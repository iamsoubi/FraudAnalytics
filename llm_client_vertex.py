import os
import json
from typing import Dict, Any

try:
    import streamlit as st
except Exception:
    st = None  # type: ignore

from google.oauth2 import service_account
from google.cloud import aiplatform

from config_loader import load_config

cfg = load_config()

USE_VERTEX = cfg["gcp"].get("use_vertex", False)
PROJECT = cfg["gcp"].get("project_id")
REGION = cfg["gcp"].get("region", "us-central1")
MODEL = cfg["gcp"].get("model", "gemini-1.5-flash")
CRED_PATH = cfg["gcp"].get("credentials_json", "")

VERTEX_READY = False


def _get_session_value(name: str, default):
    if st is None:
        return default
    try:
        return getattr(st.session_state, name, default)
    except Exception:
        return default


def init_vertex() -> bool:
    global VERTEX_READY

    if not USE_VERTEX:
        print("Vertex AI disabled (gcp.use_vertex=false).")
        VERTEX_READY = False
        return False

    if not PROJECT:
        print("Missing gcp.project_id in config.yaml.")
        VERTEX_READY = False
        return False

    if not os.path.exists(CRED_PATH):
        print("Credential JSON not found at: {}".format(CRED_PATH))
        VERTEX_READY = False
        return False

    try:
        creds = service_account.Credentials.from_service_account_file(CRED_PATH)
        aiplatform.init(project=PROJECT, location=REGION, credentials=creds)
        print("Vertex AI initialized.")
        VERTEX_READY = True
        return True
    except Exception as e:
        print("Vertex AI init failed:", e)
        VERTEX_READY = False
        return False


try:
    init_vertex()
except Exception:
    VERTEX_READY = False


def _call_gemini(prompt: str) -> str:
    if not VERTEX_READY:
        return "Vertex AI offline or misconfigured. Fallback.\n\nPrompt:\n" + prompt[:800]

    temperature = _get_session_value("temperature", cfg["gcp"].get("temperature", 0.2))
    top_k = _get_session_value("top_k", cfg["gcp"].get("top_k", 40))
    top_p = _get_session_value("top_p", cfg["gcp"].get("top_p", 0.95))
    max_tokens = _get_session_value("max_output_tokens", cfg["gcp"].get("max_output_tokens", 1024))
    debug = _get_session_value("debug_prompts", False)

    if debug:
        print("=== GEMINI PROMPT BEGIN ===")
        print(prompt)
        print("=== GEMINI PROMPT END ===")

    try:
        model = aiplatform.ChatModel.from_pretrained(MODEL)
        chat = model.start_chat()
        response = chat.send_message(
            prompt,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_output_tokens=max_tokens,
        )
        return response.text
    except Exception as e:
        return "Vertex AI call failed: {}\n\nPrompt:\n{}".format(e, prompt[:800])


def llm_classify_transaction(text: str, instructions: str = "") -> Dict[str, Any]:
    if not VERTEX_READY:
        lower = text.lower()
        risk = 0.3
        if any(w in lower for w in ["chargeback", "fraud", "dispute", "stolen"]):
            risk = 0.9
        elif any(w in lower for w in ["unusual", "suspicious", "high amount", "multiple attempts"]):
            risk = 0.7
        label = 1 if risk >= 0.5 else 0
        return {
            "risk_score": risk,
            "label": label,
            "reason": "Heuristic fallback (Vertex offline).",
        }

    prompt = """You are a senior fraud detection expert.

Optional instructions:
{instructions}

Given the following transaction description, output JSON with:
- risk_score: float between 0 and 1
- label: 1 if fraud, 0 if not
- reason: short explanation

Transaction:
{text}

Return ONLY JSON, for example:
{{"risk_score": 0.82, "label": 1, "reason": "why"}}""".format(
        instructions=instructions, text=text
    )

    raw = _call_gemini(prompt)

    try:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON found in model output.")
        raw_json = raw[start : end + 1]
        data = json.loads(raw_json)
        risk = float(data.get("risk_score", 0.5))
        label = int(data.get("label", 0 if risk < 0.5 else 1))
        reason = str(data.get("reason", ""))
        return {"risk_score": risk, "label": label, "reason": reason}
    except Exception as e:
        return {
            "risk_score": 0.5,
            "label": 0,
            "reason": "Failed to parse LLM output ({}). Raw: {}".format(e, raw[:200]),
        }


def llm_chat_about_results(scored_context: str, user_question: str) -> str:
    if scored_context:
        prompt = """You are a senior fraud analytics specialist.

Here is sampled transaction data:

{csv}

User question:
{q}

Answer with clear reasoning and refer to the data when relevant.""".format(
            csv=scored_context, q=user_question
        )
    else:
        prompt = """You are a helpful general assistant.

User question:
{q}

Answer clearly and helpfully.""".format(q=user_question)

    return _call_gemini(prompt)
