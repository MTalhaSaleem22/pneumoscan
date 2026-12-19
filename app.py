"""PneumoScan - educational chest X-ray classifier (Streamlit demo)."""
import os
import time

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps

try:  # local development: load keys from a .env file next to app.py (ignored if not installed)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from utils import (
    CLASS_NAMES,
    build_grad_model,
    compute_gradcam,
    is_valid_xray,
    load_trained_model,
    overlay_heatmap,
    predict_class,
    preprocess_image,
)

st.set_page_config(page_title="PneumoScan - Chest X-ray Classifier", layout="wide")

UNCERTAIN_BELOW = 0.60
RETRY_CODES = {429, 500, 502, 503, 504}  # temporary errors worth retrying
OFF_TOPIC_REPLY = "I can only help with lung conditions, chest X-rays and how PneumoScan works."
# Chat provider. Default: Gemini's native Interactions API (the cURL quickstart in AI Studio).
# Optional secrets: LLM_MODEL, and LLM_API_STYLE = "openai" to use any OpenAI-style
# /chat/completions endpoint instead (Groq, OpenRouter, ...) together with LLM_BASE_URL.
# LLM_INTERACTIONS_URL can override the Gemini Interactions endpoint.
# Only the `requests` package is used; the openai package is not needed.
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
OPENAI_STYLE_BASE_DEFAULT = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_MODEL_DEFAULT = "gemini-3.5-flash-lite"  # stable (GA); confirmed answering from AI Studio logs
# Tried in order if the main model is overloaded (503) or unavailable. Only used for Gemini.
BUILTIN_FALLBACKS = ("gemini-3.8-flash", "gemini-3.6-flash")
KEY_SECRET_NAMES = ("LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "TOGETHER_API_KEY")

DISPLAY_NAMES = {
    "lung_cancer": "Mass (possible lung cancer)",
    "normal": "Normal",
    "pneumonia": "Pneumonia",
    "tuberculosis": "Tuberculosis",
}
DISEASE_INFO = {
    "normal": "The model did not detect any of the three target conditions. "
              "This does not rule out disease. See a doctor if you have symptoms.",
    "pneumonia": "Pneumonia is an infection that inflames the air sacs in the lungs. "
                 "A clinician decides on treatment.",
    "lung_cancer": "In this project this class means a visible mass on the X-ray. "
                   "A mass is not proof of cancer and needs follow-up imaging or a biopsy.",
    "tuberculosis": "Tuberculosis is a bacterial infection (Mycobacterium tuberculosis) "
                    "that needs a confirmed diagnosis and long-term treatment.",
}

st.session_state.setdefault("file_id", None)
st.session_state.setdefault("result", None)
st.session_state.setdefault("chat_messages", [])
st.session_state.setdefault("bot_debug", [])


# ---------------------------------------------------------------- helpers
def get_secret(name, default=None):
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml present
        value = None
    return value or os.environ.get(name, default)


@st.cache_resource
def get_model():
    return load_trained_model()


@st.cache_resource
def get_grad_model():
    return build_grad_model(get_model())


def analyse(pil_image):
    """Run validation, prediction and Grad-CAM once per uploaded image."""
    ok, reason = is_valid_xray(pil_image)  # check the original, not a 224px thumbnail
    if not ok:
        return {"error": reason}

    x = preprocess_image(pil_image)
    label, confidence, probs = predict_class(get_model(), x)
    heat = compute_gradcam(get_grad_model(), x, int(np.argmax(probs)))

    display = pil_image.copy()
    display.thumbnail((1024, 1024))
    return {
        "label": label,
        "confidence": confidence,
        "probs": probs,
        "heat": heat,
        "gray": np.asarray(display.convert("L")),
        "display": display,
    }


def label_text(result):
    text = DISPLAY_NAMES[result["label"]]
    return f"{text} (confidence {result['confidence'] * 100:.0f}%)"


def system_prompt(result):
    return (
        "You are PneumoBot, an assistant inside PneumoScan, a student chest X-ray "
        "classification prototype built by M Talha Saleem and Hasnain Ikram. "
        f"The model's latest output for the uploaded image: {label_text(result)}. "
        "This output is not a diagnosis. Never diagnose or give treatment instructions; "
        "explain general information about lung conditions and how the app works, and "
        "advise the user to see a qualified doctor. You may greet the user briefly. "
        "If a question is not about lung or respiratory health, chest X-rays or this app, "
        f"do not answer it; reply only with: \"{OFF_TOPIC_REPLY}\" "
        "Keep answers short, clear and professional."
    )


def get_api_key():
    for name in KEY_SECRET_NAMES:
        value = get_secret(name)
        if value:
            return value
    return None


def gemini_text(data):
    """Pull the reply text out of an Interactions API response."""
    parts = []
    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            parts += [c.get("text", "") for c in step.get("content", []) if c.get("type") == "text"]
    if not parts:  # tolerate an older response shape with a top-level "outputs" list
        for output in data.get("outputs", []):
            if isinstance(output, str):
                parts.append(output)
            elif output.get("type") in (None, "text"):
                parts.append(output.get("text", ""))
    text = "".join(parts).strip()
    if not text:
        raise ValueError("empty reply")
    return text


def call_gemini(api_key, model_name, history, result):
    """Native Gemini Interactions API. Sends one text input (instructions + recent chat)."""
    transcript = "\n".join(
        f"{'User' if m['role'] == 'user' else 'PneumoBot'}: {m['content']}" for m in history[-10:]
    )
    prompt = (
        f"{system_prompt(result)}\n\nConversation so far:\n{transcript}\n\n"
        "Reply as PneumoBot to the last user message."
    )
    resp = requests.post(
        get_secret("LLM_INTERACTIONS_URL", GEMINI_URL),
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"model": model_name, "input": prompt},
        timeout=60,
    )
    resp.raise_for_status()
    return gemini_text(resp.json())


def call_openai_style(api_key, model_name, history, result):
    """Any OpenAI-style /chat/completions endpoint (Groq, OpenRouter, Gemini's compat layer...)."""
    base = get_secret("LLM_BASE_URL", OPENAI_STYLE_BASE_DEFAULT)
    messages = [{"role": "system", "content": system_prompt(result)}] + history[-10:]
    resp = requests.post(
        base.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model_name, "messages": messages, "temperature": 0.5, "max_tokens": 500},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def ask_bot(api_key, model_name, history, result):
    """Return (reply, ok). Retries temporary errors (e.g. 503 overload) and can fall back
    to a second model set in the LLM_FALLBACK_MODEL secret. Failed replies are never stored."""
    style = str(get_secret("LLM_API_STYLE", "gemini")).lower()
    call = call_openai_style if style == "openai" else call_gemini

    models = [model_name]
    extra = [get_secret("LLM_FALLBACK_MODEL")] + (list(BUILTIN_FALLBACKS) if style != "openai" else [])
    for m in extra:
        if m and m not in models:
            models.append(m)

    error = "PneumoBot is unavailable right now. Please try again later."
    details = []  # one line per failed attempt, shown to the user under the warning
    st.session_state["bot_debug"] = details
    for position, model in enumerate(models):
        for attempt in range(3 if position == 0 else 1):  # full retries on the main model only
            if attempt:
                time.sleep(1.5 * attempt)  # 1.5 s, then 3 s
            try:
                reply = call(api_key, model, history, result)
                print(f"[PneumoBot] answered by {model}" + (" (fallback)" if position else ""))
                return reply, True
            except requests.HTTPError as e:
                response = e.response
                code = response.status_code if response is not None else "network"
                response_text = response.text[:300] if response is not None else ""
                print(f"[PneumoBot] {model} HTTP {code}: {response_text}")  # Manage app > Logs
                details.append(f"{model} -> HTTP {code}: {response_text.strip()}")
                if code in RETRY_CODES:
                    error = f"PneumoBot is busy right now (HTTP {code}). Please try again in a few seconds."
                    continue  # temporary: retry
                hint = {400: "check LLM_MODEL", 401: "check the API key secret",
                        403: "check the API key secret", 404: "check LLM_MODEL"}.get(code, "")
                error = f"PneumoBot is unavailable (HTTP {code}{': ' + hint if hint else ''})."
                break  # permanent for this model: go to the fallback model, if any
            except (requests.ConnectionError, requests.Timeout) as e:
                print(f"[PneumoBot] {model} {type(e).__name__}")
                details.append(f"{model} -> {type(e).__name__}")
                error = "PneumoBot could not reach the AI service. Please try again in a few seconds."
            except Exception as e:
                print(f"[PneumoBot] {model} {type(e).__name__}: {e}")
                details.append(f"{model} -> {type(e).__name__}: {str(e)[:200]}")
                error = f"PneumoBot is unavailable ({type(e).__name__}). Please try again later."
                break
    return error, False


# ------------------------------------------------------------------ sidebar
st.sidebar.title("PneumoScan Controls")
st.sidebar.markdown("Upload a chest X-ray to see the model's prediction.")
uploaded_file = st.sidebar.file_uploader("Choose a chest X-ray image", type=["jpg", "jpeg", "png"])
show_probs = st.sidebar.checkbox("Show class probabilities", value=True)
show_gradcam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)
alpha = st.sidebar.slider("Heatmap strength", 0.1, 0.8, 0.4, 0.05, disabled=not show_gradcam)
chat_enabled = st.sidebar.checkbox("Show PneumoBot", value=True)

# ------------------------------------------------------------------- header
st.title("PneumoScan")
st.warning(
    "Educational prototype, not a medical device. Predictions are not diagnoses "
    "and must not be used for clinical decisions."
)
st.markdown(
    "Classifies a chest X-ray into one of four dataset classes: "
    "**Normal**, **Pneumonia**, **Mass (possible lung cancer)** and **Tuberculosis**."
)

# --------------------------------------------------- run pipeline on new file
if uploaded_file is None:
    st.session_state.pop("file_id", None)
    st.session_state.pop("result", None)
    st.session_state.pop("chat_messages", None)
    st.info("Upload a chest X-ray from the sidebar to begin.")
else:
    file_id = f"{uploaded_file.name}-{uploaded_file.size}"
    if st.session_state.get("file_id") != file_id:
        st.session_state["file_id"] = file_id
        st.session_state["chat_messages"] = []
        with st.spinner("Analyzing image..."):
            try:
                with Image.open(uploaded_file) as source:
                    pil_image = ImageOps.exif_transpose(source).convert("RGB")
                st.session_state["result"] = analyse(pil_image)
            except Exception as exc:
                print(f"[PneumoScan] Image processing failed: {type(exc).__name__}: {exc}")
                st.session_state["result"] = {
                    "error": "The image could not be processed. Re-upload a clear JPEG or PNG chest X-ray.",
                    "processing_error": True,
                }

result = st.session_state.get("result")

# ------------------------------------------------------------------ results
if result and "error" in result:
    if result.get("processing_error"):
        st.error(result["error"])
    else:
        st.error(f"This doesn't look like a valid chest X-ray. {result['error']}")
elif result:
    uncertain = result["confidence"] < UNCERTAIN_BELOW
    name = DISPLAY_NAMES[result["label"]]
    if uncertain:
        st.warning(
            f"Result uncertain. Closest class: **{name}** "
            f"({result['confidence'] * 100:.1f}% confidence). Treat this with extra caution."
        )
    else:
        st.success(f"Prediction: **{name}**  |  Confidence: {result['confidence'] * 100:.1f}%")
    st.info(DISEASE_INFO[result["label"]])

    left, right = st.columns(2)
    with left:
        st.image(
            result["display"],
            caption="Uploaded chest X-ray",
            alt="Uploaded chest X-ray used for PneumoScan classification",
        )
    with right:
        if show_gradcam:
            st.image(
                overlay_heatmap(result["gray"], result["heat"], alpha),
                caption="Grad-CAM: regions that influenced the prediction (not a diagnosis or lesion outline)",
                alt="Grad-CAM heatmap showing the image regions that influenced the prediction",
            )

    if show_probs:
        st.markdown("### Class probabilities")
        for idx, class_name in enumerate(CLASS_NAMES):
            p = float(result["probs"][idx])
            st.progress(min(1.0, p), text=f"{DISPLAY_NAMES[class_name]}: {p * 100:.2f}%")

# ------------------------------------------------------------------ chatbot
if chat_enabled and result and "error" not in result:
    st.markdown("---")
    st.markdown("### PneumoBot")
    api_key = get_api_key()
    if not api_key:
        st.info("PneumoBot is off because no API key is configured (add GEMINI_API_KEY to the app secrets).")
    else:
        st.caption("Ask general questions about lung conditions or the app. PneumoBot cannot diagnose.")
        model_name = get_secret("LLM_MODEL", LLM_MODEL_DEFAULT)
        history = st.session_state.setdefault("chat_messages", [])
        history = history[-20:]
        st.session_state["chat_messages"] = history

        failure = None
        prompt = st.chat_input("Ask about the condition or the app...")
        if prompt and prompt.strip():
            history.append({"role": "user", "content": prompt.strip()})
            with st.spinner("PneumoBot is responding..."):
                reply, ok = ask_bot(api_key, model_name, history, result)
            if ok:
                history.append({"role": "assistant", "content": reply})
            else:
                history.pop()  # drop the unanswered question so it isn't sent again next time
                failure = reply

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        if failure:
            st.warning(failure + " Your question was not saved, so please send it again.")
            with st.expander("Technical details (send these if the problem continues)"):
                st.code("\n".join(st.session_state.get("bot_debug", [])) or "no details", language="text")

# ------------------------------------------------------------------- footer
st.markdown("---")
st.markdown("### Developed by")
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        "**M Talha Saleem**  \n"
        "[LinkedIn](https://www.linkedin.com/in/m-talha-saleem/) | "
        "[GitHub](https://github.com/MTalhaSaleem22)"
    )
with c2:
    st.markdown(
        "**Hasnain Ikram**  \n"
        "[LinkedIn](https://www.linkedin.com/in/muhammad-hasnain-software/) | "
        "[GitHub](https://github.com/HasnainMARS)"
    )