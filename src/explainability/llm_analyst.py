"""LLM Forensic Analyst powered by Groq and OpenRouter (Gemma) with automatic fallback."""

import os
from typing import Dict, List, Tuple
import requests

try:
    from dotenv import load_dotenv
    _ENV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    load_dotenv(_ENV_PATH)
except ImportError:
    pass


def _build_prompt(
    filename: str,
    media_type: str,
    verdict_label: str,
    risk_pct: float,
    radar_scores: Dict[str, float],
    evidence_notes: List[str],
) -> str:
    radar_str = ", ".join(f"{k}: {v}%" for k, v in radar_scores.items())
    notes_str = "\n".join(f"- {n}" for n in evidence_notes[:6])
    return (
        "You are a senior digital forensics & cybersecurity analyst. "
        "Write a concise, objective 3-sentence executive summary explaining this deepfake analysis result. "
        "STRICT GROUNDING RULE: Only cite numbers, filenames, and findings explicitly listed below. "
        "Do NOT invent, extrapolate, or guess any metric, BPM, or signal that is not explicitly present. "
        "Treat the score and label only as an automated screening estimate, never as proof that the media is authentic or manipulated. "
        "A real original recording may receive a false positive; do not contradict a user's claim that they recorded it based only on this score. "
        "Explain that source comparison and human review are needed when the signals conflict with the user's knowledge.\n\n"
        f"File: {filename} ({media_type})\n"
        f"Automated screening band (estimate only): {verdict_label} (Estimated manipulation risk: {risk_pct}%)\n"
        f"5-Axis Forensic Radar: {radar_str}\n"
        f"Measured Technical Signals:\n{notes_str}"
    )


def generate_forensic_narrative(
    filename: str,
    media_type: str,
    verdict_label: str,
    risk_pct: float,
    radar_scores: Dict[str, float],
    evidence_notes: List[str],
) -> Tuple[str, str]:
    """Return (narrative_text, provider_name) using Groq primary and OpenRouter Gemma fallback."""
    prompt = _build_prompt(filename, media_type, verdict_label, risk_pct, radar_scores, evidence_notes)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    if groq_key:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": groq_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 550,
                    "temperature": 0.0,
                },
                timeout=8,
            )
            if resp.status_code == 200:
                msg = resp.json()["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                if text:
                    return text, f"Groq ({groq_model})"
        except Exception:
            pass

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    or_model = os.getenv("OPENROUTER_MODEL", "google/gemma-3-27b-it").strip()
    if or_key:
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"},
                json={
                    "model": or_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 300,
                    "temperature": 0.0,
                },
                timeout=8,
            )
            if resp.status_code == 200:
                msg = resp.json()["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                if text:
                    return text, f"OpenRouter ({or_model})"
        except Exception:
            pass

    fallback = (
        f"Automated screening returned a {risk_pct}% estimated manipulation risk for {filename} ({media_type}); "
        f"this score is not proof that the media was altered. "
        f"Measured indicators: {'; '.join(evidence_notes[:2]) if evidence_notes else 'see 5-axis radar'}. "
        "Compare the original source and review the evidence before drawing a conclusion."
    )
    return fallback, "Local Deterministic Fallback"


def inspect_image_with_gemma(
    image_b64: str,
    filename: str,
    verdict_label: str,
    risk_pct: float,
) -> Tuple[str, str]:
    """Use Google Gemma 3 Vision via OpenRouter to inspect the image directly."""
    key = (os.getenv("GEMMA_OPENROUTER_KEY") or os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key or not image_b64:
        return "", ""
    ext = "png" if filename.lower().endswith(".png") else "jpeg"
    prompt = (
        "You are a forensic media analyst inspecting this image alongside an automated deepfake screening model "
        f"that estimated {risk_pct}% manipulation risk ({verdict_label}). "
        "In 2 concise sentences, describe any visible anatomical, lighting, texture, or compression anomalies—or note if the image appears visually consistent—without overclaiming certainty."
    )
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": "google/gemma-3-27b-it",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{image_b64}"}},
                    ],
                }],
                "max_tokens": 220,
                "temperature": 0.1,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if text:
                return text, "Gemma 3 27B Vision (OpenRouter)"
    except Exception:
        pass
    return "", ""


def chat_with_forensic_context(
    user_message: str,
    history: List[Dict[str, str]],
    active_scan: Dict,
) -> Tuple[str, str]:
    """Answer follow-up forensic questions using Groq primary and OpenRouter Gemma fallback."""
    context_block = "No media scanned yet in this session."
    if active_scan:
        radar = active_scan.get("radar") or {}
        radar_str = ", ".join(f"{k}: {v}%" for k, v in radar.items())
        ev_str = "; ".join(active_scan.get("evidence") or [])
        context_block = (
            f"Active Scanned Media: {active_scan.get('filename', 'media')} "
            f"| Screening estimate: {active_scan.get('verdict')} ({active_scan.get('risk_pct')}% estimated risk) "
            f"| SHA-256: {active_scan.get('sha256', 'N/A')} "
            f"| Radar: {radar_str} | Evidence: {ev_str}"
        )

    system_msg = (
        "You are Deepfake Detector Pro's AI Forensic Assistant. "
        "Help the user understand deepfake detection results clearly and concisely. "
        "Automated risk scores are uncertain screening estimates, not ground truth. Never state that a file is fake or authentic based on the score alone. "
        "If the user says they recorded the media, acknowledge that context and explain that a high score can be a false positive; recommend source comparison and evidence review rather than contradicting them. "
        "STRICT GROUNDING RULE: Base every answer strictly on the Active Scanned Media telemetry below. "
        "If a metric was not measured or no media has been scanned yet, say so explicitly and never fabricate numbers.\n"
        f"{context_block}"
    )

    messages = [{"role": "system", "content": system_msg}]
    for m in history[-8:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:800]})
    messages.append({"role": "user", "content": user_message})

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    if groq_key:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={"model": groq_model, "messages": messages, "max_tokens": 550, "temperature": 0.0},
                timeout=8,
            )
            if resp.status_code == 200:
                text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                if text:
                    return text, f"Groq ({groq_model})"
        except Exception:
            pass

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    or_model = os.getenv("OPENROUTER_MODEL", "google/gemma-3-27b-it").strip()
    if or_key:
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"},
                json={"model": or_model, "messages": messages, "max_tokens": 350, "temperature": 0.0},
                timeout=8,
            )
            if resp.status_code == 200:
                text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                if text:
                    return text, f"OpenRouter ({or_model})"
        except Exception:
            pass

    return (
        "I can help explain your scan results, rPPG pulse, 2D-FFT spectrum, or AV lip-sync scores. "
        "Please upload an image, video, or audio file using the attachment button below.",
        "Local Fallback",
    )

