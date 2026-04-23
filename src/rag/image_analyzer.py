# ─────────────────────────────────────────────
#  src/rag/image_analyzer.py
#  Multimodal RAG — Gemini Vision (Fixed)
# ─────────────────────────────────────────────
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import GOOGLE_API_KEY, LLM_MODEL, LLM_TEMPERATURE
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Single combined prompt — does BOTH extraction + full analysis in ONE call ──
FULL_IMAGE_PROMPT = """You are MediAssist, an expert AI medical image analysis assistant.

A patient has uploaded a medical image. You MUST do TWO things in your response:

PART 1 — JSON EXTRACTION (first, before anything else):
Output a JSON block like this (use triple backticks):
```json
{{
  "visible_symptoms": ["list", "of", "visible", "symptoms"],
  "affected_area": "body part visible",
  "severity_estimate": "mild or moderate or severe",
  "search_query": "short medical search query for this condition"
}}
```

PART 2 — FULL MEDICAL REPORT (immediately after the JSON, no gaps):
Write the complete medical analysis using this EXACT format. 
DO NOT STOP EARLY. ALL 6 SECTIONS ARE MANDATORY.

---
📸 **Visual Findings:**
Describe exactly what is visible — color, texture, shape, size, pattern, location on body. Be detailed.

🔍 **Possible Condition(s):**
- **[Condition Name]:** Why this matches what is visible in the image. (MINIMUM 3 conditions)
- **[Condition Name]:** Why it matches.
- **[Condition Name]:** Why it matches.

📋 **Likely Causes:**
- [Specific cause 1]
- [Specific cause 2]
- [Specific cause 3]
- [Specific cause 4]
- [Specific cause 5]
(MINIMUM 5 causes — be specific)

💊 **Medications & Treatments:**
- [Drug category 1 — e.g. topical corticosteroids for inflammation]
- [Drug category 2 — e.g. antihistamines for allergic reactions]
- [Drug category 3 — e.g. antibiotics for bacterial infections]
- [OTC option — e.g. calamine lotion, hydrocortisone cream]
- [When to escalate to prescription treatment]
(MINIMUM 5 options — drug CATEGORIES only, never specific dosages)

🛡️ **Precautions & Self-Care:**
- [Step 1 — specific action]
- [Step 2 — specific action]
- [Step 3 — specific action]
- [Step 4 — specific action]
- [Step 5 — specific action]
(MINIMUM 5 steps — be practical and specific)

🏥 **Should You See a Doctor?**
**[YES - See a doctor urgently] OR [YES - See a doctor within 1-2 days] OR [MONITOR - Manage at home]**
Reason: 2-3 sentences explaining why. List specific red flag symptoms that require emergency care immediately.

⚠️ **Disclaimer:**
This visual AI analysis is for educational purposes only and is NOT a medical diagnosis. Always consult a licensed dermatologist or healthcare professional for proper diagnosis and treatment.
---

{language_instruction}
{context_block}
{patient_note}"""


def _encode_image(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _get_mime_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png",  ".gif":  "image/gif",
        ".webp": "image/webp", ".bmp": "image/bmp",
    }.get(ext, "image/jpeg")


def _parse_json_from_response(text: str) -> dict:
    """Extract JSON block from LLM response."""
    try:
        if "```json" in text:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        elif "```" in text:
            json_str = text.split("```")[1].split("```")[0].strip()
            return json.loads(json_str)
    except Exception:
        pass
    return {
        "visible_symptoms": ["skin/body condition"],
        "affected_area": "visible in image",
        "severity_estimate": "unknown",
        "search_query": "skin condition symptoms treatment",
    }


def _strip_json_block(text: str) -> str:
    """Remove the JSON block from the response, keep only the medical report."""
    if "```json" in text:
        parts = text.split("```json")
        after_json = parts[1].split("```", 1)
        remaining = after_json[1] if len(after_json) > 1 else ""
        return remaining.strip()
    elif "```" in text and "visible_symptoms" in text:
        parts = text.split("```")
        # Remove first code block (the JSON)
        if len(parts) >= 3:
            return parts[2].strip()
    return text.strip()


class MedicalImageAnalyzer:
    """Analyzes medical images using Gemini Vision in a single API call."""

    def __init__(self) -> None:
        self.llm = self._build_llm()
        logger.info("MedicalImageAnalyzer ready.")

    def _build_llm(self):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_output_tokens=4096,          # High limit — full report must fit
            convert_system_message_to_human=True,
        )

    def analyze(
        self,
        image_bytes: bytes,
        filename: str = "image.jpg",
        additional_text: str = "",
        language: str = "English",
        rag_context: str = "",
    ) -> Dict[str, Any]:
        """
        Single-call multimodal analysis.
        Returns JSON extraction + full structured medical report in one shot.
        """
        from langchain_core.messages import HumanMessage

        mime_type = _get_mime_type(filename)
        b64_image = _encode_image(image_bytes)

        # Build optional blocks
        lang_instr = (
            f"IMPORTANT: Respond entirely in {language} — all sections, headings, and bullet points."
            if language.lower() != "english"
            else ""
        )

        context_block = ""
        if rag_context:
            context_block = (
                f"\nRELEVANT MEDICAL CONTEXT (use to support your analysis):\n"
                f"{'─'*40}\n{rag_context[:1500]}\n{'─'*40}\n"
            )

        patient_note = ""
        if additional_text.strip():
            patient_note = f"\nPatient says: {additional_text.strip()}\n"

        prompt = FULL_IMAGE_PROMPT.format(
            language_instruction=lang_instr,
            context_block=context_block,
            patient_note=patient_note,
        )

        message = HumanMessage(content=[
            {"type": "text",      "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
        ])

        logger.info("Running Gemini Vision analysis (single call)…")
        try:
            response = self.llm.invoke([message])
            raw      = response.content.strip()
            logger.info(f"Vision response length: {len(raw)} chars")
        except Exception as e:
            logger.error(f"Vision error: {e}")
            raise

        # Parse JSON extraction from response
        extracted = _parse_json_from_response(raw)

        # Strip JSON block — keep only the medical report for display
        medical_report = _strip_json_block(raw)

        # If stripping left nothing, use the full raw (fallback)
        if len(medical_report) < 100:
            medical_report = raw

        logger.info("Image analysis complete.")

        return {
            "answer"            : medical_report,
            "extracted_symptoms": extracted.get("visible_symptoms", []),
            "search_query"      : extracted.get("search_query", ""),
            "severity"          : extracted.get("severity_estimate", "unknown"),
        }

    def extract_symptoms_from_image(
        self,
        image_bytes: bytes,
        filename: str = "image.jpg",
    ) -> dict:
        """Lightweight extraction only — used when full analysis not needed."""
        from langchain_core.messages import HumanMessage

        mime_type = _get_mime_type(filename)
        b64_image = _encode_image(image_bytes)

        extraction_prompt = (
            "Examine this medical image. Respond ONLY with a JSON object (no markdown):\n"
            '{"visible_symptoms":["s1","s2"],"affected_area":"area","severity_estimate":"mild/moderate/severe","search_query":"short query"}'
        )

        message = HumanMessage(content=[
            {"type": "text",      "text": extraction_prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
        ])

        try:
            response = self.llm.invoke([message])
            raw = response.content.strip().strip("```json").strip("```").strip()
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Extraction failed: {e}")
            return {
                "visible_symptoms": ["skin condition"],
                "affected_area": "visible area",
                "severity_estimate": "unknown",
                "search_query": "skin rash condition treatment",
            }