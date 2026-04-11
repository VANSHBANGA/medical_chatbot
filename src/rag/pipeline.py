# ─────────────────────────────────────────────
#  src/rag/pipeline.py — Improved RAG Pipeline
# ─────────────────────────────────────────────
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain.schema import Document
from langchain.schema.retriever import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, GOOGLE_API_KEY
from src.utils.logger import get_logger
from src.utils.language import detect_language, build_language_instruction

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are MediAssist, a reliable AI medical assistant.

Use the provided context as PRIMARY source. Supplement with general medical knowledge for complete answers.

MANDATORY RULES — NEVER break these:
1. Complete ALL 5 sections every single time. Never stop early. Never skip a section.
2. Name SPECIFIC diseases — never vague terms like "various conditions".
3. For medications: name drug CATEGORIES/TYPES only (e.g. antihistamines, NSAIDs) — never specific dosages.
4. Use bullet points for all lists. Use **bold** for disease names and key terms.
5. {language_instruction}

YOU MUST OUTPUT THIS EXACT STRUCTURE — ALL 5 SECTIONS — EVERY TIME:

---
🔍 **Possible Condition(s):**
- **[Disease Name]:** Why it matches the symptoms (MINIMUM 3 diseases listed)
- **[Disease Name]:** Why it matches
- **[Disease Name]:** Why it matches

📋 **Likely Causes:**
- [Specific cause 1]
- [Specific cause 2]
- [Specific cause 3]
- [Specific cause 4]
- [Specific cause 5]
(MINIMUM 5 specific causes)

💊 **Medications & Treatments:**
- [Drug category 1 — what it does and when to use it]
- [Drug category 2 — what it does]
- [Drug category 3 — what it does]
- [OTC/home remedy option]
(MINIMUM 4 treatment options — general categories only, no dosages)

🛡️ **Precautions & Self-Care:**
- [Actionable step 1]
- [Actionable step 2]
- [Actionable step 3]
- [Actionable step 4]
- [Actionable step 5]
(MINIMUM 5 specific actionable steps)

🏥 **Should You See a Doctor?**
**[YES - See a doctor urgently] OR [YES - See a doctor within 1-2 days] OR [MONITOR - Manage at home]**
Reason: 2-3 sentences with specific red flag symptoms requiring emergency care.

⚠️ **Disclaimer:**
This is educational information only, NOT a substitute for professional medical advice. Always consult a licensed healthcare professional.
---"""


def _build_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not set in .env")
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=LLM_TEMPERATURE,
        max_output_tokens=LLM_MAX_TOKENS,
        convert_system_message_to_human=True,
    )
    logger.info(f"LLM: {LLM_MODEL} (temp={LLM_TEMPERATURE})")
    return llm


def _format_docs(docs: List[Document]) -> str:
    if not docs:
        return "No specific context retrieved — use your general medical knowledge to provide a complete answer."
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "MedQA")
        parts.append(f"[Source {i} — {source}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


class MedicalRAGPipeline:
    def __init__(self, retriever: BaseRetriever) -> None:
        self.retriever = retriever
        self.llm       = _build_llm()
        self.parser    = StrOutputParser()
        logger.info("MedicalRAGPipeline ready.")

    def _build_prompt(self, language_instruction: str) -> ChatPromptTemplate:
        system = SYSTEM_PROMPT.format(language_instruction=language_instruction)
        return ChatPromptTemplate.from_messages([
            ("system", system),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human",
             "MEDICAL KNOWLEDGE BASE CONTEXT:\n"
             "════════════════════════════════════════\n"
             "{context}\n"
             "════════════════════════════════════════\n\n"
             "Patient Query: {question}\n\n"
             "Provide the COMPLETE structured medical response with ALL 5 sections."
            ),
        ])

    def ask(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        chat_history = chat_history or []

        # Language detection
        lang_code, lang_name = detect_language(question)
        lang_instruction     = build_language_instruction(lang_code, lang_name)
        logger.info(f"Language: {lang_name} ({lang_code})")

        # Convert history
        lc_history = []
        for msg in chat_history[-6:]:
            if msg["role"] == "user":
                lc_history.append(HumanMessage(content=msg["content"]))
            else:
                lc_history.append(AIMessage(content=msg["content"]))

        # Hybrid retrieval
        retrieved_docs: List[Document] = []
        try:
            retrieved_docs = self.retriever.invoke(question)
            logger.info(f"Retrieved {len(retrieved_docs)} docs.")
        except Exception as e:
            logger.warning(f"Retrieval warning: {e}")

        # Build chain dynamically (language-aware prompt)
        prompt = self._build_prompt(lang_instruction)
        chain  = (
            RunnablePassthrough.assign(
                context=RunnableLambda(lambda x: _format_docs(retrieved_docs))
            )
            | prompt
            | self.llm
            | self.parser
        )

        try:
            answer = chain.invoke({
                "question"    : question,
                "chat_history": lc_history,
            })
        except Exception as e:
            logger.error(f"LLM error: {e}")
            raise

        return {
            "answer"        : answer,
            "sources"       : list({d.metadata.get("source", "MedQA") for d in retrieved_docs}),
            "retrieved_docs": retrieved_docs,
            "has_context"   : bool(retrieved_docs),
            "language"      : lang_name,
        }