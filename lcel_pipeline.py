"""
lcel_pipeline.py

LCEL (LangChain Expression Language) pipeline assignment.

Pipeline:
  1. Decompose a question into up to 3 numbered sub-questions.
  2. Answer each sub-question in parallel with batch()  (plain text: Answer / Steps).
  3. Synthesize a final 3-line answer (Final Answer / Key points / Confidence).

Uses Google Gemini (ChatGoogleGenerativeAI) and parses plain text with regex — no JSON.
"""

import os
import re
import concurrent.futures

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

MODEL = "gemini-3.1-flash-lite"
load_dotenv()
_api_key = os.getenv("GEMINI_API_KEY")
llm = None
if _api_key:
    llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=_api_key, temperature=0.0)


# ===========================================================================
# Stage 1 — Decomposer: split the question into up to 3 numbered sub-questions
# ===========================================================================
decompose_prompt = PromptTemplate.from_template(
    "Split the question into up to 3 concise sub-questions. "
    "Return them as a numbered list (1., 2., 3.), nothing else.\n\n"
    "Question:\n{question}"
)

# LCEL pipe: prompt | model (only built when an API key is available so the
# module can still be imported and unit-tested without one)
if llm is not None:
    decomposer = decompose_prompt | llm
else:
    decomposer = None


def _get_text(base_msg):
    """Extract plain text from a model reply. Content may be a string or a
    list of blocks (e.g. [{'type': 'text', 'text': '...'}])."""
    content = getattr(base_msg, "content", str(base_msg))
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content).strip()


def parse_numbered_subquestions(base_msg):
    """Extract numbered lines like '1. What is ...?' from the model reply.

    Recognises both '1.' and '1)' formats.
    Fallback: if no numbered lines are found, treat the whole text as one
    sub-question. Always returns at most 3 items.
    """
    text = _get_text(base_msg)
    lines = re.split(r"\r?\n", text)
    subqs = []
    for line in lines:
        m = re.match(r"\s*\d+\s*[.)]\s*(.*\S.*)$", line)
        if m:
            subqs.append(m.group(1).strip())
    if not subqs and text:
        subqs = [text]
    return subqs[:3]


parse_subq_runnable = RunnableLambda(parse_numbered_subquestions)


# ===========================================================================
# Stage 2 — Answer each sub-question (plain text with Answer: / Steps:)
# ===========================================================================
answer_prompt = PromptTemplate.from_template(
    "You are a concise assistant. For the sub-question below, produce:\n"
    "Answer: <one-line answer>\nSteps:\n- <step1>\n- <step2>\nKeep it short.\n\n"
    "Sub-question: {subq}"
)

# LCEL pipe: prompt | model (only built when an API key is available)
if llm is not None:
    answer_chain = answer_prompt | llm
else:
    answer_chain = None


def parse_answer_block(text):
    """Pull the 'Answer:' line and '- step' bullets out of raw model text.

    Fallback: if no 'Answer:' line is found, keep the raw text as the answer.
    """
    text = text.strip()
    answer_line = None
    steps = []
    for line in text.splitlines():
        if line.lower().startswith("answer:"):
            answer_line = line.split(":", 1)[1].strip()
        elif re.match(r"\s*[-•]\s+", line):
            steps.append(re.sub(r"^\s*[-•]\s+", "", line).strip())
    if answer_line is None:
        answer_line = text
    if not steps:
        steps = ["(no steps parsed)"]
    return {"answer": answer_line, "steps": steps, "raw": text}


def _invoke_with_timeout(runnable, input_dict, timeout=60):
    """Invoke a Runnable with a timeout so it never hangs forever."""
    def _do_invoke():
        return runnable.invoke(input_dict)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_do_invoke)
        return future.result(timeout=timeout)


def run_answers(subquestions):
    """Answer every sub-question in ONE batch call so they run in parallel.

    max_concurrency=3 keeps us within Gemini's free-tier rate limits.
    If the API call fails or times out, return an error placeholder for each
    item instead of crashing or hanging forever.
    """
    if not subquestions:
        return []
    inputs = [{"subq": q} for q in subquestions]

    def _do_batch():
        return answer_chain.batch(inputs, max_concurrency=3)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_do_batch)
            outputs = future.result(timeout=60)  # 60-second timeout
    except concurrent.futures.TimeoutError:
        return [
            {"answer": "(API timeout: no response within 60s)", "steps": ["(could not retrieve steps)"], "raw": ""}
            for _ in subquestions
        ]
    except Exception as exc:
        return [
            {"answer": f"(API error: {exc})", "steps": ["(could not retrieve steps)"], "raw": ""}
            for _ in subquestions
        ]
    return [parse_answer_block(_get_text(out)) for out in outputs]


run_answers_runnable = RunnableLambda(run_answers)


# ===========================================================================
# Stage 3 — Combiner: synthesize the final 3-line answer
# ===========================================================================
combine_prompt = PromptTemplate.from_template(
    "Synthesize a single concise final answer from these numbered sub-answer blocks.\n\n"
    "Input (each item is like 'Answer: ...' and 'Steps: - ...'):\n"
    "{subanswers_text}\n\n"
    "Return exactly three lines:\n"
    "1) Final Answer: <one line>\n"
    "2) Key points: - <p1>; - <p2>\n"
    "3) Confidence: <low/medium/high>"
)


def format_subanswers_block(ans_list):
    """Turn the list of parsed sub-answers into one plaintext block."""
    blocks = []
    for i, a in enumerate(ans_list, start=1):
        blocks.append(f"{i}. Answer: {a['answer']}")
        blocks.append("   Steps:")
        for s in a["steps"]:
            blocks.append(f"   - {s}")
    return "\n".join(blocks)


format_runnable = RunnableLambda(lambda answers: {"subanswers_text": format_subanswers_block(answers)})

# LCEL pipe: format | prompt | model (only built when an API key is available)
if llm is not None:
    combiner = format_runnable | combine_prompt | llm
else:
    combiner = None


# ===========================================================================
# Full pipeline composed with LCEL pipes (None when no API key is configured)
# ===========================================================================
if llm is not None:
    pipeline = decomposer | parse_subq_runnable | run_answers_runnable | combiner
else:
    pipeline = None


# ===========================================================================
# Main — run on two questions, print everything, save to results.txt
# ===========================================================================
if __name__ == "__main__":
    questions = [
        "How can I reduce latency in a web app that serves ML predictions?",
        "What are the best practices for securing a Python web application?",
    ]

    report_sections = []

    if llm is None:
        msg = (
            "WARNING: GEMINI_API_KEY is not set, so the Gemini calls cannot run.\n"
            "Create a .env file with GEMINI_API_KEY=your_key and re-run for real output.\n"
            "The program still runs (no crash) and saves error placeholders to results.txt.\n"
        )
        print(msg)
        report_sections.append(msg)

    for q in questions:
        lines = []
        lines.append("=" * 70)
        lines.append(f"QUESTION: {q}")
        lines.append("=" * 70)

        # --- Stages 1 + parse: decomposed sub-questions (uses an LCEL pipe) ---
        print(f"[{q}] Decomposing question...", flush=True)
        try:
            subqs = _invoke_with_timeout(decomposer | parse_subq_runnable, {"question": q})
        except concurrent.futures.TimeoutError:
            subqs = ["(decomposition timed out)"]
        except Exception as exc:
            subqs = [f"(decomposition failed: {exc})"]

        lines.append("\n--- Decomposed sub-questions ---")
        for i, sq in enumerate(subqs, 1):
            lines.append(f"{i}. {sq}")

        # --- Stage 2: answers in parallel via batch() ---
        print(f"[{q}] Answering {len(subqs)} sub-questions in parallel...", flush=True)
        try:
            answers = run_answers_runnable.invoke(subqs)
        except Exception as exc:
            answers = [{"answer": f"(answering failed: {exc})", "steps": [], "raw": ""}]

        lines.append("\n--- Sub-answers ---")
        for i, a in enumerate(answers, 1):
            lines.append(f"{i}. Answer: {a['answer']}")
            lines.append("   Steps:")
            for s in a["steps"]:
                lines.append(f"   - {s}")

        # --- Stage 3: final synthesis (uses the fully composed pipeline) ---
        print(f"[{q}] Synthesizing final answer...", flush=True)
        try:
            final_msg = _invoke_with_timeout(pipeline, {"question": q})
            final_text = _get_text(final_msg)
        except concurrent.futures.TimeoutError:
            final_text = "(pipeline timed out)"
        except Exception as exc:
            final_text = f"(pipeline failed: {exc})"

        lines.append("\n--- Final synthesis ---")
        lines.append(final_text)

        report_sections.append("\n".join(lines))
        print("\n".join(lines))

    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(report_sections))
    print("\nAll results saved to results.txt")