# LCEL Pipeline Assignment

A LangChain Expression Language (LCEL) pipeline using Google Gemini:

1. **Decomposer** — splits a question into up to 3 numbered sub-questions.
2. **Answerer** — answers every sub-question in parallel with `batch(max_concurrency=3)`.
3. **Combiner** — synthesizes a 3-line final answer (Final Answer / Key points / Confidence).

**Where LCEL pipes are used:** every stage is composed with the pipe operator `|`:
`prompt | model`, plus `RunnableLambda` parsers, and the full chain
`decomposer | parse | run_answers | combiner`.

**Why batch() helps:** it sends all sub-questions to the model in one call instead of
one call per sub-question, so they run concurrently and finish faster while staying
within Gemini's free-tier rate limits (max_concurrency=3).

Outputs are printed and saved to `results.txt`.