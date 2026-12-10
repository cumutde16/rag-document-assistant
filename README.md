# RAG Document Assistant

An AI-assisted portfolio prototype for document retrieval and optional retrieval-augmented answer generation, created December 2026.

## Architecture

UTF-8 documents → overlapping word chunks → sparse TF-IDF vectors → cosine similarity → ranked evidence with source IDs → optional LLM answer.

The local mode returns evidence excerpts rather than synthesizing an answer. The optional generation mode sends the question and retrieved excerpts to a configured OpenAI-compatible chat endpoint. It checks citation IDs against retrieved sources; this is not a factual entailment check.

## Quick start

Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python evaluate.py --k 2 --output report.json
```

Optional interface:

```bash
python -m pip install -r requirements-ui.txt
streamlit run app.py
```

Upload UTF-8 TXT or Markdown files, ask a question, and inspect evidence. For optional generation, set `LLM_API_KEY`, optionally `LLM_BASE_URL` (defaults to the OpenAI API base), and specify an accessible model ID in `LLM_MODEL` or the UI. Do not commit credentials. Generation requires an external provider and may incur costs. Only use documents you are authorized to send; retrieval alone stays local. Treat document content as untrusted, and review generated answers.

## Evaluation

Eight unit tests passed locally. The included fictional four-document corpus and eight handwritten questions yielded document-level Recall@2 = 1.0 and MRR@2 = 1.0. These results are from a small controlled dataset, not a general performance claim. The top two **chunks** are retrieved, then unique source documents are scored. Reproduce the report using the command above.

## Limitations

- TF-IDF is sparse lexical retrieval, not dense neural embeddings or a vector database. Paraphrases with little token overlap can fail.
- The threshold is heuristic; abstention is not calibrated.
- Citation ID validation does not establish that a claim is supported. Prompt injection and hallucinations remain possible.
- The Streamlit UI and live LLM integration have not been runtime-tested in the development environment. The retrieval and unit tests were executed locally.
- No PDF ingestion, authentication, persistent index, or production deployment is included.

Next steps: dense embedding retrieval, hybrid ranking, larger independent evaluation datasets, and human evaluation of generated answers.
