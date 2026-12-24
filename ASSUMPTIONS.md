# Assumptions and decisions

- The supplied practice CSV is the retrieval corpus; the supplied JSON is retained as a separate mock/evaluation input.
- The supplied field names are preserved: document_id, section, text, question, expected_answer.
- Each record's `text` is indexed with its section and question to improve retrieval. The expected answer is not used as searchable text.
- Each short record becomes one chunk. Longer text is split into consecutive 80-word chunks without overlap.
- TF-IDF with cosine similarity is used because it is local, deterministic, explainable, and requires no external service or paid API.
- Search returns the top three matches above a minimum cosine score of 0.08 by default. This threshold is a simple demo setting, not a calibrated production threshold.
- The displayed answer is the supplied `expected_answer` associated with the highest-ranked retrieved record. This is a controlled simulated demonstration, not free-form LLM generation.
- Empty queries are rejected. Missing document IDs or text are skipped during chunking; missing CSV columns stop loading with a clear error.
- Duplicate records are preserved so every supplied document ID remains traceable.
- All supplied inputs are treated as fictional practice data. No external documents, accounts, APIs, or production systems are used.
