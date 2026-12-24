# SWYNEX – Build Retrieval Pipeline

A reproducible, local retrieval pipeline for the simulated Document Assistant project.

## What it does
1. Loads the supplied 24-row practice CSV.
2. Validates the required schema and creates text chunks.
3. Builds a TF-IDF index and ranks passages using cosine similarity.
4. Returns relevant excerpts with document ID, section, chunk ID, and score.
5. Uses the supplied reference answer for a controlled demonstration; abstains when no passage meets the threshold.

## Project files
- `data/practice_data.csv` – supplied practice input (preserved).
- `data/mock_input.json` – supplied mock input (preserved separately).
- `data/data_dictionary.csv` – supplied field definitions.
- `data/validation_template.csv` – supplied validation template.
- `src/retrieval.py` – loader, chunker, index and retrieval functions.
- `src/document_assistant.py` – command-line demonstration.
- `tests/test_retrieval.py` – automated tests.
- `results/validation_results.csv` – expected/observed validation record.
- `evidence/demo_results.txt` – captured demo output.
- `ASSUMPTIONS.md` – design decisions and limitations.

## Requirements
Python 3.9+; no third-party packages required.

## Run
From the repository root:

```bash
python src/document_assistant.py "How can I reset my account access?"
python src/document_assistant.py "How do I review an invoice?"
python -m unittest discover -s tests -v
```

## Retrieval design
The index tokenizes section + text + question. It calculates smoothed inverse document frequency and log-scaled term frequency, then ranks query vectors with cosine similarity. The answer field is deliberately excluded from indexing to avoid answer leakage.

## Validation
See `results/validation_results.csv` and `evidence/demo_results.txt`. The tests cover a normal query, empty query, unsupported query, missing text, and privacy-related retrieval.

## Limitations
This is a small lexical baseline, not semantic embedding search. It may miss synonyms and paraphrases with little token overlap. Similar repeated records can tie; stable document-ID ordering makes ties reproducible. The answer is a supplied reference answer, not an LLM-generated response. A production system would need broader evaluation, access controls, monitoring, and a carefully calibrated abstention threshold.
