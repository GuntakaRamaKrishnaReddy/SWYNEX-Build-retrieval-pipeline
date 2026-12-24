from pathlib import Path
import argparse
from retrieval import load_records, build_chunks, TfidfRetriever, answer_from_retrieval

def main():
    parser = argparse.ArgumentParser(description="Search the supplied fictional document dataset.")
    parser.add_argument("query", nargs="?", help="Question to search")
    parser.add_argument("--data", default="data/practice_data.csv")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if not args.query or not args.query.strip():
        parser.error("provide a non-empty query")
    records = load_records(args.data)
    retriever = TfidfRetriever(build_chunks(records))
    results = retriever.search(args.query, top_k=args.top_k)
    print("ANSWER:", answer_from_retrieval(results))
    print("\nRETRIEVED SOURCES:")
    for item in results:
        print(f'- {item["document_id"]} | {item["section"]} | score={item["score"]}')
        print(f'  {item["excerpt"]}')
if __name__ == "__main__":
    main()
