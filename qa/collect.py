"""Run independent Ask requests against an existing local index and save their evidence."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from src.database import BASE, DB_PATH
from src.embeddings import Models
from src.server import ERRORS, StudyApp


def collect(app, question, thinking=False):
    request = dict(mode="ask", style="explain", depth="detailed",
                   question=question["question"], thinking=thinking)
    start = perf_counter()
    notes, claims, messages = [], [], []
    try:
        for event in app.events(request):
            if event["type"] == "sources":
                notes = event["hits"]
            elif event["type"] == "evidence":
                citations = []
                for proof in [event, *event.get("also", ())]:
                    note = notes[proof["source"] - 1]
                    a, b = proof["start"], proof["end"]
                    if not 0 <= a < b <= len(note["text"]) or note["text"][a:b] != proof["text"]:
                        raise ValueError("Source text and citation offsets disagree.")
                    citations.append(dict(title=note["title"], id=note["id"], start=a, end=b,
                                          text=proof["text"]))
                claims.append(dict(text=event.get("summary") or event["text"],
                                   excerpt=not event.get("summary"), citations=citations))
            elif event["type"] in {"warning", "token", "error"}:
                messages.append(event["text"])
    except ERRORS as error:
        messages.append(str(error))
    return dict(question, thinking=thinking, answer=claims, messages=messages,
                seconds=round(perf_counter() - start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thinking", action="store_true", help="Enable search planning when available")
    args = parser.parse_args()
    if not DB_PATH.is_file():
        parser.error("Run main.py index first.")
    questions = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    directory = BASE / "data/evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now(timezone.utc).strftime("answers-%Y%m%d-%H%M%S-%f.jsonl")
    models = Models()
    with closing(models.client), path.open("x", encoding="utf-8") as output:
        app = StudyApp(DB_PATH, models)
        print(path, flush=True)
        for n, question in enumerate(questions, 1):
            row = collect(app, question, args.thinking)
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            print(f"{n}/{len(questions)} saved", flush=True)


if __name__ == "__main__":
    main()
