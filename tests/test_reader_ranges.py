from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.anchor import resolve
from src.database import initialize
from src.ingest import Subject, sync
from src.reader import read_lecture, render
from src.retrieve import search


class ReaderRangeTests(unittest.TestCase):
    def test_long_selection_crosses_chunks_and_pages_with_canonical_unicode_offsets(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            notes = root / "notes"
            notes.mkdir()
            source = notes / "long.md"
            first = "😀 opening phrase. " + "A detailed sentence crosses the first indexed passage. " * 26
            second = "<!-- page: 2 -->\n## Second page\n\n" + "Continuation across the page boundary. " * 25
            ending = "\n\nThe final selected words are here."
            source.write_text(first + second + ending, encoding="utf-8")
            db = root / "study.sqlite3"
            initialize(db)
            sync(db, [Subject("Networks", notes)])

            opener = search(db, None, "opening phrase", use_vectors=False)["hits"][0]
            lecture = read_lecture(db, opener["id"])
            self.assertEqual(lecture.text, "\n\n".join(page.text for page in lecture.pages if page.text))
            start = lecture.text.index("😀 opening") + 2
            end = lecture.text.index("The final selected words") + len("The final selected words")
            resolved = resolve(db, f"{opener['id']}/{start}/{end}", ("", "", ""))
            chunk_start = start - resolved["anchor"][0]
            self.assertTrue(resolved["text"].startswith(lecture.text[chunk_start:end]))
            self.assertEqual(resolved["text"][resolved["anchor"][0]:resolved["anchor"][1]], lecture.text[start:end])
            self.assertGreater(len(resolved["text"]), 1250)
            anchored = read_lecture(db, resolved["id"], resolved["anchor"][0], resolved["anchor"][1])
            self.assertEqual(anchored.text[anchored.start:anchored.end], lecture.text[start:end])
            self.assertIn("id=\"evidence\"", render(anchored, resolved["id"]))


if __name__ == "__main__":
    unittest.main()
