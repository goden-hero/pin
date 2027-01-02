# pin

pin answers questions using local study notes by default. The browser and CLI share a searchable index built with Nomic embeddings. Qwen3 4B Instruct plans follow-up searches by default. Llama 3.1 8B or Mistral 7B writes an explanation and identifies the supporting passages for each sentence. An explicit `@websearch` prefix lets you ask a standalone question using web sources.

## First run

Start with Python 3.12 or newer, SQLite with FTS5, and a running local Ollama installation. The project contains no course material. You can try keyword search and the reader before installing models.

```bash
git clone https://github.com/goden-hero/pin.git RAG
cd RAG
python3 -m venv .env
.env/bin/python -m pip install -r requirements.txt
test -f subjects.json || cp subjects.example.json subjects.json
mkdir -p "data/notes/Computer Networks"
```

Put some Markdown or text files in `data/notes/Computer Networks/`, or [point pin at a folder you already use](#add-subjects). To enable semantic search and generated answers, pull the models you need.

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
ollama pull qwen3:4b-instruct  # default search planner
```

Your notes, local configuration, database and evaluation outputs stay out of Git by default. Keep the app on localhost unless you trust everyone who can reach its port. It has no login.

## Run

From this project directory, use the existing Python environment.

```bash
.env/bin/python main.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Use `serve --port 8766` to change the port. Ctrl+C stops the app.

- **Ask** searches across indexed notes by default. It uses relevant passages from several lectures when available. For a question like “What is Ethernet?” the default answer can trace a frame from sender to switch to receiver. A sentence can cite up to three passages. Click a citation to open the full lecture on the right with the exact passage highlighted.
- Expand **Exact passages** to read the source wording together. **Other matches** opens additional search results. For a quote-based answer, include “verbatim” in your question. Ask for a comparison “in a table” to retain original table headings and citations when the notes contain a matching table.
- **Recent chats** saves your question when you send it. Reloading the tab reopens that chat with its answers, search previews and citations. If a reload interrupts a reply, use **Ask again** or **Search again** to retry. Reloading alone never submits another request to the model.
- **Explain** on a previous excerpt answer runs the question again with the current settings. **Ask again** runs a fresh search with your current depth, model and Thinking choices. It keeps the original passage and leaves an unsent question intact.
- **Answer depth** is saved separately from Thinking. **Brief** allows up to three sentences, **Detailed** up to eight and **Comprehensive** up to thirteen. Detailed is the default. A request for a short answer overrides this setting. A focused question about frame length stays focused at any depth.
- **Thinking** is on by default in Ask. Qwen3 4B Instruct plans follow-up searches across your notes. The browser remembers your choice. Turning it off skips planning and keeps multi-lecture retrieval and citations available. The switch is disabled when no planner is available.
- **Search** shows up to four quick matches as you type. Click a match or use ↓ and Enter to open the full lecture with the matching words highlighted. Escape dismisses the list. Press Enter in the search box for up to eight ranked results. Quick matches make no model calls and leave no chat history.
- **Exact phrase** in Search finds the words in order, including punctuation. You can also wrap a search in double quotes. Matching ignores case and differences in whitespace. A phrase can cross indexing boundaries and page breaks in a note. Exact and quick searches work with Ollama offline.
- **Glossary** lists the abbreviations in the selected notes. Filter by initials or name and click the entry to open its source. Ask “What does OSPF stand for?” for the exact text of matching entries, including different meanings if present. A direct match skips both models, even with Thinking on. Questions without a glossary match use the usual Ask workflow.
- **Flashcard** above an answer lets you edit the question and choose which passages to keep. The saved answer retains clickable citations. Open **Flashcards** in the sidebar to review cards for your current filters. Choose **Show answer** to check your recall. **Again** schedules a card in 10 minutes. **Got it** increases the interval through 1, 3, 7, 14 and 30 days. Use **Review all** to practice early.
- Cards are saved only in this browser for the current site address. They remain after you delete a chat. Use **Delete** while reviewing to remove a card. Clearing site data also removes the deck. A saved card retains its original quotes if the underlying notes change, so its old reader links can expire.
- Choosing a subject, unit or collection narrows every search, including follow-up searches. Changing filters starts a new chat. A follow-up can reuse the preceding question.
- Use the refresh button at the bottom of the sidebar after editing notes. The app also scans on startup. Text search becomes available before embeddings finish.

### Simplify an answer or search the web

Use **Simplify** above an answer or start an Ask question with `@simple`. pin searches afresh and asks the local model to explain the idea in plain language. You can keep **Detailed** or **Comprehensive** depth. Click a citation to check the original wording. If the draft only copies passages or fails verification, pin tries once more. If that fails, the source cards stay available for inspection.

| Type in Ask | What pin uses |
| --- | --- |
| `@simple Explain how a relay works` | Local notes, with a beginner-friendly explanation |
| `@websearch How does a relay work?` | Web search snippets for this question |
| `@websarch @simple How does a relay work?` | A simpler explanation of web results. Both spellings and either prefix order work. |

Use `@websearch` in **Ask** for a standalone question. pin looks up the question in your current library filters. It groups words from matching passages by subject and asks the selected local model to write a search query. This helps distinguish different uses of a term. An explicit topic in your question takes priority. If there are no matches, the model works from your question alone. If the model cannot write a valid query, the search stops before contacting a provider.

**What leaves your machine?** The provider receives the generated query, which can include terms drawn from your notes and reveal what you study. Leave private material out of web questions. pin keeps the passages, subject labels, filters and previous turns local. It blocks web questions with a reader passage attached. Anyone who can reach your pin server can use its search allowance.

pin tries [DuckDuckGo's HTML search](https://safe.duckduckgo.com/duckduckgo-help-pages/features/non-javascript) first. If the search fails, requires a browser check or provides no usable snippets, pin automatically tries [Firecrawl](https://www.firecrawl.dev/search) once with the same query. Both requests work without a key. Firecrawl has [daily limits per IP address](https://docs.firecrawl.dev/rate-limits). Web search requires internet access. Ollama runs the model locally.

The answer shows the provider and the query. When the rewrite adds a distinguishing term, pin checks for matching vocabulary in the result titles and snippets. This check can miss synonyms or accept a different meaning. Only web snippets can support a web answer. Check **Cited web snippets** for the exact wording. A citation opens the original website in a new tab. If the query picked the wrong meaning, name the field in your next question.

**Ask again** and **Simplify** run a fresh search starting with DuckDuckGo. A new question without the web prefix uses your notes. The **Search** tab always searches the local index and treats prefixes as ordinary text.

After upgrading a running service, run `systemctl --user restart folio.service` on the computer running pin and reload the page. Saved chats remain readable.

### Read and write side by side

**Chat** and **Notebook** share the left side. Open a citation, quick match, glossary entry, or flashcard reference to bring up the reader on the right. Switch between the tabs while the lecture stays at the same passage. On a narrow screen, use the back arrow to return to your work and **Reader** to resume the lecture.

- Choose **Notebook → New note** or **Take notes** in the reader. Give your note a title, choose a subject and optionally set the unit. The editor accepts plain text and Markdown.
- **Add quote** inserts text you selected in the reader, or the cited highlight when there is no selection. The quote includes the lecture title and location when available.
- **Save note** or **Ctrl+S** (**⌘S** on Mac) writes the note to the selected subject's KnowledgeBase. Open **My notes** to edit it later. If another editor changed it, you can save a separate copy.
- Unsaved drafts stay in this browser. **Discard draft** removes a local draft. Saved notes are available to every device that can reach the server.
- For subjects with a converted knowledge base, saved files live in `KnowledgeBase/notes/pin/` under the configured subject folder. Each note has a stable filename, a YAML header and a Markdown body. The app indexes this folder alongside the generated manifest and leaves the converted lectures and manifest alone. Subjects whose root already contains the manifest use `notes/pin/` under that root.
- Keyword and exact search work immediately after saving. Semantic search catches up in the background. Use **My notes** in the collection filter to search personal notes alone, or **All collections** to include lectures. Filters still apply after saving.

### Run pin as a systemd user service

The user service keeps its existing `folio.service` name. Upgrading leaves browser preferences, flashcards, drafts and earlier saved conversations intact.

The [pin service](systemd/folio.service) uses the `.env` environment in the `RAG` checkout under your home directory and serves your notes on this computer's Tailscale IPv4 address at port 8765. Stop any copy running in a terminal with Ctrl+C before enabling the service. Run this command as your usual user from any directory.

```bash
systemctl --user enable --now "$HOME/RAG/systemd/folio.service"
```

This links the unit in the project directory. Leave it there. With user lingering enabled, pin starts at boot and continues after logout. Check with `loginctl show-user "$USER" -p Linger`. If it shows `Linger=no` and you want startup before login, run `loginctl enable-linger "$USER"`.

pin looks up the Tailscale address on each start and retries after 15 seconds if the address is unavailable or the process fails. It waits briefly for the existing local Ollama service. If Ollama is still offline, keyword search remains available. Refresh the library after Ollama starts.

```bash
systemctl --user status folio.service
journalctl --user -u folio.service -n 50 --no-pager
printf 'http://%s:8765/\n' "$(tailscale ip -4)"
```

Use `systemctl --user restart folio.service` after changing the Python code. If you edit the unit file, run `systemctl --user daemon-reload` first. To stop pin and remove automatic startup, run `systemctl --user disable --now folio.service`.

### Open pin on another Tailscale device manually

On the computer with the notes, stop the old server with Ctrl+C and run the following from the project directory.

```bash
.env/bin/python main.py serve --host "$(tailscale ip -4)"
```

Keep the terminal open. On the other device, connect to Tailscale and open the exact `http://` URL printed by pin. You can also specify the server's IPv4 address directly with `--host`. The app listens only on the selected address. Ollama stays on localhost.

pin has no login. Anyone able to reach this port can read the notes, send queries, and create or edit personal notebook entries. The notebook does not edit converted lectures. Use a trusted network and restrict access to your devices. If Firefox cannot connect, check the server's Tailscale IP and whether the device is allowed to reach TCP port 8765. For use on just the computer with the notes, run the default command without `--host`.

### Read the surrounding lecture

- **Previous** and **Next** move between the distinct citations in an answer. Repeated citations to the same passage count once. Each move loads the lecture afresh.
- Use the magnifying glass in the reader to **find text within the open lecture**. Enter and Shift+Enter move through matches. Ctrl+F or ⌘F opens this tool when the reader has focus. Escape closes it. **Highlight** returns to the original citation.
- Select text in the reader, even across several pages, and click **Ask about this**. With no selection, pin uses the active find match or the cited highlight. The chosen passage appears above the question. Type a question or press Send to request a simple explanation. The × removes the passage. **Add quote** can insert the same material into your notebook.
- Reader questions send a document reference and character offsets. The server looks up the text in the current index and checks that the source is unchanged and within the selected filters. A short selection includes its surrounding sentence when available. For longer selections, pin reads the passage in order across as many model requests as needed. The explanation must cite a selected span. Use “quote directly” to return the entire selection verbatim.

Click any source card to open the full note. In Search, the highlighted passage is chosen by matching your search words. In Ask, each inline citation highlights the exact passage next to that citation. A source card with several citations opens the first one.

Scroll through the note or use **Contents** to jump between pages, slides, or headings. **Highlight** returns to the cited text. Expand the reader for more space or close it to return to the full workspace. Use **Open original** to check a converted page or slide image and **Full source text** for the underlying Markdown. The reader uses the same text cleanup as the index, so it can omit repeated headers and figure OCR. The source text view preserves the complete note body.

If a note changes after a chat, refresh the library and ask again. Old links to changed or removed passages expire to avoid highlighting an unrelated section.

### Check Ollama

```bash
.env/bin/python main.py status
ollama list
```

The app contacts the local Ollama service at `127.0.0.1:11434`. If it isn't running, start `ollama serve` in another terminal.

The browser and CLI default to **Llama 3.1 8B**. If Llama isn't installed, pin uses Mistral 7B when available. The browser remembers your selection in the top right and uses it in place of the default. Switching models reuses the existing note index.

**Thinking** is pin's search planning step. It prefers `qwen3:4b-instruct` independently of the answer model. [Qwen3 4B Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) returns search phrases directly. If Instruct is missing, pin can use `qwen3:4b` with Ollama's [thinking option](https://docs.ollama.com/capabilities/thinking). If neither planner is available or the plan is invalid, pin continues with the indexed matches. Turn off Thinking or pass `--no-thinking` to skip this step.

See [First run](#first-run) for installation. To use Mistral as the answer model, run `ollama pull mistral:7b` and choose it in the model menu.

## Add subjects

Create a folder under `data/notes/`. The folder name becomes the subject. Add UTF-8 Markdown, plain text, or reStructuredText files anywhere inside. For example, `data/notes/Operating Systems/processes.md` adds **Operating Systems**. Refresh in the app or run `.env/bin/python main.py index`.

To keep notes outside this project, edit your local `subjects.json`, created from [subjects.example.json](subjects.example.json). Paths can start with `~` or be relative to the project.

```json
{
  "Computer Networks": "../example-notes/networks",
  "Operating Systems": "../example-notes/systems"
}
```

The folder determines the subject. Optional YAML on a note supplies filters and display information.

```markdown
---
title: CPU scheduling
unit: 2
collection: Lectures
---

## Round robin

Each process receives a time slice.
```

### Converted computer networks notes

The loader reads `KnowledgeBase/metadata/manifest.json` and follows converted Markdown entries in `notes/`. Add new standalone notes outside the generated `KnowledgeBase` folder. Editable standalone notes take priority over matching archived copies. The default scope includes course materials, lab programs and standalone notes. It skips generated navigation, raw assets and the ns-3 collections.

To include ns-3 documentation, examples, figures and source, add `"include_simulator": true` alongside `"path"` in the existing Computer Networks entry in `subjects.json`. This substantially increases CPU indexing time. Simulation traces and packet dumps remain excluded. Raw PDFs, Office documents and images need conversion to text before indexing. The app uses extracted text and displays linked original pages for verification. It does not run OCR.

### Kurose and Ross

The optional converter targets a specific fifth-edition scan. Supply your own matching PDF. After conversion, the following `subjects.json` configuration excludes the old Docling conversion and indexes the corrected file. Use this mapping only if the replacement file exists. Refresh stops if the replacement goes missing, preserving the previously indexed library. Back up the managed folder with your notes.

```json
{
  "Computer Networks": {
    "path": "../example-notes/networks",
    "replacements": {
      "computernetworks_kurose_ross.md": "data/books/kurose-ross/notes/computernetworks_kurose_ross.md"
    }
  }
}
```

The reader numbers pages by **PDF page**, including the cover. Click **Open original** for the corresponding page image. The converted text uses the PDF’s embedded OCR, with paragraph reflow, header filtering and corrections verified against the scan. Some diagram labels, tables and formulas can still contain OCR errors. Image-only pages, including index pages, remain available in the reader.

To reproduce the conversion from the matching PDF, install Poppler’s `pdftotext` and Ghostscript, then run these commands in the project directory. The converter checks the PDF digest before applying edition-specific corrections. Omit `--render` to reuse existing images.

```bash
.env/bin/python tools/convert_kurose.py --pdf ../example-notes/networks/computernetworks_kurose_ross.pdf --render
.env/bin/python main.py index
```

## CLI

```bash
.env/bin/python main.py index
.env/bin/python main.py ask "What is Ethernet?" --depth comprehensive
.env/bin/python main.py ask "@simple How does a relay work?"
.env/bin/python main.py ask "@websearch @simple How does a relay work?"
.env/bin/python main.py ask "What is Ethernet?" --quotes
.env/bin/python main.py ask "How does TCP slow start work?" --unit 4
.env/bin/python main.py ask "What are the seven OSI layers?" --no-thinking
.env/bin/python main.py ask "What is Shannon capacity?" --model mistral:7b
.env/bin/python main.py search "Shannon capacity" --subject "Computer Networks" -k 3
.env/bin/python main.py search "routing" --collection "Lab programs" --lexical
```

The CLI queries the saved snapshot. If the index is empty, the first question builds the text index. Run `index` to refresh the snapshot and resume embeddings. Use `index --lexical` for text-only indexing.

The browser and CLI request explanations by default. For direct API requests, send `"style": "explain"` or `"style": "simple"` to `/api/query`. Use `"style": "quotes"` for the equivalent of `--quotes`. Ordinary note questions without a style retain the old single-passage citation format for compatibility.

## Retrieval and grounding

- The search combines BM25 keyword scores with cosine similarity, removes near-duplicates and prioritizes distinct lectures. The glossary finds parenthesized abbreviation pairs with matching initials. Only unambiguous pairs within the selected filters expand searches.
- For broad questions, pin searches for missing aspects using headings, planner suggestions and vocabulary for networking topics. Numbered lists can trigger searches for each component. Focused questions about standard Ethernet frame size distinguish frame limits from payload limits.
- When a slide lists several variants under a shared abbreviation, pin looks up the shorter names used in chapters and reads the matching sections or paragraphs in the same document. For example, a question about ARQ can reach the sections on Stop-and-Wait, Go-Back-N and Selective Repeat even if those sections omit the abbreviation.
- A rejected opening sentence can leave a supported explanation intact. When important details are missing, pin can show a separate quotation with a link to the exact text. Brief answers skip these additions.
- When a process spans chunks, pin checks the next passages in the same lecture for numbered steps. It can reorder a scrambled slide by its printed step numbers while keeping the citation offsets. Detailed answers that skip or reorder a recognized procedure fall back to the original steps. Questions about a particular condition retain the nearby sentence describing its consequence.
- The model returns sentences with evidence IDs. pin checks these against the retrieved passages, including terminology, quantities, units and negations. The server supplies the original text and offsets. The browser verifies each quoted span before displaying the sentence.
- For a step that also describes its outcome, pin can add a second citation from the same prompt when it supplies the missing support. Checks for swapped properties and measurement limits treat each comparison column separately. These checks cannot prove the meaning of every paraphrase. When verification fails, pin can omit a sentence or show labeled excerpts. Verify diagrams, formulas and OCR against the original pages. Flashcards save the selected source text.

### When a source exceeds the model window

The index uses small chunks for embeddings. Ask reopens each matched note, checks the indexed text, then reads the relevant pages, paragraphs and named sections from the same text as the reader. Overlapping matches share a single continuous range. The start of the first contributing chunk remains the origin of the reader link, so older links still work without rebuilding the index.

The planner, quote selector and explanation model process the evidence in batches. Each request reserves space for the question, instructions, formatting and model output. pin estimates token use locally and retries a smaller batch if Ollama reports that the prompt used the response allowance. An individual passage too large for a window is split at a text boundary with exact Unicode offsets. Answer depth still controls search breadth and the requested answer length.

For a multi-window explanation, pin verifies each draft against the passages in that window. It then combines the cited original passages for a fresh synthesis when the evidence can be reduced. If the selected evidence still needs several windows and cannot shrink further, pin can retain the individually verified sentences. Selection and verification can miss relevant detail. Long requests can take several model calls, particularly with Thinking enabled.

This design draws on [multi-stage document processing](https://aclanthology.org/2022.acl-long.112/) and [extractive compression for retrieval](https://arxiv.org/abs/2310.04408). [Research on long-context question answering](https://aclanthology.org/2024.tacl-1.9/) found that models can miss relevant material in the middle of an input. [Ollama’s context documentation](https://docs.ollama.com/context-length) explains the extra memory needed for a larger window.

## Storage and fresh requests

- SQLite holds the knowledge base in `data/study.sqlite3`. This includes document metadata, text chunks, full-text search terms and document embeddings. Refresh indexes changed files and removes deleted documents. Background indexing pauses between batches while answering.
- pin has no application result cache. Each question searches the current index or makes a fresh web search. Semantic search embeds the question again and reads fresh document vectors. Each generated answer makes a fresh model request. Each reader request opens the source file again. Matching text can produce identical answers because generation uses zero temperature.
- pin sends `keep_alive=0` on embedding, planner and answer calls to ask Ollama to unload the model after each request. This can slow down indexing and repeated questions. Stopping a request closes the Ollama stream at the next response chunk. The time shown with sources measures retrieval.
- Browser requests and server responses use `no-store`. The chat history lives in this browser for the current site address. Each tab remembers its open chat. History includes the text you submit, generated web queries, attached passages, answers and citation details. Clearing site data removes the history. Use **Delete chat** to remove a single conversation. If storage is full or blocked, pin warns you to copy the message before leaving.
- Preferences, notebook drafts and explicitly saved flashcards are stored separately in this browser. Saving a notebook entry writes a file to the knowledge base.

## Verify

```bash
.env/bin/python -m unittest discover -s tests -v
node tests/browser.test.js
.env/bin/python evaluate.py --lexical
.env/bin/python evaluate.py --audit
.env/bin/python evaluate.py
```

The Python tests use temporary files and an in-memory Ollama HTTP transport. The optional browser-script tests use Node.js 22 with a simulated DOM. The keyword evaluation checks the first four results of 12 Computer Networks questions. The offline audit verifies the indexed text against the note files, inspects the quote, explanation and plain-language input windows for 20 questions, and checks cross-page selections, the glossary, quick matches and OSI reader links. It also checks the order of the DNS and TCP steps and the supporting passages for unknown destinations and the Ethernet minimum frame size. These tests measure retrieval and citation integrity. Answer quality needs separate review with the running model. The hybrid evaluation requires local Ollama and a completed embedding pass.

### Review generated answers

The [50-question set](qa/questions.md) covers Ethernet, the physical layer, routing, transport and applications. Use it with your own indexed notes and a running local Ollama server. Each invocation asks every question afresh and writes a new, private JSONL file under `data/evaluation/`. The terminal shows the output path and progress. Add `--thinking` to enable search planning.

```bash
.env/bin/python -m qa.collect
```

Review the displayed answer, its cited text and any warnings together. A matching offset confirms that a citation points to that passage. Check separately that the passage supports the claim and that the answer addresses each part of the question. Keep the JSONL file local because it contains excerpts from your notes.
