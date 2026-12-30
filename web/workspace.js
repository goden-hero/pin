"use strict";

// Chat and the notebook share one column. The reader keeps its own scroll
// position while switching between them or returning from the mobile view.
let lectureRequest, activeSource, originatingPanel, sourceLink;
let readerExpanded = false;
let scans = [], scanIndex = 0;
const desk = $("desk"), readerPane = $("readerPane");

function showSide(notes) {
  $("chatTab").setAttribute("aria-pressed", String(!notes));
  $("notesTab").setAttribute("aria-pressed", String(notes));
  $("chatFilters").hidden = $("chatArea").hidden = notes;
  $("notebook").hidden = !notes;
  desk.classList.toggle("writing", notes);
  closeMenu();
  if (notes) clearQuick();
  returnToDesk();
}
function showChat() { showSide(false); }
$("chatTab").onclick = showChat;
$("notesTab").onclick = () => {
  showSide(true);
  if (!editing) showLibrary();
};

function expandReader(value) {
  readerExpanded = value;
  document.body.classList.toggle("reader-expanded", value);
  $("focusReader").replaceChildren(icon(value ? "split" : "widen"));
  $("focusReader").title = value ? "Return to split view" : "Expand reader";
  $("focusReader").setAttribute("aria-label", $("focusReader").title);
}
function returnToDesk() {
  expandReader(false);
  document.body.classList.remove("reader-front");
}
function closeReader() {
  closeFind();
  lectureRequest?.abort();
  scans = [];
  returnToDesk();
  document.body.classList.remove("with-reader");
  $("resumeReader").hidden = readerPane.hidden = true;
  $("lecture").replaceChildren();
  sourceLink?.removeAttribute("aria-current");
  activeSource = null;
  if (originatingPanel && $("notebook").hidden && !originatingPanel.open) originatingPanel.showModal();
  originatingPanel = null;
  sourceLink?.focus({preventScroll: true});
  sourceLink = null;
  citationNavigation(null);
}
function scrollLecture(id) {
  if (id === "top") { $("readerScroll").scrollTop = 0; return; }
  const node = $(id);
  if (!node || !$("lecture").contains(node)) return;
  if (id === "markdown") node.open = true;
  node.scrollIntoView({block: id === "evidence" ? "center" : "start"});
}
function showScan(index) {
  if (!Number.isInteger(index) || index < 0 || index >= scans.length) return;
  scanIndex = index;
  $("scanNumber").value = index + 1;
  $("previousScan").disabled = !index;
  $("nextScan").disabled = index === scans.length - 1;
  const panel = $("originalPanel"), image = $("originalPage");
  $("scanStatus").textContent = "Opening original…";
  image.hidden = true;
  image.alt = scans[index].label || "Original page " + (index + 1);
  image.src = scans[index].url;
  if (!panel.open) panel.showModal();
  panel.scrollTop = 0;
}
$("originalPage").onload = () => {
  $("scanStatus").textContent = "";
  $("originalPage").hidden = false;
};
$("originalPage").onerror = () => {
  $("scanStatus").textContent = "Original page unavailable. Refresh the library and try again.";
};
$("previousScan").onclick = () => showScan(scanIndex - 1);
$("nextScan").onclick = () => showScan(scanIndex + 1);
$("scanTools").onsubmit = event => {
  event.preventDefault();
  showScan(Number($("scanNumber").value) - 1);
};
$("originalPanel").onkeydown = event => {
  if (event.target === $("scanNumber") || event.altKey || event.metaKey || event.ctrlKey) return;
  if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
    event.preventDefault();
    showScan(scanIndex + (event.key === "ArrowRight" ? 1 : -1));
  }
};
// Store only the currently displayed match. Each search walks the open lecture.
let findTimer, currentMatch;
function clearMatch() {
  if (currentMatch) currentMatch.block.classList.remove("find-current");
  currentMatch = null;
  globalThis.CSS?.highlights?.delete("pin-find");
}
function closeFind() {
  clearTimeout(findTimer);
  clearMatch();
  $("findBar").hidden = true;
  $("findLecture").setAttribute("aria-expanded", "false");
  $("findText").value = $("findCount").textContent = "";
}
function showFind() {
  $("findBar").hidden = false;
  $("findLecture").setAttribute("aria-expanded", "true");
  $("findText").focus();
  $("findText").select();
}
function markMatch({block, index, text}) {
  block.classList.add("find-current");
  if (globalThis.CSS?.highlights && globalThis.Highlight) {
    // A match may straddle the existing citation mark. Leave that DOM intact.
    const range = document.createRange();
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    let start = index, end = index + text.length;
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (start >= 0 && start <= node.length) range.setStart(node, start);
      if (end <= node.length) {
        range.setEnd(node, end);
        CSS.highlights.set("pin-find", new Highlight(range));
        break;
      }
      start -= node.length;
      end -= node.length;
    }
  }
  block.scrollIntoView({block: "center"});
}
function findInLecture(delta = 0) {
  clearTimeout(findTimer);
  const value = $("findText").value.trim();
  const wanted = delta && currentMatch?.query === value ? currentMatch.number + delta : 1;
  clearMatch();
  let count = 0, first, last;
  if (value) {
    const literal = value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
    const pattern = new RegExp(literal, "giu");
    for (const block of $("lecture").querySelectorAll("[data-pos]")) {
      for (const match of block.textContent.matchAll(pattern)) {
        count++;
        last = {number: count, block, index: match.index, text: match[0], query: value};
        if (count === 1) first = last;
        if (count === wanted) currentMatch = last;
      }
    }
  }
  if (!currentMatch) currentMatch = wanted < 1 ? last : first;
  $("findCount").textContent = currentMatch ? currentMatch.number + " / " + count : value ? "No matches" : "";
  $("findNext").disabled = $("findPrev").disabled = !currentMatch;
  if (currentMatch) markMatch(currentMatch);
}
$("findLecture").onclick = () => $("findBar").hidden ? showFind() : closeFind();
$("findClose").onclick = () => { closeFind(); $("findLecture").focus(); };
$("findText").oninput = () => {
  clearTimeout(findTimer);
  clearMatch();
  findTimer = setTimeout(() => findInLecture(), 160);
};
$("findBar").onsubmit = event => { event.preventDefault(); findInLecture(1); };
$("findPrev").onclick = () => findInLecture(-1);
$("findText").onkeydown = event => {
  if (event.key === "Enter" && event.shiftKey) {
    event.preventDefault();
    findInLecture(-1);
  }
};
function offsetInNote(node, index) {
  const block = (node.parentElement?.closest("[data-pos]") || node.closest?.("[data-pos]"));
  if (!block) return NaN;
  const prefix = document.createRange();
  prefix.selectNodeContents(block);
  prefix.setEnd(node, index);
  // DOM positions use UTF-16 units. Python indexes Unicode code points.
  return Number(block.getAttribute("data-pos")) + Array.from(prefix.toString()).length;
}
function readerPassage() {
  const root = $("lecture").querySelector("article");
  if (!root) return null;
  const selection = window.getSelection();
  if (selection?.rangeCount && !selection.isCollapsed &&
      root.contains(selection.anchorNode) && root.contains(selection.focusNode)) {
    const range = selection.getRangeAt(0);
    return {start: offsetInNote(range.startContainer, range.startOffset),
      end: offsetInNote(range.endContainer, range.endOffset), text: selection.toString().trim()};
  }
  if (currentMatch) {
    const {block, index, text} = currentMatch;
    const start = Number(block.getAttribute("data-pos")) + Array.from(block.textContent.slice(0, index)).length;
    return {start, end: start + Array.from(text).length, text};
  }
  return {start: Number(root.getAttribute("data-start")), end: Number(root.getAttribute("data-end")),
    text: Array.from(root.querySelectorAll("mark"), mark => mark.textContent).join(" ")};
}
$("askPassage").onmousedown = event => event.preventDefault();
$("askPassage").onclick = () => {
  const part = readerPassage();
  if (!part || !part.text || !(part.end > part.start) || part.end - part.start > 1250) {
    $("readerStatus").hidden = false;
    $("readerStatus").textContent = "Select a short passage in the lecture body and try again.";
    return;
  }
  $("readerStatus").hidden = true;
  showChat();
  setMode("ask");
  attachPassage({address: [activeSource.id, part.start, part.end].join("/"),
    title: activeSource.title, text: part.text});
  $("question").focus();
};

function fillLecture(page) {
  // Only import the escaped lecture produced by our own reader. Reuse the
  // server's mark elements, even when a quote crosses paragraphs or table cells.
  const note = page.querySelector("main");
  if (!note?.querySelector("#evidence")) throw new Error("This passage is no longer available.");
  const contents = $("contents");
  contents.replaceChildren(new Option("Contents", ""));
  for (const item of page.querySelectorAll("nav a")) {
    contents.add(new Option(item.textContent, item.getAttribute("href").slice(1)));
  }
  // Follow only server-generated links. A lecture may have gaps in its scans.
  scans = Array.from(note.querySelectorAll(".page a"), (item, index) => {
    item.onclick = event => {
      event.preventDefault();
      showScan(index);
    };
    return {url: item.getAttribute("href"), label: item.parentElement?.querySelector("span")?.textContent};
  });
  $("scanKind").textContent = scans.every((s, i) => s.label === "Page " + (i + 1)) ? "Page" : "Scan";
  $("scanNumber").max = scans.length;
  $("scanCount").textContent = "of " + scans.length;
  $("lecture").replaceChildren(...note.children);
  $("readerTools").hidden = false;
  $("readerStatus").hidden = true;
  $("quote").disabled = saving;
  $("readerScroll").focus({preventScroll: true});
  scrollLecture("evidence");
}
function citationNavigation(link) {
  // Follow the actual citation links in the active answer. Repeated references
  // count once and two highlights in the same note remain separate stops.
  const row = link?.closest(".turn");
  const links = row ? row.querySelectorAll("a.cite") : [];
  const unique = Array.from(new Map(Array.from(links, a => [a.href, a])).values());
  const index = unique.findIndex(a => a.href === link.href);
  $("citationBar").hidden = unique.length < 2 || index < 0;
  $("citationCount").textContent = index < 0 ? "" : "Passage " + (index + 1) + " of " + unique.length;
  $("prevCitation").disabled = index < 1;
  $("nextCitation").disabled = index < 0 || index + 1 === unique.length;
  $("prevCitation").onclick = index > 0 ? () => unique[index-1].click() : null;
  $("nextCitation").onclick = index >= 0 && index + 1 < unique.length ? () => unique[index+1].click() : null;
}
async function openLecture(link, hit) {
  citationNavigation(link);
  closeFind();
  lectureRequest?.abort();
  const request = lectureRequest = new AbortController();
  originatingPanel = [$("termsPanel"), $("cardsPanel")].find(panel => panel.open);
  originatingPanel?.close();
  closeMenu();
  sourceLink?.removeAttribute("aria-current");
  sourceLink = link;
  link.setAttribute("aria-current", "true");
  activeSource = hit;
  document.body.classList.add("with-reader", "reader-front");
  readerPane.hidden = $("resumeReader").hidden = false;
  $("readerTitle").textContent = hit.title;
  $("readerTitle").title = hit.title;
  $("readerStatus").textContent = "Opening lecture…";
  $("readerStatus").hidden = false;
  $("readerTools").hidden = true;
  $("lecture").replaceChildren();
  $("readerScroll").scrollTop = 0;
  $("quote").disabled = true;
  try {
    const response = await fetch(link.href.split("#")[0], {signal: request.signal, cache: "no-store"});
    if (!response.ok) throw new Error(response.status === 410 ?
      "This note has changed. Refresh the library and search again." : "Could not open this passage.");
    const html = await response.text();
    if (!request.signal.aborted) fillLecture(new DOMParser().parseFromString(html, "text/html"));
  } catch (error) {
    if (!request.signal.aborted) $("readerStatus").textContent = error.message;
  }
}
$("contents").onchange = () => {
  scrollLecture($("contents").value);
  $("contents").value = "";
};
$("jump").onclick = () => { closeFind(); scrollLecture("evidence"); };
$("resumeReader").onclick = () => document.body.classList.add("reader-front");
$("backToDesk").onclick = returnToDesk;
$("closeReader").onclick = closeReader;
$("focusReader").onclick = () => expandReader(!readerExpanded);
$("closeOriginal").onclick = () => $("originalPanel").close();

// A draft is private to this browser. Only Save writes a Markdown file and
// updates retrieval. Keep multiple drafts so a new question never costs work.
const draftsKey = "pin.drafts.v1";
let drafts = {}, savedNotes = [], subjectNames = [];
let editing = null, saving = false, libraryRequest = 0;
function readDrafts() {
  const stored = JSON.parse(localStorage.getItem(draftsKey) || "{}");
  return Object.fromEntries(Object.entries(stored).filter(([key, entry]) =>
    /^draft-[\d-]+$/.test(key) && typeof entry?.title === "string" && typeof entry.body === "string"));
}
try { drafts = readDrafts(); } catch {}

function writeDrafts() {
  try {
    // Merge just this draft so another tab's unrelated work is not discarded.
    const saved = readDrafts();
    if (drafts[editing.key]) saved[editing.key] = drafts[editing.key];
    else delete saved[editing.key];
    localStorage.setItem(draftsKey, JSON.stringify(saved));
    drafts = saved;
    return true;
  }
  catch { return false; }
}
function noteFields() {
  return {title: $("noteTitle").value, body: $("noteBody").value,
    subject: $("noteSubject").value, unit: $("noteUnit").value,
    id: editing.id || "", version: editing.version || ""};
}
function wordCount() {
  const count = $("noteBody").value.match(/\S+/g)?.length || 0;
  $("wordCount").textContent = count + (count === 1 ? " word" : " words");
}
function rememberDraft() {
  if (!editing || saving) return;
  drafts[editing.key] = {...noteFields(), updated: Date.now()};
  $("saveStatus").textContent = writeDrafts() ? "Draft saved in this browser" :
    "Browser storage unavailable. Save this note before leaving.";
  $("discardNote").hidden = false;
  wordCount();
}
function noteRow(note, action, draft) {
  const label = note.title || "Untitled note";
  const row = button("note-row", label, action);
  const detail = [note.subject, note.unit && "Unit " + note.unit].filter(Boolean).join(" · ");
  const date = new Date(note.updated).toLocaleDateString(undefined, {day: "numeric", month: "short"});
  const text = element("span");
  text.append(element("strong", "", label), element("small", "", detail));
  row.append(icon(draft ? "pencil" : "journal"), text, element("small", "", draft ? "Draft" : date));
  return row;
}
function drawNotes() {
  const filter = $("noteFilter").value.trim().toLowerCase();
  const matches = item => [item.title, item.subject, item.unit && "Unit " + item.unit]
    .join(" ").toLowerCase().includes(filter);
  const items = savedNotes.filter(matches);
  const pending = Object.entries(drafts).filter(([, item]) => matches(item))
    .sort(([, a], [, b]) => b.updated - a.updated);
  $("draftList").replaceChildren(...pending.map(([key, item]) =>
    noteRow(item, () => editNote(item, key), true)));
  $("libraryStatus").textContent = items.length ? "Saved in KnowledgeBase" :
    filter ? "No saved notes match this filter." : "Save your first note to include it in search and answers.";
  $("noteList").replaceChildren(...items.map(note =>
    noteRow(note, () => openSaved(note.id), false)));
}
async function noteAPI(path = "", data) {
  const options = {cache: "no-store"};
  if (data) {
    options.method = "POST";
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(data);
  }
  const response = await fetch("/api/notes" + path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || "Could not access the notebook.");
    error.conflict = response.status === 409;
    throw error;
  }
  return result;
}
async function showLibrary() {
  if (saving) return;
  const seq = ++libraryRequest;
  editing = null;
  $("editor").hidden = true;
  $("library").hidden = false;
  $("noteFilter").value = "";
  $("newNote").disabled = !subjectNames.length && !subjects.length;
  drawNotes();
  $("libraryStatus").textContent = "Loading notes…";
  try {
    const data = await noteAPI();
    if (seq !== libraryRequest) return;
    subjectNames = data.subjects;
    $("newNote").disabled = !subjectNames.length;
    savedNotes = data.notes;
    drawNotes();
  } catch {
    if (seq === libraryRequest) $("libraryStatus").textContent = "Cannot load saved notes. Browser drafts are still available.";
  }
}
async function openSaved(id) {
  const seq = ++libraryRequest;
  try {
    const note = await noteAPI("/" + id);
    if (seq === libraryRequest) editNote(note);
  } catch (error) {
    if (seq === libraryRequest) $("libraryStatus").textContent = error.message;
  }
}
function editNote(note = {}, key = "draft-" + Date.now() + "-" + Math.floor(Math.random()*1e8)) {
  if (saving) return;
  libraryRequest++;
  editing = {key, id: note.id, version: note.version};
  showSide(true);
  $("library").hidden = true;
  $("editor").hidden = false;
  $("noteTitle").value = note.title || "";
  $("noteBody").value = note.body || "";
  $("noteUnit").value = note.unit ?? activeSource?.unit ?? $("unit").value;
  const names = [...new Set([...subjectNames, ...subjects.map(s => s.subject)])];
  const initial = note.subject || activeSource?.subject || subject || names[0] || "";
  if (initial && !names.includes(initial)) names.unshift(initial);
  $("noteSubject").replaceChildren(...names.map(name => new Option(name, name)));
  $("noteSubject").value = initial;
  $("noteSubject").disabled = Boolean(note.id);
  $("discardNote").hidden = !drafts[key];
  $("saveCopy").hidden = true;
  $("saveStatus").textContent = drafts[key] ? "Browser draft" : note.id ? "Saved in KnowledgeBase" : "Markdown · Save to add to KnowledgeBase";
  wordCount();
  (note.title ? $("noteBody") : $("noteTitle")).focus();
}
function setSaving(value) {
  saving = value;
  for (const id of ["saveNote", "noteTitle", "noteBody", "noteUnit", "discardNote", "saveCopy", "allNotes", "quote"]) {
    $(id).disabled = value;
  }
  $("noteSubject").disabled = value || Boolean(editing.id);
}
async function saveNote(copy = false) {
  if (!editing || saving || !$("editor").reportValidity()) return;
  const payload = noteFields();
  if (copy) { payload.id = ""; payload.version = ""; }
  setSaving(true);
  $("saveStatus").textContent = "Saving…";
  try {
    const saved = await noteAPI("", payload);
    editing.id = saved.id;
    editing.version = saved.version;
    $("noteTitle").value = saved.title;
    $("noteUnit").value = saved.unit;
    delete drafts[editing.key];
    writeDrafts();
    $("saveCopy").hidden = $("discardNote").hidden = true;
    $("saveStatus").textContent = "Saved in KnowledgeBase · Searchable now";
    refreshStatus();
  } catch (error) {
    $("saveStatus").textContent = error.message;
    $("saveCopy").hidden = !error.conflict;
  } finally {
    setSaving(false);
  }
}
$("editor").oninput = rememberDraft;
$("editor").onsubmit = event => { event.preventDefault(); return saveNote(); };
$("saveCopy").onclick = () => saveNote(true);
$("discardNote").onclick = () => {
  if (!confirm("Discard this browser draft? Saved notes will stay in KnowledgeBase.")) return;
  delete drafts[editing.key];
  writeDrafts();
  showLibrary();
};
$("newNote").onclick = () => editNote({subject: subject || subjectNames[0], unit: $("unit").value});
$("allNotes").onclick = showLibrary;
$("noteFilter").oninput = drawNotes;
$("takeNotes").onclick = () => {
  if (!editing) editNote();
  else { showSide(true); $("noteBody").focus(); }
};
$("quote").onmousedown = event => event.preventDefault();
$("quote").onclick = () => {
  if (!activeSource || saving) return;
  const selection = window.getSelection();
  const article = $("lecture");
  const selected = selection && article.contains(selection.anchorNode) && article.contains(selection.focusNode)
    ? selection.toString().trim() : "";
  const text = selected || currentMatch?.text ||
    Array.from(article.querySelectorAll("mark"), mark => mark.textContent).join("\n");
  if (!text.trim()) return;
  if (!editing) editNote({title: activeSource.title.slice(0, 200)});
  else showSide(true);
  const field = $("noteBody");
  let location = activeSource.location || activeSource.heading;
  if (selected) {
    const range = selection.getRangeAt(0);
    const pages = [range.startContainer, range.endContainer].map(node =>
      (node.parentElement?.closest("section")?.querySelector(".page span"))?.textContent);
    location = [...new Set(pages.filter(Boolean))].join(" – ");
  } else if (currentMatch) {
    location = currentMatch.block.closest("section")?.querySelector(".page span")?.textContent || "";
  }
  const source = [activeSource.title, location].filter(Boolean).join(" · ");
  const quote = "> " + text.replace(/\n/g, "\n> ") + "\n\n— " + source + "\n\n";
  const at = field.selectionEnd;
  const insert = (at && !field.value.slice(0, at).endsWith("\n\n") ? "\n\n" : "") + quote;
  if (field.value.length + insert.length > 50000) {
    $("saveStatus").textContent = "Select a shorter passage. This note has a 50,000-character limit.";
    return;
  }
  field.setRangeText(insert, at, at, "end");
  field.focus();
  rememberDraft();
};
document.addEventListener("keydown", event => {
  if ($("termsPanel").open || $("cardsPanel").open || $("originalPanel").open) return;
  if (!readerPane.hidden && (readerPane.contains(event.target) || readerExpanded)) {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "f" && !$("readerTools").hidden) {
      event.preventDefault();
      showFind();
      return;
    }
    if (event.key === "Escape" && !$("findBar").hidden) {
      event.preventDefault();
      $("findClose").onclick();
      return;
    }
  }
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s" && editing && !$("notebook").hidden) {
    event.preventDefault();
    saveNote();
  }
  if (event.key === "Escape" && !readerPane.hidden && !event.defaultPrevented &&
      !["TEXTAREA", "INPUT", "SELECT"].includes(event.target.tagName)) {
    if (readerExpanded) expandReader(false);
    else closeReader();
  }
});
