"use strict";

const $ = id => document.getElementById(id);
const main = document.querySelector("main");
// History is for reading. Every submission still goes through /api/query.
const archiveKey = "folio.chats.v1";
const activeKey = "pin.activeChat";
const archived = new WeakSet();
let subjects = [], chats = [], current = null, controller = null, statusTimer;
let subject = "", mode = "ask", exact = false;
let onScopeChange = () => {};
let pendingAnchor = null;
const defaultAsk = "Ask anything about your notes…";
const prefixHelp = "Start with @simple for plain language or @websearch for web sources.";
const webNames = {ollama: "Ollama", firecrawl: "Firecrawl"};
let supportsFirecrawl = false;
const providerPicker = $("webProvider");
providerPicker.value = "ollama";
try {
  if (localStorage.getItem("pin.webProvider") === "firecrawl") providerPicker.value = "firecrawl";
} catch {}
providerPicker.onchange = () => {
  try { localStorage.setItem("pin.webProvider", providerPicker.value); } catch {}
  updateAskHint();
};
const askHints = element("p", "composer-hints", prefixHelp);
askHints.setAttribute("aria-live", "polite");
$("composer").append(askHints);
function askPrefixFlags(question) {
  const prefix = question.match(/^(?:(?:@simple|@websearch|@websarch)(?:\s+|$))+/i)?.[0] || "";
  return {simple: /@simple\b/i.test(prefix), web: /@websearch\b|@websarch\b/i.test(prefix)};
}
function updateAskHint() {
  askHints.hidden = mode !== "ask";
  const web = mode === "ask" && askPrefixFlags($("question").value.trim()).web;
  providerPicker.hidden = !web;
  $("thinking").hidden = mode !== "ask" || web;
  let hint = prefixHelp;
  if (web) {
    hint = pendingAnchor ? "Remove the reader passage before searching the web." :
      providerPicker.value === "firecrawl" ? "Only this question goes to Firecrawl. Free with daily limits." :
      "Only this question goes to Ollama. Choose Firecrawl for free searches with daily limits.";
  }
  if (askHints.textContent !== hint) askHints.textContent = hint;
}
function attachPassage(anchor) {
  pendingAnchor = anchor;
  $("attachment").hidden = !anchor;
  $("anchorTitle").textContent = anchor?.title || "";
  $("anchorText").textContent = anchor?.text || "";
  if (mode === "ask") $("question").placeholder = anchor ? "Ask about this passage, or send to explain it…" : defaultAsk;
  updateAskHint();
}
$("removeAnchor").onclick = () => { attachPassage(null); $("question").focus(); };
const modelNames = {"mistral:7b": "Mistral 7B", "llama3.1:8b": "Llama 3.1 8B"};
let preference = "";
let thinking = true;
const depths = ["brief", "detailed", "comprehensive"];
let depth = "detailed";
try {
  const savedDepth = localStorage.getItem("pin.depth");
  if (depths.includes(savedDepth)) depth = savedDepth;
} catch {}
$("depth").value = depth;
$("depth").onchange = () => {
  depth = $("depth").value;
  try { localStorage.setItem("pin.depth", depth); } catch {}
};
try { preference = localStorage.getItem("folio.model") || ""; } catch {}
try { thinking = localStorage.getItem("folio.thinking") !== "false"; } catch {}

function historyId() {
  // Plain HTTP on the LAN may not expose crypto.randomUUID.
  return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
}
function readArchive() {
  const saved = JSON.parse(localStorage.getItem(archiveKey) || "[]");
  if (!Array.isArray(saved)) throw new Error("Invalid chat history");
  return saved;
}
function historyWarning(message) {
  $("historyStatus").textContent = message;
  notice(message);
}
function rememberChat() {
  // Two tabs may be reading different conversations in the same archive.
  try { sessionStorage.setItem(activeKey, current?.id || ""); }
  catch { historyWarning("This tab cannot remember which chat is open."); }
}
function readableTurn(turn) {
  if (typeof turn?.question !== "string" || !Array.isArray(turn.hits)) return false;
  if (turn.hits.some(hit => hit?.id == null)) return false;
  if (!turn.evidence) return true; // Older text answers have no separate quotations.
  if (!Array.isArray(turn.evidence)) return false;
  for (const item of turn.evidence) {
    if (!item || !Array.isArray(item.also || [])) return false;
    if ([item, ...(item.also || [])].some(part => !turn.hits[part?.source - 1])) return false;
  }
  return true;
}
function loadHistory() {
  try {
    const saved = readArchive();
    chats = saved.filter(chat => Array.isArray(chat?.turns) && chat.turns.length && chat.turns.every(readableTurn));
    // Give older conversations stable IDs without changing their messages.
    let migrated = false;
    for (const chat of chats) {
      if (typeof chat.id !== "string" || !chat.id) { chat.id = historyId(); migrated = true; }
      archived.add(chat);
    }
    if (migrated) localStorage.setItem(archiveKey, JSON.stringify(saved));
  } catch {
    historyWarning("Could not load chat history. Check browser storage before leaving.");
  }
  drawHistory();
  let active;
  try { active = sessionStorage.getItem(activeKey); } catch {}
  const chat = chats.find(item => item.id === active);
  if (chat) openChat(chat);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}
function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}
function button(css, title, action) {
  const node = element("button", css);
  node.title = title;
  node.setAttribute("aria-label", title);
  node.onclick = action;
  return node;
}
function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}
function compactHits(turn) {
  // Keep citation targets and search previews, without the full retrieved notes.
  return turn.hits.map(hit => {
    const {id, title, subject, unit, collection, location, heading, highlight, url} = hit;
    let preview = hit.preview;
    if (turn.mode === "search" && hit.text) {
      preview = highlight ? Array.from(hit.text).slice(...highlight).join("") : hit.text;
    }
    return {id, title, subject, unit, collection, location, heading, highlight, preview, url};
  });
}
function saveTurn(chat, turn) {
  if (!chats.includes(chat)) return; // Deleted while the response was streaming.
  try {
    // Update just this turn so another tab's newer messages survive.
    const saved = readArchive();
    const index = saved.findIndex(item => item?.id === chat.id);
    if (index < 0 && archived.has(chat)) {
      historyWarning("This chat was removed in another tab. Start a new chat to save messages.");
      return;
    }
    const record = index < 0 ? {...chat, turns: []} : saved[index];
    const pos = record.turns.findIndex(item => item.id === turn.id);
    if (pos < 0) {
      record.turns.push(turn);
      if (index >= 0) saved.splice(index, 1);
      saved.unshift(record);
    } else record.turns[pos] = turn;
    localStorage.setItem(archiveKey, JSON.stringify(saved));
    archived.add(chat);
  } catch {
    historyWarning("Could not save this message. Copy it before leaving and check browser storage.");
  }
}
function deleteChat(chat) {
  if (archived.has(chat)) {
    try {
      const saved = readArchive().filter(item => item?.id !== chat.id);
      localStorage.setItem(archiveKey, JSON.stringify(saved));
    } catch {
      historyWarning("Could not delete this chat from browser storage.");
      return;
    }
  }
  if (chat === current) openChat(null);
  chats = chats.filter(item => item !== chat);
  drawHistory();
}
function drawHistory() {
  $("history").replaceChildren();
  for (const chat of chats) {
    const row = element("div", "recent" + (chat === current ? " selected" : ""));
    const title = chat.turns[0].question;
    const open = button("chat", title, () => openChat(chat));
    open.append(icon("message"), element("span", "", title));
    const remove = button("icon-button", "Delete chat", () => deleteChat(chat));
    remove.append(icon("close"));
    row.append(open, remove);
    $("history").append(row);
  }
}
function setOptions(id, values, label) {
  const select = $(id);
  const selected = current?.[id] ?? select.value;
  select.replaceChildren(new Option("All " + label, ""));
  for (const value of new Set(values)) {
    select.add(new Option(id === "unit" ? "Unit " + value : value, value));
  }
  if (values.includes(selected)) select.value = selected;
}
function drawSubjects() {
  const list = $("subjects");
  list.replaceChildren();
  for (const name of ["", ...subjects.map(s => s.subject)]) {
    const label = name || "All subjects";
    const choice = button(name === subject ? "selected" : "", label, () => {
      subject = name;
      $("unit").value = $("collection").value = "";
      openChat(null);
    });
    choice.setAttribute("aria-pressed", name === subject);
    const count = subjects.filter(s => !name || s.subject === name).reduce((n, s) => n + s.files, 0);
    choice.append(icon(!name ? "books" : name === "Computer Networks" ? "link" : "book"),
      element("span", "", label), element("small", "", String(count)));
    list.append(choice);
  }
  const selected = subjects.filter(s => !subject || s.subject === subject);
  setOptions("unit", selected.flatMap(s => s.units), "units");
  setOptions("collection", selected.flatMap(s => s.collections), "collections");
  drawExamples();
  onScopeChange();
}
const suggestions = {
  "1": ["What are the seven layers of the OSI model?", "Compare guided and unguided media.", "How do I calculate Shannon capacity?"],
  "2": ["What is line coding?", "Compare NRZ-L and NRZ-I.", "How does Manchester encoding work?"],
  "3": ["How does OSPF find the shortest path?", "Compare IPv4 and IPv6 addressing.", "How does Ethernet handle collisions?"],
  "4": ["How does TCP slow start work?", "When should I use UDP instead of TCP?", "How does DNS resolve a domain name?"],
  "": ["What is Ethernet?", "How does the OSI model work?", "What’s the difference between TCP and UDP?"]
};
function drawExamples() {
  const area = $("examples");
  area.replaceChildren();
  if (mode === "search") return;
  if ((subject || subjects[0]?.subject) !== "Computer Networks" || $("collection").value) return;
  const prompts = suggestions[$("unit").value] || [];
  prompts.forEach((question, index) => {
    const example = button("", question, () => {
      $("question").value = question;
      $("question").focus();
    });
    const icons = element("span");
    icons.append(icon(["layers", "compare", "link"][index]), icon("go"));
    example.append(icons, question);
    area.append(example);
  });
}
async function post(path, data, signal) {
  const response = await fetch("/api/" + path, {
    cache: "no-store", method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data), signal
  });
  if (!response.ok) throw new Error("Request failed (" + response.status + ").");
  return response;
}
function drawThinking() {
  const toggle = $("thinking");
  toggle.setAttribute("aria-checked", String(thinking && !toggle.disabled));
  toggle.title = toggle.disabled ? "Qwen3 4B is unavailable" :
    thinking ? "Thinking on · Qwen3 4B will plan follow-up searches" :
      "Thinking off · Skip Qwen3 planning for faster answers";
}
async function refreshStatus() {
  clearTimeout(statusTimer);
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw new Error();
    const info = await response.json();
    supportsFirecrawl = Boolean(info.web_providers?.includes("firecrawl"));
    subjects = info.subjects;
    $("askPassage").disabled = !info.reader_questions;
    $("askPassage").title = info.reader_questions ? "Ask about selected text or the highlighted passage" :
      "Restart folio.service to ask about reader passages";
    if (subject && !subjects.some(s => s.subject === subject)) subject = "";
    drawSubjects();
    const files = subjects.reduce((sum, s) => sum + s.files, 0);
    const passages = subjects.reduce((sum, s) => sum + s.chunks, 0);
    $("count").textContent = files.toLocaleString() + " notes";
    $("progress").textContent = info.progress || passages.toLocaleString() + " passages";
    $("sync").disabled = Boolean(info.progress);
    $("sync").classList.toggle("busy", Boolean(info.progress));
    $("model").classList.toggle("offline", !info.model);
    const models = info.models || [];
    const picker = $("modelPicker");
    picker.replaceChildren(...models.map(tag => new Option(modelNames[tag], tag)));
    if (!models.length) picker.add(new Option("Offline", ""));
    picker.value = models.includes(preference) ? preference : info.model;
    picker.disabled = models.length < 2;
    $("model").title = info.model ? "Select the local model for your next question" : "Ollama unavailable";
    $("thinking").disabled = !info.planner;
    drawThinking();
    const update = info.explanations && info.reader_questions ? "" :
      "The server is still running an older version of pin. Restart folio.service to enable reader questions.";
    notice(info.error || update || (!files && !info.progress ? "Add notes under data/notes/<subject> and refresh the library." : ""));
    if (info.progress) statusTimer = setTimeout(refreshStatus, 2500);
  } catch {
    notice("Cannot reach pin. Check that the local app is running.");
    $("sync").disabled = false;
  }
}
function sourceInfo(hit) {
  return [subjects.length > 1 && hit.subject, hit.unit && "Unit " + hit.unit,
    hit.location || hit.heading, hit.collection].filter(Boolean).join(" · ");
}
function safeExternalUrl(value) {
  if (typeof value !== "string" || !/^https?:\/\//i.test(value) || /[\s\\]/.test(value)) return "";
  try {
    const url = new URL(value);
    if (["http:", "https:"].includes(url.protocol) && !url.username && !url.password) return url.href;
  } catch {}
  return "";
}
function readerLink(hit, css, range) {
  const link = element("a", css);
  if (hit.url !== undefined || typeof hit.id === "string" && hit.id.startsWith("web:")) {
    const fallback = typeof hit.id === "string" && hit.id.startsWith("web:") ? hit.id.slice(4) : "";
    const url = safeExternalUrl(hit.url || fallback);
    if (!url) return element("span", css);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = "Open website in a new tab · " + new URL(url).hostname;
    link.setAttribute("aria-label", link.title);
    return link;
  }
  link.href = "/read/" + Number(hit.id) + (range ? "/" + range.map(Number).join("/") : "") + "#evidence";
  link.title = "Read " + [hit.title, sourceInfo(hit)].filter(Boolean).join(" · ");
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    return openLecture(link, hit);
  };
  link.setAttribute("aria-label", link.title);
  return link;
}
function filters() {
  return {subject, unit: $("unit").value, collection: $("collection").value};
}
function scopeName() {
  const {subject, unit, collection} = filters();
  return [subject || "All subjects", unit && "Unit " + unit, collection].filter(Boolean).join(" · ");
}
function termLink(item) {
  const link = readerLink(item, "term-link", item.highlight);
  link.append(element("strong", "", item.short), element("span", "", item.name), icon("go"));
  link.setAttribute("aria-label", item.short + " · " + item.name + " · " + link.title);
  return link;
}
let quickTimer, quickRequest;
function clearQuick() {
  clearTimeout(quickTimer);
  quickRequest?.abort();
  quickRequest = null;
  $("quick").hidden = true;
  $("quickLinks").replaceChildren();
}
function scheduleQuick() {
  clearQuick();
  const question = $("question").value.trim();
  if (mode !== "search" || exact || question.length < 2 || question.length > 120 || /^["“]/.test(question)) return;
  const request = quickRequest = new AbortController();
  quickTimer = setTimeout(async () => {
    try {
      const response = await post("suggest", {question, ...filters()}, request.signal);
      const hits = await response.json();
      if (request.signal.aborted || !hits.length) return;
      const links = hits.map((hit, index) => {
        const link = readerLink(hit, "quick-link", hit.highlight);
        const preview = element("span");
        preview.append(hit.before, element("mark", "", hit.match), hit.after);
        link.append(element("strong", "", [hit.title, sourceInfo(hit)].filter(Boolean).join(" · ")), preview);
        link.setAttribute("aria-label", hit.match + " · " + link.title);
        link.onkeydown = event => {
          if (!["ArrowUp", "ArrowDown", "Escape"].includes(event.key)) return;
          event.preventDefault();
          const next = index + (event.key === "ArrowUp" ? -1 : 1);
          if (event.key === "Escape") clearQuick();
          (event.key === "Escape" ? $("question") : links[next] || $("question")).focus();
        };
        return link;
      });
      $("quickLinks").replaceChildren(...links);
      $("quick").hidden = false;
    } catch {
      // Quick matches are optional. Enter still runs the complete search.
    }
  }, 180);
}
function cells(line) {
  return line.slice(1, -1).split("|").map(text => text.trim());
}
function proofKey(part) { return [part.source, part.start, part.end].join("/"); }
function originalPassages(turn) {
  const unique = new Map();
  for (const sentence of turn.evidence || []) {
    for (const part of [sentence, ...(sentence.also || [])]) unique.set(proofKey(part), part);
  }
  return Array.from(unique.values());
}
function references(turn, sentence) {
  const passages = originalPassages(turn);
  return [sentence, ...(sentence.also || [])].map(part => ({
    number: 1 + passages.findIndex(p => proofKey(p) === proofKey(part)), part
  }));
}
function appendEvidence(node, turn, index) {
  const item = turn.evidence[index];
  if (item.paragraph) {
    let paragraph = node.lastElementChild;
    if (item.paragraph !== turn.evidence[index - 1]?.paragraph) {
      if (item.section && item.section !== turn.evidence[index - 1]?.section) {
        node.append(element("h3", "answer-topic", item.section));
      }
      paragraph = item.summary ? element("p", "explanation") : element("blockquote", "note-passage");
      node.append(paragraph);
    } else paragraph.append(" ");
    paragraph.append(item.summary || item.text);
    for (const {number, part} of references(turn, item)) {
      const link = readerLink(turn.hits[part.source - 1], "cite", [part.start, part.end]);
      link.textContent = "[" + number + "]";
      link.title += "\n" + part.text;
      paragraph.append(link);
    }
    return;
  }
  const hit = turn.hits[item.source - 1];
  const cite = readerLink(hit, "cite", [item.start, item.end]);
  cite.textContent = "[" + item.source + "]";
  if (item.section && turn.evidence[index - 1]?.section !== item.section) {
    node.append(element("h3", "answer-topic", item.section));
  }
  if (item.header) {
    const previous = turn.evidence[index - 1];
    const same = previous?.header === item.header && previous.source === item.source;
    let rows = same && node.lastElementChild.querySelector("tbody");
    if (!rows) {
      const wrap = element("div", "answer-table");
      const table = element("table"), head = element("thead"), titles = element("tr");
      for (const title of [...cells(item.header), "Source"]) titles.append(element("th", "", title));
      head.append(titles);
      rows = element("tbody");
      table.append(head, rows);
      wrap.append(table);
      node.append(wrap);
    }
    const row = element("tr"), ref = element("td");
    for (const value of cells(item.text)) row.append(element("td", "", value));
    ref.append(cite);
    row.append(ref);
    rows.append(row);
    return;
  }
  const paragraph = element("p", "", item.summary || item.text);
  paragraph.append(" ", cite);
  node.append(paragraph);
  if (item.summary) {
    const original = element("details", "original-quote");
    original.append(element("summary", "", "Exact passage"), element("blockquote", "", item.text));
    node.append(original);
  }
}
async function copyAnswer(text) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
  // Firefox on a plain HTTP Tailscale address may lack the async Clipboard API.
  const previous = document.activeElement;
  const field = element("textarea", "copy-buffer");
  field.value = text;
  field.readOnly = true;
  document.body.append(field);
  try {
    field.select();
    if (!document.execCommand("copy")) throw new Error("Clipboard unavailable");
  } finally {
    field.remove();
    previous?.focus({preventScroll: true});
  }
}
function answerText(node, text, hits) {
  // Render a small, safe Markdown subset. Model output and notes are never HTML.
  node.replaceChildren();
  const pattern = /\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[(\d+(?:,\s*\d+)*)\]/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    node.append(text.slice(cursor, match.index));
    if (match[1]) node.append(element("strong", "", match[1]));
    if (match[2]) node.append(element("code", "", match[2]));
    if (match[3]) {
      for (const number of match[3].split(/,\s*/)) {
        const hit = hits[Number(number) - 1];
        if (!hit) { node.append("[" + number + "]"); continue; }
        const cite = readerLink(hit, "cite", hit.highlight);
        cite.textContent = number;
        node.append(cite);
      }
    }
    cursor = match.index + match[0].length;
  }
  node.append(text.slice(cursor));
}
function drawTurn(turn) {
  const row = element("article", "turn");
  const label = element("div", "answer-label");
  const answerLabel = element("span");
  label.append(icon(turn.mode === "ask" ? "book" : "search"), answerLabel);
  const copy = button("", "Copy answer", async () => {
    try { await copyAnswer(turn.answer); copy.textContent = "Copied"; }
    catch { copy.textContent = "Copy unavailable"; }
    setTimeout(() => copy.replaceChildren(icon("copy"), "Copy"), 1500);
  });
  copy.append(icon("copy"), "Copy");
  const save = button("", "Make a flashcard", () => editCard(turn));
  save.append(icon("cards"), "Flashcard");
  const search = turn.mode === "search";
  const repeat = turn.style === "explain" || turn.style === "simple";
  const explain = button("", search ? "Search again" : repeat ? "Ask again with the current settings" :
    "Explain this question using the current settings", () => {
    if (controller) return;
    if (search) exact = Boolean(turn.exact);
    setMode(search ? "search" : "ask");
    return submit(null, turn);
  });
  explain.append(icon("refresh"), search ? "Search again" : repeat ? "Ask again" : "Explain");
  const simplify = button("", "Simplify this answer", () => {
    if (controller) return;
    setMode("ask");
    return submit(null, turn, true);
  });
  simplify.append(icon("message"), "Simplify");
  label.append(explain, simplify, save, copy);
  const body = element("div", "response");
  const loading = element("div", "loading");
  loading.setAttribute("role", "status");
  const warning = element("div", "warning");
  const retry = button("web-retry", "Send this question to Firecrawl for a free search", () => {
    if (controller) return;
    setMode("ask");
    return submit(null, turn, false, "firecrawl");
  });
  retry.textContent = "Retry with Firecrawl · free with daily limits";
  const results = element("div");
  const prompt = element("div", "prompt", turn.question);
  if (turn.attachment) {
    const line = element("div", "prompt-quote", turn.attachment.text);
    line.title = turn.attachment.title;
    prompt.append(line);
  }
  row.append(prompt, label, body, loading, warning, retry, results);
  $("turns").append(row);
  let displayed, displayedHits, rendered = 0;
  return function update(progress = "") {
    const thread = $("thread");
    answerLabel.textContent = turn.web ? (!turn.answer ? "Web search" : turn.simple ? "Simple web answer" : "Web answer") +
      " · " + (turn.provider === "firecrawl" ? "Firecrawl" : "Ollama") :
      turn.mode === "search" ? "Search results" : turn.lookup ? "From your glossary" :
      turn.simple ? "Simple explanation · from your notes" :
      turn.model ? "From your notes · " + modelNames[turn.model] :
        (turn.evidence ? "From your notes" : "Earlier answer · Mistral 7B");
    const autoScroll = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 100;
    copy.hidden = !turn.answer || Boolean(progress);
    save.hidden = !turn.evidence?.length || Boolean(progress);
    explain.hidden = Boolean(progress) || (!turn.warning && (search || turn.lookup || !turn.answer));
    simplify.hidden = Boolean(progress) || search || turn.lookup || turn.simple || !turn.answer;
    body.hidden = !turn.answer;
    if (turn.evidence?.length) {
      while (rendered < turn.evidence.length) appendEvidence(body, turn, rendered++);
    } else answerText(body, turn.answer || "", turn.hits);
    warning.hidden = !turn.warning;
    warning.textContent = turn.warning;
    retry.hidden = Boolean(progress) || !turn.web || turn.provider === "firecrawl" ||
      !turn.warning || turn.warning === "Stopped." || Boolean(turn.retrieval || turn.attachment);
    loading.hidden = !progress;
    loading.textContent = progress;
    if (turn.retrieval && (displayedHits !== turn.hits || displayed !== (turn.evidence?.length || 0))) {
      displayed = turn.evidence?.length || 0;
      displayedHits = turn.hits;
      const prose = turn.evidence?.[0]?.paragraph;
      const passages = prose ? originalPassages(turn) : [];
      const title = turn.web ? "Web snippets" : prose ? "Sources" : displayed ? "Cited passages" : turn.hits.length ? "Retrieved sources" : "No matching passages";
      results.replaceChildren(element("div", "source-title", title + " · " + turn.retrieval));
      if (turn.glossary?.length) {
        const terms = element("div", "related-terms");
        terms.append(...turn.glossary.map(termLink));
        results.append(terms);
      }
      const cards = element("div", "sources");
      const more = element("div", "sources");
      if (prose) {
        const quotes = element("details", "proofs");
        const label = turn.web ? "Cited web snippets" : "Exact passages";
        quotes.append(element("summary", "", label + " (" + passages.length + ")"));
        passages.forEach((part, index) => {
          const hit = turn.hits[part.source - 1];
          const link = readerLink(hit, "proof", [part.start, part.end]);
          const quote = (part.header ? part.header + "\n" : "") + part.text;
          link.append(element("strong", "", "[" + (index + 1) + "] " + hit.title),
            element("small", "", sourceInfo(hit)), element("blockquote", "", quote));
          quotes.append(link);
        });
        results.append(quotes);
      }
      turn.hits.forEach((hit, index) => {
        if (prose && passages.some(part => part.source === index + 1)) return;
        const proof = turn.evidence?.find(item => item.source === index + 1);
        const range = proof ? [proof.start, proof.end] : hit.highlight;
        const card = readerLink(hit, "source-card", range);
        const info = element("div");
        info.append(element("strong", "", hit.title), element("small", "", sourceInfo(hit)));
        if (turn.mode === "search" || (!displayed && index < 2 && hit.text)) {
          const preview = hit.preview ?? (range ? Array.from(hit.text).slice(...range).join("") : hit.text);
          info.append(element("p", "preview", preview));
        }
        info.append(element("span", "open", hit.url ? "Open website ↗" : proof ? "Read cited passage ↗" : "Open full note ↗"));
        if (!prose) card.append(element("span", "cite", String(index + 1)));
        card.append(info);
        const extra = !proof && turn.mode === "ask" && (displayed || index >= 2);
        (extra ? more : cards).append(card);
      });
      if (cards.childElementCount) results.append(cards);
      if (more.childElementCount) {
        const details = element("details", "other-matches");
        details.append(element("summary", "", "Other matches (" + more.childElementCount + ")"), more);
        results.append(details);
      }
    }
    if (autoScroll && turn.answer && row.offsetHeight > thread.clientHeight) {
      row.scrollIntoView({block: "start"});
    } else if (autoScroll) scrollDown();
  };
}
function scrollDown() { $("thread").scrollTop = $("thread").scrollHeight; }
function reading(active) {
  main.classList.toggle("reading", active);
  $("thread").hidden = !active;
}
function openChat(chat) {
  attachPassage(null);
  showChat();
  clearQuick();
  controller?.abort();
  citationNavigation(null);
  current = chat;
  rememberChat();
  $("turns").replaceChildren();
  reading(Boolean(chat));
  if (chat) {
    subject = chat.subject || "";
    for (const turn of chat.turns) drawTurn(turn)();
  }
  drawSubjects();
  if (chat) {
    scrollDown();
  }
  drawHistory();
  closeMenu();
  $("question").value = "";
  $("question").focus();
}
function setMode(value) {
  mode = value;
  if (mode !== "ask") attachPassage(null);
  $("thinking").hidden = mode !== "ask";
  $("depth").hidden = mode !== "ask";
  $("exact").hidden = mode !== "search";
  $("exact").setAttribute("aria-pressed", String(exact));
  $("ask").setAttribute("aria-pressed", mode === "ask");
  $("searchMode").setAttribute("aria-pressed", mode === "search");
  $("question").placeholder = mode === "ask" ?
    (pendingAnchor ? "Ask about this passage, or send to explain it…" : defaultAsk) :
    exact ? "Find these exact words in your notes…" : "Type a topic to jump to a lecture or press Enter to search…";
  drawExamples();
  scheduleQuick();
  updateAskHint();
  $("question").focus();
}
function working(busy) {
  $("send").replaceChildren(icon(busy ? "stop" : "up"));
  $("send").title = busy ? "Stop answer" : "Send question";
  $("send").setAttribute("aria-label", $("send").title);
}
async function submit(event, earlier = null, simplify = false, retryProvider = "") {
  event?.preventDefault();
  if (controller) { controller.abort(); return; }
  const attachment = earlier ? earlier.attachment : pendingAnchor;
  const question = earlier ? earlier.question : $("question").value.trim() ||
    (attachment ? "Explain this passage in simple terms." : "");
  if (!question) { $("question").focus(); return; }
  const flags = mode === "ask" ? askPrefixFlags(question.trim()) : {};
  const web = Boolean(flags.web);
  // A retry keeps its original destination even if the composer preference changed.
  const provider = web ? retryProvider || (earlier ? earlier.provider || "ollama" : providerPicker.value) : "";
  const simple = Boolean(simplify || flags.simple || earlier?.style === "simple");
  if (web && attachment) {
    updateAskHint();
    $("question").focus();
    return;
  }
  if (provider === "firecrawl" && !supportsFirecrawl) {
    notice("Restart folio.service and reload pin to enable Firecrawl. No question was sent.");
    return;
  }
  clearQuick();
  const unit = $("unit").value, collection = $("collection").value;
  if (!current) current = {id: historyId(), subject, unit, collection, turns: []};
  const chat = current;
  const pos = earlier ? chat.turns.indexOf(earlier) : chat.turns.length;
  const prior = chat.turns[pos - 1];
  const previous = web || attachment ? "" : earlier?.previous ?? (prior?.web ? "" : prior?.question ?? "");
  const turn = {id: historyId(), question, previous, mode, exact, attachment, web, provider, simple, style: simple ? "simple" : "explain",
    model: $("modelPicker").value, answer: "", hits: [], evidence: [], warning: ""};
  chat.turns.push(turn);
  chats = [chat, ...chats.filter(item => item !== chat)];
  // Store the question before the first await. A reload must never resubmit it.
  const saveInterrupted = () => saveTurn(chat, {...turn, hits: compactHits(turn),
    warning: turn.mode === "search" ? "Search interrupted. Select Search again to retry." :
      "Answer interrupted. Select Ask again to retry."});
  rememberChat();
  saveInterrupted();
  window.addEventListener("pagehide", saveInterrupted);
  drawHistory();
  reading(true);
  if (!earlier) { $("question").value = ""; attachPassage(null); }
  const update = drawTurn(turn);
  update(web ? "Searching with " + webNames[provider] + "…" : "Searching your notes…");
  scrollDown();
  controller = new AbortController();
  working(true);
  try {
    const response = await post("query", {
      question, subject: web ? "" : subject, unit: web ? "" : unit, collection: web ? "" : collection,
      ...(web ? {web_provider: provider} : {}),
      previous, anchor: web ? "" : attachment?.address || "", mode: mode === "search" && exact ? "exact" : mode,
      model: turn.model, thinking: !web && mode === "ask" && thinking && !$("thinking").disabled, depth, style: turn.style
    }, controller.signal);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", complete = false, planning = "";
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += chunk.value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const data = JSON.parse(line);
        if (data.type === "sources") {
          // An older Python process can still serve the updated browser files.
          if (data.cached) {
            throw new Error("The server returned a stored answer. Restart folio.service and ask again.");
          }
          if (web !== Boolean(data.web) || (web && (data.provider || "ollama") !== provider) ||
              (simple && !data.simple)) {
            throw new Error("This command needs the updated pin server. Restart folio.service and ask again.");
          }
          turn.hits = data.hits;
          turn.web = Boolean(data.web);
          turn.simple = Boolean(data.simple) || turn.style === "simple";
          if (data.simple) turn.style = "simple";
          turn.lookup = data.mode === "Glossary";
          turn.glossary = data.glossary || [];
          planning = data.planning || "";
          turn.retrieval = data.mode + " · " + data.ms + " ms";
          if (data.depth && !turn.lookup) turn.retrieval += " · " + data.depth;
          if (data.thinking) turn.retrieval += " · Search planned with Qwen3 4B";
          turn.warning = data.warning;
        } else if (data.type === "evidence") {
          for (const part of [data, ...(data.also || [])]) {
            const hit = turn.hits[part.source - 1];
            if (!hit || Array.from(hit.text).slice(part.start, part.end).join("") !== part.text) {
              throw new Error("Passage does not match the retrieved note. Refresh the library.");
            }
            if (part.header && !hit.text.split("\n").includes(part.header)) {
              throw new Error("Table headings do not match the retrieved note.");
            }
          }
          const header = data.header && data.header !== turn.evidence.at(-1)?.header ? data.header + "\n" : "";
          const section = data.section && data.section !== turn.evidence.at(-1)?.section ? data.section + "\n" : "";
          const same = data.paragraph && data.paragraph === turn.evidence.at(-1)?.paragraph;
          turn.evidence.push(data);
          const refs = data.paragraph ? references(turn, data).map(ref => "[" + ref.number + "]").join(" ") :
            "[" + data.source + "]";
          turn.answer += (same ? " " : turn.answer ? "\n\n" : "") + section + header + (data.summary || data.text) + " " + refs;
        } else if (data.type === "token") turn.answer += data.text;
        else if (data.type === "warning") turn.warning = [turn.warning, data.text].filter(Boolean).join(" ");
        else if (data.type === "error") throw new Error(data.text);
        else if (data.type === "done") complete = true;
      }
      const progress = planning ? "Thinking with Qwen3 4B · Looking for related topics…" :
        "Writing an explanation and checking citations…";
      update(!complete && turn.mode === "ask" ? (turn.answer ? "Loading citations…" : progress) : "");
    }
    if (!complete) throw new Error("The response ended early.");
  } catch (error) {
    turn.warning = error.name === "AbortError" ? "Stopped." : error.message;
  } finally {
    window.removeEventListener("pagehide", saveInterrupted);
    update();
    turn.hits = compactHits(turn);
    saveTurn(chat, turn);
    working(false);
    controller = null;
  }
}
function closeMenu() { document.body.classList.remove("menu-open"); }
$("openMenu").onclick = () => document.body.classList.add("menu-open");
$("closeMenu").onclick = $("shade").onclick = closeMenu;
$("new").onclick = () => openChat(null);
$("modelPicker").onchange = () => {
  preference = $("modelPicker").value;
  try { localStorage.setItem("folio.model", preference); } catch {}
};
$("thinking").onclick = () => {
  thinking = !thinking;
  try { localStorage.setItem("folio.thinking", String(thinking)); } catch {}
  drawThinking();
};
$("ask").onclick = () => setMode("ask");
$("searchMode").onclick = () => setMode("search");
$("exact").onclick = () => { exact = !exact; setMode("search"); };
$("unit").onchange = $("collection").onchange = () => {
  attachPassage(null);
  if (current) openChat(null);
  scheduleQuick();
  drawExamples();
  onScopeChange();
};
$("sync").onclick = async () => {
  clearQuick();
  $("sync").disabled = true;
  try { await post("refresh", {}); await refreshStatus(); }
  catch { notice("Could not refresh the library."); $("sync").disabled = false; }
};
$("composer").onsubmit = submit;
$("question").oninput = () => { scheduleQuick(); updateAskHint(); };
$("question").onkeydown = event => {
  if (event.isComposing) return;
  if (event.key === "Escape") clearQuick();
  if (event.key === "ArrowDown" && !$("quick").hidden && !$("question").value.includes("\n")) {
    event.preventDefault();
    $("quickLinks").firstElementChild.focus();
    return;
  }
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!controller) $("composer").requestSubmit();
  }
};
document.addEventListener("keydown", event => {
  if ($("termsPanel").open || $("cardsPanel").open || $("originalPanel").open) return;
  if (event.key === "Escape") closeMenu();
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    openChat(null);
  }
});
// Restoring a conversation needs the reader and notebook scripts too.
document.addEventListener("DOMContentLoaded", loadHistory);
refreshStatus();
