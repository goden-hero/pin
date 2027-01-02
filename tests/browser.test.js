// Exercise the browser script with a small in-memory DOM and streamed Fetch responses.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = name => fs.readFileSync(path.join(__dirname, "../web", name), "utf8");
const app = ["app.js", "study.js", "workspace.js"].map(web).join("\n");
const ids = Array.from(web("index.html").matchAll(/\bid="([^"]+)"/g), m => m[1]);
const storeKey = "folio.chats.v1";

class Element {
  constructor(tag) {
    this.tag = tag;
    this.value = "";
    this.selectionEnd = 0;
    this.children = [];
    const names = new Set();
    this.classList = {toggle(name, on) { if (on) names.add(name); else names.delete(name); },
      add(...list) { list.forEach(item => names.add(item)); }, remove(...list) { list.forEach(item => names.delete(item)); },
      contains: name => names.has(name)};
    this.clientHeight = 500;
    this.scrollHeight = this.scrollTop = 0;
  }
  setAttribute(key, value) { this[key] = value; }
  removeAttribute(key) { delete this[key]; }
  getAttribute(key) { return this[key]; }
  setRangeText(value, start, end) {
    this.value = this.value.slice(0, start) + value + this.value.slice(end);
    this.selectionEnd = start + value.length;
  }
  reportValidity() { return true; }
  scrollIntoView(options) { this.scrolled = options; }
  contains(item) { return this.all().includes(item); }
  closest(selector) {
    return selector === this.tag || selector === "." + this.className ? this : this.parentElement?.closest?.(selector);
  }
  click() { return this.onclick({preventDefault() {}}); }
  append(...items) {
    for (const item of items) if (item instanceof Element) item.parentElement = this;
    this.children.push(...items);
  }
  add(item) { this.append(item); }
  replaceChildren(...items) { this.children = items; }
  get childElementCount() { return this.children.filter(item => item instanceof Element).length; }
  get lastElementChild() { return this.children.at(-1); }
  get firstElementChild() { return this.children[0]; }
  querySelectorAll(tag) {
    return this.all().filter(node => node.tag === tag || "#" + node.id === tag || node.tag + "." + node.className === tag);
  }
  querySelector(tag) { return this.querySelectorAll(tag)[0]; }
  focus() { this.focused = true; }
  showModal() { this.open = true; }
  close() { this.open = false; this.onclose?.(); }
  select() {}
  remove() {}
  all() { return [this, ...this.children.flatMap(node => node instanceof Element ? node.all() : [])]; }
}

async function browser(storage, planner = "qwen3:4b", tab = new Map(), subjects = [], automaticWeb = true, webQueryPlanning = true) {
  const el = Object.fromEntries(ids.map(id => [id, new Element(id)]));
  const requests = [], replies = [], copied = [], lookups = [], timers = new Map();
  for (const id of ["readerPane", "notebook", "editor", "resumeReader"]) el[id].hidden = true;
  let selection = null;
  const window = new EventTarget();
  window.getSelection = () => selection;
  const document = Object.assign(new EventTarget(), {
    createRange() {
      return {selectNodeContents(block) { this.block = block; }, setEnd(node, end) { this.end = end; },
        toString() { return this.block.textContent.slice(0, this.end); }};
    },
    body: new Element("body"), querySelector: tag => tag === "main" ? el.desk : new Element(tag), getElementById: id => el[id],
    createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag),
    execCommand(name) {
      assert.equal(name, "copy");
      copied.push(this.body.children.at(-1).value);
      return true;
    }
  });
  class DOMParser {
    parseFromString(text) {
      const page = new Element("page"), note = new Element("main"), article = new Element("article");
      const mark = el.evidence = new Element("mark");
      mark.id = "evidence";
      mark.textContent = text;
      if (text === "scans") {
        for (const number of [1, 2, 3]) {
          const link = el["scan" + number] = new Element(".page a");
          link.href = "/api/scan/12/" + (number - 1);
          const page = new Element("div"), label = new Element("span");
          label.textContent = "Page " + number;
          page.append(label, link);
          article.append(page);
        }
      }
      article.setAttribute("data-start", "102");
      article.setAttribute("data-end", "120");
      const line = new Element("[data-pos]");
      line.setAttribute("data-pos", "200");
      line.textContent = "😀 a+b A+B";
      article.append(mark, line);
      note.append(article);
      page.append(note);
      return page;
    }
  }
  const fetch = async (url, options) => {
    assert.equal(options.cache, "no-store", url);
    if (url === "/api/status") return Response.json({
      model: "llama3.1:8b", models: ["llama3.1:8b", "mistral:7b"], planner, subjects, explanations: true, reader_questions: true,
      automatic_web_search: automaticWeb, web_query_planning: webQueryPlanning
    });
    if (url.startsWith("/read/") || url.startsWith("/api/notes")) {
      return new Promise(resolve => lookups.push({
        url, body: options.body && JSON.parse(options.body), signal: options.signal,
        reply: (value, status = 200) => resolve(url.startsWith("/read/") ?
          new Response(value, {status}) : Response.json(value, {status}))
      }));
    }
    if (url === "/api/suggest" || url === "/api/glossary") {
      return new Promise(resolve => lookups.push({
        url, body: JSON.parse(options.body), signal: options.signal,
        reply: items => resolve(Response.json(items))
      }));
    }
    assert.equal(url, "/api/query");
    requests.push(JSON.parse(options.body));
    const reply = replies.shift();
    if (reply instanceof ReadableStream) return new Response(reply);
    const payload = reply.map(event => JSON.stringify(event) + "\n").join("");
    const bytes = new TextEncoder().encode(payload);
    return new Response(new ReadableStream({start(controller) {
      for (let i = 0; i < bytes.length; i += 29) controller.enqueue(bytes.slice(i, i + 29));
      controller.close();
    }}));
  };
  const scope = vm.createContext({
    document, fetch, navigator: {}, AbortController, TextDecoderStream, Option: Element, DOMParser, URL,
    window, confirm: () => true,
    sessionStorage: {getItem: key => tab.get(key), setItem: (key, value) => tab.set(key, value)},
    localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)},
    setTimeout(callback, delay) { timers.set(callback, delay); return callback; },
    clearTimeout(handle) { timers.delete(handle); }, setInterval() {}
  });
  vm.runInContext(app, scope);
  document.dispatchEvent(new Event("DOMContentLoaded"));
  await new Promise(setImmediate);
  async function ask(events) {
    replies.push([...events, {type: "done"}]);
    el.question.value = "Explain routing";
    await el.composer.onsubmit({preventDefault() {}});
    return requests.at(-1);
  }
  function flushTimers() {
    for (const callback of [...timers.keys()]) { timers.delete(callback); callback(); }
  }
  return {el, ask, requests, replies, copied, lookups, flushTimers, body: document.body,
    reload: () => browser(storage, planner, tab, subjects, automaticWeb, webQueryPlanning),
    leave: () => window.dispatchEvent(new Event("pagehide")),
    selectText(block, start, end) {
      const node = {parentElement: block};
      selection = {rangeCount: 1, isCollapsed: false, anchorNode: block, focusNode: block,
        getRangeAt: () => ({startContainer: node, endContainer: node, startOffset: start, endOffset: end}),
        toString: () => block.textContent.slice(start, end)};
    },
    selectRange(startBlock, start, endBlock, end, text) {
      const startNode = {parentElement: startBlock}, endNode = {parentElement: endBlock};
      selection = {rangeCount: 1, isCollapsed: false, anchorNode: startBlock, focusNode: endBlock,
        getRangeAt: () => ({startContainer: startNode, endContainer: endNode,
          startOffset: start, endOffset: end}), toString: () => text};
    },
    open: () => el.history.children[0].children[0].onclick()};
}

const hit = {id: 12, title: "Lecture 1", text: "😀 Routing with OSPF. Unrelated detail.", highlight: [2, 20]};
const sources = {type: "sources", mode: "Hybrid", hits: [hit], ms: 6, warning: ""};
const proof = {type: "evidence", source: 1, start: 2, end: 20, text: "Routing with OSPF."};

test("Explain refreshes an older quote answer without overwriting it or a question draft", async () => {
  const previous = {question: "What is Ethernet?", mode: "ask", hits: [hit], answer: "Older answer",
    retrieval: "Hybrid", evidence: [proof]};
  const store = new Map([[storeKey, JSON.stringify([{subject: "", unit: "", collection: "", turns: [previous]}])]]);
  const {el, open, replies, requests} = await browser(store);
  open();
  el.question.value = "An unfinished draft";
  const btn = el.turns.all().find(n => n.title === "Explain this question using the current settings");
  assert.ok(!btn.hidden);
  replies.push([sources, {...proof, paragraph: 1, summary: "New explanation."}, {type: "done"}]);
  await btn.onclick();
  assert.equal(requests.at(-1).question, previous.question);
  assert.equal(requests.at(-1).previous, "");
  assert.equal(requests.at(-1).style, "explain");
  assert.equal(el.question.value, "An unfinished draft");
  assert.deepEqual(JSON.parse(store.get(storeKey))[0].turns.map(t => t.answer),
    ["Older answer", "New explanation. [1]"]);
  assert.ok(el.turns.all().some(n => n.className === "explanation" && n.children.includes("New explanation.")));
  byTitle(el.history, "Delete chat").onclick();
  assert.equal(store.get(storeKey), "[]");
});

test("the same question always sends a fresh request even with saved history", async () => {
  const store = new Map();
  const {el, ask, requests, reload} = await browser(store);
  await ask([sources, proof]);
  el.new.onclick();
  await ask([sources, {...proof, paragraph: 1, summary: "Fresh output."}]);
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[0], requests[1]);
  assert.ok(el.turns.all().some(n => n.className === "explanation" && n.children.includes("Fresh output.")));
  const restored = await reload();
  assert.equal(restored.requests.length, 0);
  assert.equal(restored.el.history.childElementCount, 2);
  assert.ok(restored.el.turns.all().some(n => n.className === "explanation" && n.children.includes("Fresh output.")));
  restored.replies.push([sources, {...proof, summary: "Another answer.", paragraph: 1}, {type: "done"}]);
  await byTitle(restored.el.turns, "Ask again with the current settings").click();
  assert.deepEqual(restored.requests, [requests[1]]);
  assert.ok(restored.el.turns.all().some(n => n.className === "explanation" && n.children.includes("Another answer.")));
});

test("a reload before the first byte keeps the question and waits for an explicit retry", async () => {
  const page = await browser(new Map());
  let stream;
  page.replies.push(new ReadableStream({start(controller) { stream = controller; }}));
  page.el.question.value = "How are routes selected?";
  const pending = page.el.composer.onsubmit({preventDefault() {}});
  const restored = await page.reload();
  assert.equal(restored.el.thread.hidden, false);
  assert.equal(restored.el.turns.all().find(n => n.className === "prompt").textContent, "How are routes selected?");
  assert.match(restored.el.turns.all().find(n => n.className === "warning").textContent, /interrupted/);
  assert.equal(restored.requests.length, 0);
  stream.close();
  await pending;
  restored.replies.push([sources, proof, {type: "done"}]);
  await byTitle(restored.el.turns, "Ask again with the current settings").click();
  assert.equal(restored.requests[0].question, "How are routes selected?");
  assert.equal(restored.requests[0].previous, "");
  assert.equal((await restored.reload()).el.turns.childElementCount, 2);
});

test("leaving mid-stream saves verified passages with an interruption warning", async () => {
  const store = new Map();
  const page = await browser(store);
  let stream;
  page.replies.push(new ReadableStream({start(controller) { stream = controller; }}));
  page.el.question.value = "What is OSPF?";
  const pending = page.el.composer.onsubmit({preventDefault() {}});
  stream.enqueue(new TextEncoder().encode([sources, proof].map(e => JSON.stringify(e) + "\n").join("")));
  await new Promise(setImmediate);
  page.leave();
  const restored = await page.reload();
  assert.equal(restored.el.turns.querySelector("a.cite").href, "/read/12/2/20#evidence");
  assert.match(restored.el.turns.all().find(n => n.className === "warning").textContent, /interrupted/);
  assert.ok(!store.get(storeKey).includes("Unrelated detail."));
  stream.close();
  await pending;
});

test("an interrupted exact search can be repeated with the original phrase and mode", async () => {
  const page = await browser(new Map());
  page.el.searchMode.onclick();
  page.el.exact.onclick();
  const pending = page.ask([sources]);
  const restored = await page.reload();
  await pending;
  assert.equal(restored.requests.length, 0);
  restored.replies.push([sources, {type: "done"}]);
  await byTitle(restored.el.turns, "Search again").click();
  assert.equal(restored.requests[0].mode, "exact");
  assert.equal(restored.requests[0].question, "Explain routing");
});

test("deleting a pending chat cannot bring it back when the response finishes", async () => {
  const page = await browser(new Map());
  const pending = page.ask([sources, proof]);
  byTitle(page.el.history, "Delete chat").click();
  page.leave();
  await pending;
  const restored = await page.reload();
  assert.equal(restored.el.history.childElementCount, 0);
  assert.equal(restored.el.turns.childElementCount, 0);
});

test("the open chat, filters and follow-up context survive a reload independently in each tab", async () => {
  const store = new Map();
  const subjects = [{subject: "Networks", files: 2, chunks: 4, units: ["3"], collections: ["Lectures"]}];
  const first = await browser(store, undefined, new Map(), subjects);
  byTitle(first.el.subjects, "Networks").click();
  first.el.unit.value = "3";
  first.el.collection.value = "Lectures";
  await first.ask([sources, proof]);
  const second = await browser(store);
  assert.equal(second.el.turns.childElementCount, 0);
  second.el.question.value = "A different chat";
  second.replies.push([sources, proof, {type: "done"}]);
  await second.el.composer.onsubmit({preventDefault() {}});
  const restored = await first.reload();
  assert.equal(restored.el.history.childElementCount, 2);
  const request = await restored.ask([sources, proof]);
  assert.equal(request.subject, "Networks");
  assert.equal(request.collection, "Lectures");
  assert.equal(request.unit, "3");
  assert.equal(request.previous, "Explain routing");
  const other = await second.reload();
  assert.equal(other.el.turns.all().find(n => n.className === "prompt").textContent, "A different chat");
  other.el.new.onclick();
  assert.equal((await other.reload()).el.turns.childElementCount, 0);
});

test("concurrent follow-ups do not overwrite each other or restore a deleted chat", async () => {
  const store = new Map();
  const first = await browser(store);
  await first.ask([sources, proof]);
  const second = await browser(store);
  second.open();
  const a = first.ask([sources, {...proof, summary: "First tab."}]);
  const b = second.ask([sources, {...proof, summary: "Second tab."}]);
  await Promise.all([a, b]);
  assert.deepEqual(JSON.parse(store.get(storeKey))[0].turns.map(turn => turn.answer),
    ["Routing with OSPF. [1]", "First tab. [1]", "Second tab. [1]"]);
  byTitle(first.el.history, "Delete chat").click();
  await second.ask([sources, proof]);
  assert.equal(store.get(storeKey), "[]");
  assert.match(second.el.notice.textContent, /removed in another tab/);
});

test("storage failures are visible and leave existing messages and live answers intact", async () => {
  const store = new Map();
  const page = await browser(store);
  await page.ask([sources, proof]);
  const original = store.get(storeKey);
  store.set = () => { throw new Error("Quota exceeded"); };
  await page.ask([sources, proof]);
  assert.equal(page.el.notice.hidden, false);
  assert.match(page.el.notice.textContent, /Could not save/);
  assert.equal(page.el.turns.querySelectorAll("a.cite").length, 2);
  assert.equal(store.get(storeKey), original);
  byTitle(page.el.history, "Delete chat").click();
  assert.match(page.el.notice.textContent, /Could not delete/);
  assert.equal(page.el.history.childElementCount, 1);
});

test("a stored answer from a previous server version is never shown", async () => {
  const {el, ask} = await browser(new Map());
  await ask([{...sources, cached: true}, proof]);
  const nodes = el.turns.all();
  assert.match(nodes.find(n => n.className === "warning").textContent, /Restart folio.service/);
  assert.ok(!nodes.some(n => n.className === "cite" || n.textContent === proof.text));
});

test("a connected explanation keeps sentence citations, exact quotes and copy text in the active tab", async () => {
  const store = new Map();
  const {el, ask, open, copied, lookups} = await browser(store);
  const extra = {id: 83, title: "Switches", text: "Frames use MAC addresses.", highlight: [0, 25]};
  const other = {source: 2, text: extra.text, start: 0, end: extra.text.length};
  const first = {...proof, paragraph: 1, summary: "The first idea.", also: [other]};
  const second = {...proof, ...other, paragraph: 1, summary: "The next step."};
  const last = {...proof, paragraph: 2, summary: "The result."};
  const req = await ask([{...sources, hits: [hit, extra]}, first, second, last]);
  assert.equal(req.style, "explain");
  const paragraphs = el.turns.all().filter(n => n.className === "explanation");
  assert.equal(paragraphs.length, 2);
  assert.equal(paragraphs[0].children[0], first.summary);
  assert.ok(paragraphs[0].children.includes(second.summary));
  el.new.onclick();
  open();
  const nodes = el.turns.all();
  const citations = nodes.filter(n => n.tag === "a" && n.className === "cite");
  assert.deepEqual(citations.map(n => n.textContent), ["[1]", "[2]", "[2]", "[1]"]);
  assert.equal(citations[1].href, "/read/83/0/25#evidence");
  assert.deepEqual(nodes.filter(n => n.tag === "blockquote").map(n => n.textContent), [proof.text, extra.text]);
  await nodes.find(n => n.title === "Copy answer").onclick();
  assert.equal(copied[0], "The first idea. [1] [2] The next step. [2]\n\nThe result. [1]");
  const opening = citations[1].onclick({preventDefault() {}});
  assert.equal(lookups[0].url, "/read/83/0/25");
  lookups[0].reply(extra.text);
  await opening;
  assert.equal(el.readerTitle.textContent, extra.title);
});

test("a supporting paragraph stays separate from generated prose and retains citation numbering", async () => {
  const page = await browser(new Map());
  const extra = {...proof, paragraph: 2, section: "From the same passage",
    text: "Unrelated detail.", start: 21, end: 38};
  await page.ask([sources, {...proof, paragraph: 1, summary: "Routing."}, extra]);
  const restored = await page.reload();
  const nodes = restored.el.turns.all();
  const block = nodes.find(n => n.className === "note-passage");
  assert.ok(block.children.includes(extra.text));
  assert.equal(block.querySelector("a.cite").textContent, "[2]");
  assert.equal(block.querySelector("a.cite").href, "/read/12/21/38#evidence");
  assert.ok(nodes.some(n => n.className === "answer-topic" && n.textContent === extra.section));
});

test("a mismatched supporting quote prevents the entire sentence from displaying", async () => {
  const {el, ask} = await browser(new Map());
  await ask([sources, {...proof, summary: "Unsupported.", paragraph: 1, also: [{...proof, start: 0}]}]);
  assert.match(el.turns.all().find(n => n.className === "warning").textContent, /does not match/);
  assert.ok(!el.turns.all().some(n => n.className === "explanation"));
});

test("answer depth, sections and clickable citations survive reload", async () => {
  const store = new Map();
  const {el, ask, reload} = await browser(store);
  assert.equal(el.depth.value, "detailed");
  el.depth.value = "comprehensive";
  el.depth.onchange();
  const request = await ask([sources, {...proof, section: "Overview", summary: "Routing."}]);
  assert.equal(request.depth, "comprehensive");
  el.searchMode.onclick();
  assert.equal(el.depth.hidden, true);
  const restored = await reload();
  assert.equal(restored.el.depth.value, "comprehensive");
  const nodes = restored.el.turns.all();
  assert.equal(nodes.find(n => n.className === "answer-topic").textContent, "Overview");
  assert.equal(nodes.find(n => n.tag === "blockquote").textContent, proof.text);
  assert.equal(nodes.find(n => n.className === "cite").href, "/read/12/2/20#evidence");
  await nodes.find(n => n.title === "Copy answer").onclick();
  assert.deepEqual(restored.copied, ["Overview\nRouting. [1]"]);
});

test("thinking switch survives reload and unavailable planner, search always skips it", async () => {
  const store = new Map();
  let {el, ask} = await browser(store);
  assert.equal((await ask([sources, proof])).thinking, true);
  el.thinking.onclick();
  ({el, ask} = await browser(store));
  assert.equal(el.thinking["aria-checked"], "false");
  assert.equal((await ask([sources, proof])).thinking, false);
  el.thinking.onclick();
  el.searchMode.onclick();
  assert.equal(el.thinking.hidden, true);
  assert.equal((await ask([sources])).thinking, false);
  ({el, ask} = await browser(store, ""));
  assert.equal(el.thinking.disabled, true);
  assert.equal((await ask([sources, proof])).thinking, false);
  assert.equal((await browser(store)).el.thinking["aria-checked"], "true");
});

test("citations and search previews survive reload without retaining whole source chunks", async () => {
  const store = new Map();
  const {el, ask, reload} = await browser(store);
  await ask([sources, proof]);
  el.searchMode.onclick();
  await ask([sources]);
  assert.ok(!store.get(storeKey).includes("Unrelated detail."));
  const restored = await reload();
  const nodes = restored.el.turns.all();
  const citations = nodes.filter(n => n.className === "cite" && n.tag === "a");
  assert.equal(citations.length, 1);
  assert.equal(citations[0].href, "/read/12/2/20#evidence");
  assert.equal(nodes.find(n => n.className === "preview").textContent, proof.text);
  assert.match(nodes.find(n => n.className === "source-title").textContent, /Hybrid/);
  await nodes.find(n => n.title === "Copy answer").onclick();
  assert.deepEqual(restored.copied, ["Routing with OSPF. [1]"]);
});

test("a mismatched passage is rejected and malformed archives are ignored", async () => {
  const broken = {turns: [{question: "Missing source", hits: [], evidence: [proof]}]};
  const store = new Map([[storeKey, JSON.stringify([null, {turns: []}, broken])]]);
  const {el, ask} = await browser(store);
  await ask([sources, {...proof, text: "Invented content."}]);
  assert.match(el.turns.all().find(n => n.className === "warning").textContent, /does not match/);
  assert.ok(!store.get(storeKey).includes("Invented content."));
  assert.equal((await browser(store)).el.history.childElementCount, 1);
});

test("comparison rows share the original column headings and keep their own citations", async () => {
  const store = new Map();
  const {el, ask, open} = await browser(store);
  const header = "| TCP | UDP |";
  const rows = ["| Reliable | No guarantee |", "| Ordered | Unordered |"];
  const text = [header, "| --- | --- |", ...rows].join("\n");
  const evidence = rows.map(row => ({type: "evidence", text: row, header, source: 1,
    start: text.indexOf(row), end: text.indexOf(row) + row.length}));
  await ask([{...sources, hits: [{...hit, text}]}, ...evidence]);
  for (const reopen of [false, true]) {
    if (reopen) { el.new.onclick(); open(); }
    const nodes = el.turns.all();
    assert.equal(nodes.filter(node => node.tag === "table").length, 1);
    assert.deepEqual(nodes.filter(node => node.tag === "th").map(node => node.textContent), ["TCP", "UDP", "Source"]);
    assert.deepEqual(nodes.filter(node => node.tag === "a" && node.className === "cite").map(node => node.href),
      evidence.map(item => "/read/12/" + item.start + "/" + item.end + "#evidence"));
  }
});

function byTitle(el, title) {
  const node = el.all().find(n => n.title === title);
  assert.ok(node, title + " should be available");
  return node;
}
test("quick matches are debounced, scoped, keyboard accessible and discard stale responses", async () => {
  const store = new Map();
  const {el, ask, lookups, flushTimers} = await browser(store);
  const type = text => { el.question.value = text; el.question.oninput(); };
  type("OSPF");
  flushTimers();
  assert.equal(lookups.length, 0);
  el.searchMode.onclick();
  type("dat");
  type("data link lay");
  el.unit.value = "3";
  el.unit.onchange();
  flushTimers();
  assert.equal(lookups.length, 1);
  assert.equal(lookups[0].body.question, "data link lay");
  assert.equal(lookups[0].body.unit, "3");
  type("routi");
  flushTimers();
  assert.ok(lookups[0].signal.aborted);
  lookups[1].reply([{...hit, before: "😀 ", match: "Routing", after: " with OSPF"}]);
  await new Promise(setImmediate);
  lookups[0].reply([{...hit, id: 66, match: "link"}]);
  await new Promise(setImmediate);
  assert.equal(el.quickLinks.firstElementChild.href, "/read/12/2/20#evidence");
  assert.equal(el.quickLinks.querySelector("mark").textContent, "Routing");
  el.question.onkeydown({key: "ArrowDown", preventDefault() {}});
  assert.ok(el.quickLinks.firstElementChild.focused);
  el.quickLinks.firstElementChild.onkeydown({key: "Escape", preventDefault() {}});
  assert.ok(el.quick.hidden);
  assert.equal(store.has(storeKey), false);
  el.exact.onclick();
  type("routing");
  flushTimers();
  assert.equal(lookups.length, 2);
  assert.equal((await ask([sources])).mode, "exact");
});

test("glossary entries and related terms link to the correct original passage", async () => {
  const {el, lookups, ask} = await browser(new Map());
  const terms = [{...hit, short: "OSPF", name: "Open Shortest Path First"},
    {...hit, short: "TCP", name: "Transmission Control Protocol"}];
  el.unit.value = "2";
  const pending = el.glossary.onclick();
  assert.equal(lookups[0].url, "/api/glossary");
  assert.equal(lookups[0].body.unit, "2");
  lookups[0].reply(terms);
  await pending;
  assert.equal(el.termList.childElementCount, 2);
  el.termFilter.value = "path first";
  el.termFilter.oninput();
  assert.equal(el.termList.childElementCount, 1);
  const url = "/read/12/2/20#evidence";
  assert.equal(el.termList.firstElementChild.href, url);
  el.closeTerms.onclick();
  await ask([{...sources, glossary: terms}, proof]);
  assert.equal(el.turns.all().find(node => node.className === "term-link").href, url);
});

test("flashcards retain just selected quotes and citations after deleting the chat", async () => {
  const store = new Map();
  const {el, ask} = await browser(store);
  const second = {...proof, source: 2, start: 0, end: 17, text: "OSPF uses graphs."};
  await ask([{...sources, hits: [hit, {...hit, id: 21, text: second.text, unit: "4"}]}, proof, second]);
  byTitle(el.turns, "Make a flashcard").onclick();
  const form = el.cardContent;
  form.querySelector("textarea").value = "What does OSPF use?";
  form.querySelector("input").checked = false;
  byTitle(form, "Save card").onclick();
  assert.equal(el.due.textContent, "1 due");
  byTitle(el.history, "Delete chat").onclick();
  const key = "folio.cards.v1";
  assert.equal(store.get(storeKey), "[]");
  assert.ok(!store.get(key).includes("Routing with OSPF"));
  const page = (await browser(store)).el;
  page.unit.value = "3";
  page.deck.onclick();
  assert.ok(!page.cardContent.all().some(n => n.title === "Review due"));
  page.closeCards.onclick();
  page.unit.value = "4";
  page.deck.onclick();
  const area = page.cardContent;
  byTitle(area, "Review due").onclick();
  assert.ok(!area.querySelector("a"));
  assert.equal(area.all().find(n => n.className === "card-face").textContent, "What does OSPF use?");
  byTitle(area, "Show answer").onclick();
  assert.equal(area.querySelector("a").href, "/read/21/0/17#evidence");
  byTitle(area, "Got it · 1 day").onclick();
  const saved = JSON.parse(store.get(key))[0];
  assert.ok(saved.due > Date.now() + 22*3600000);
  assert.equal(saved.level, 1);
  assert.equal(page.due.textContent, "");
  assert.ok(byTitle(area, "Review due").disabled);
  byTitle(area, "Review all").onclick();
  byTitle(area, "Show answer").onclick();
  byTitle(area, "Again · 10 min").onclick();
  const again = JSON.parse(store.get(key))[0];
  assert.ok(again.due - Date.now() <= 600000 && again.due - Date.now() > 590000);
  assert.equal(again.level, 0);
  byTitle(area, "Review all").onclick();
  byTitle(area, "Delete").onclick();
  byTitle(area, "Confirm delete").onclick();
  assert.equal(store.get(key), "[]");
});

test("original page viewer navigates scans while keeping the cited text in place", async () => {
  const {el, ask, lookups} = await browser(new Map());
  await ask([sources, proof]);
  const event = {preventDefault() {}};
  const opening = el.turns.all().find(node => node.className === "cite").onclick(event);
  lookups[0].reply("scans");
  await opening;
  el.readerScroll.scrollTop = 750;
  el.scan2.onclick(event);
  assert.ok(el.originalPanel.open);
  assert.equal(el.originalPage.src, "/api/scan/12/1");
  assert.equal(el.scanKind.textContent, "Page");
  assert.equal(el.scanCount.textContent, "of 3");
  el.originalPage.onload();
  assert.equal(el.originalPage.hidden, false);
  el.nextScan.onclick();
  assert.equal(el.originalPage.src, "/api/scan/12/2");
  assert.ok(el.nextScan.disabled);
  el.scanNumber.value = "1";
  el.scanTools.onsubmit(event);
  assert.ok(el.previousScan.disabled);
  assert.equal(el.originalPage.src, "/api/scan/12/0");
  el.originalPanel.onkeydown({...event, key: "ArrowRight"});
  assert.equal(el.originalPage.src, "/api/scan/12/1");
  el.closeOriginal.onclick();
  assert.equal(el.readerScroll.scrollTop, 750);
});

test("citations open in the right panel and quotes become editable, recoverable notes", async () => {
  const store = new Map();
  const {el, ask, lookups, body} = await browser(store);
  await ask([{...sources, hits: [{...hit, subject: "Networks", unit: "3", location: "Page 9"}]}, proof]);
  const citation = el.turns.all().find(node => node.className === "cite" && node.tag === "a");
  assert.ok(!citation.target);
  let prevented = false;
  const opening = citation.onclick({preventDefault() { prevented = true; }});
  assert.ok(prevented);
  assert.equal(lookups[0].url, "/read/12/2/20");
  lookups[0].reply(proof.text);
  await opening;
  assert.ok(body.classList.contains("with-reader"));
  assert.equal(el.readerPane.hidden, false);
  assert.equal(el.evidence.scrolled.block, "center");
  el.readerScroll.scrollTop = 180;
  el.quote.onclick();
  assert.equal(el.notebook.hidden, false);
  assert.equal(el.noteSubject.value, "Networks");
  assert.equal(el.noteUnit.value, "3");
  assert.match(el.noteBody.value, /Routing with OSPF.*\n\n— Lecture 1 · Page 9/);
  el.chatTab.onclick();
  assert.equal(el.readerScroll.scrollTop, 180);
  el.notesTab.onclick();
  assert.equal(el.editor.hidden, false);
  assert.equal(el.readerPane.hidden, false);
  el.focusReader.onclick();
  assert.ok(body.classList.contains("reader-expanded"));
  el.closeReader.onclick();
  assert.ok(el.readerPane.hidden);
  assert.equal(el.editor.hidden, false);
  assert.ok(store.get("pin.drafts.v1").includes("OSPF"));
  const reloaded = await browser(store);
  const page = reloaded.el;
  page.notesTab.onclick();
  reloaded.lookups[0].reply({subjects: ["Networks"], notes: []});
  await new Promise(setImmediate);
  page.draftList.firstElementChild.onclick();
  assert.equal(page.noteBody.value, el.noteBody.value);
  page.noteTitle.value = "My routing note";
  page.editor.oninput();
  const update = page.editor.onsubmit({preventDefault() {}});
  const request = reloaded.lookups[1];
  assert.equal(request.body.title, "My routing note");
  assert.equal(request.body.subject, "Networks");
  request.reply({...request.body, id: "pin-123", version: "v1"});
  await update;
  assert.match(page.saveStatus.textContent, /Saved in KnowledgeBase/);
  assert.equal(store.get("pin.drafts.v1"), "{}");
  page.noteBody.value = "A newer draft.";
  page.editor.oninput();
  const edit = page.editor.onsubmit({preventDefault() {}});
  assert.equal(reloaded.lookups[2].body.version, "v1");
  reloaded.lookups[2].reply({error: "Changed elsewhere"}, 409);
  await edit;
  assert.equal(page.saveCopy.hidden, false);
  assert.match(store.get("pin.drafts.v1"), /newer draft/);
  const copy = page.saveCopy.onclick();
  assert.equal(reloaded.lookups[3].body.id, "");
  reloaded.lookups[3].reply({...reloaded.lookups[3].body, id: "pin-456", version: "v2"});
  await copy;
});

test("late reader replies cannot overwrite the next citation, stale links leave chat intact", async () => {
  const {el, ask, lookups} = await browser(new Map());
  await ask([sources, proof]);
  const link = el.turns.all().find(node => node.className === "source-card");
  let pending = link.onclick({preventDefault() {}});
  const newer = link.onclick({preventDefault() {}});
  assert.ok(lookups[0].signal.aborted);
  lookups[1].reply("Newest quote");
  await newer;
  lookups[0].reply("Outdated quote");
  await pending;
  assert.equal(el.evidence.textContent, "Newest quote");
  pending = link.onclick({preventDefault() {}});
  lookups[2].reply("gone", 410);
  await pending;
  assert.match(el.readerStatus.textContent, /changed/);
  assert.ok(el.readerTools.hidden);
  assert.equal(el.turns.childElementCount, 1);
  el.closeReader.onclick();
  assert.ok(el.readerPane.hidden);
});

test("Ask about this uses the exact reader location once and leaves a question draft intact", async () => {
  const store = new Map();
  const {el, ask, requests, replies, lookups} = await browser(store);
  await ask([sources, proof]);
  const cite = el.turns.all().find(n => n.className === "cite" && n.tag === "a");
  const opening = cite.onclick({preventDefault() {}});
  lookups[0].reply(proof.text);
  await opening;
  el.question.value = "Why does this matter?";
  el.askPassage.onclick();
  assert.equal(el.attachment.hidden, false);
  assert.equal(el.anchorText.textContent, proof.text);
  assert.equal(el.anchorTitle.textContent, hit.title);
  assert.equal(el.question.value, "Why does this matter?");
  replies.push([sources, proof, {type: "done"}]);
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests[1].anchor, "12/102/120");
  assert.equal(requests[1].question, "Why does this matter?");
  assert.equal(requests[1].previous, "");
  assert.equal(el.attachment.hidden, true);
  assert.ok(el.turns.all().some(n => n.className === "prompt-quote" && n.textContent === proof.text));
  el.askPassage.onclick();
  el.removeAnchor.onclick();
  assert.equal((await ask([sources, proof])).anchor, "");
  assert.equal(JSON.parse(store.get(storeKey))[0].turns[1].attachment.address, "12/102/120");
});

test("find in a lecture wraps in both directions and attaches the right Unicode occurrence", async () => {
  const {el, ask, lookups, flushTimers, requests, replies} = await browser(new Map());
  await ask([sources, proof]);
  const cite = el.turns.all().find(n => n.className === "cite" && n.tag === "a");
  const opening = cite.onclick({preventDefault() {}});
  lookups[0].reply(proof.text);
  await opening;
  el.findLecture.onclick();
  el.findText.value = "a+b";
  el.findText.oninput();
  flushTimers();
  assert.equal(el.findCount.textContent, "1 / 2");
  const event = {preventDefault() {}};
  el.findPrev.onclick();
  assert.equal(el.findCount.textContent, "2 / 2");
  el.findBar.onsubmit(event);
  assert.equal(el.findCount.textContent, "1 / 2");
  el.findText.onkeydown({...event, key: "Enter", shiftKey: true});
  el.askPassage.onclick();
  assert.equal(el.anchorText.textContent, "A+B");
  replies.push([sources, proof, {type: "done"}]);
  await el.composer.onsubmit(event);
  assert.equal(requests.at(-1).anchor, "12/206/209");
  assert.equal(requests.at(-1).question, "Explain this passage in simple terms.");
  el.findText.value = "absent";
  el.findText.oninput();
  flushTimers();
  assert.equal(el.findCount.textContent, "No matches");
  assert.ok(el.findNext.disabled);
  el.jump.onclick();
  assert.ok(el.findBar.hidden);
  assert.equal(el.evidence.scrolled.block, "center");
  assert.equal(lookups.length, 1);
});

test("reader attachment clears on mode change, chat change and filter change", async () => {
  const {el, ask, lookups} = await browser(new Map());
  await ask([sources, proof]);
  const cite = el.turns.all().find(n => n.className === "cite" && n.tag === "a");
  const opening = cite.onclick({preventDefault() {}});
  lookups[0].reply(proof.text);
  await opening;
  for (const action of [el.searchMode.onclick, el.new.onclick, el.unit.onchange]) {
    el.askPassage.onclick();
    assert.equal(el.attachment.hidden, false);
    action();
    assert.equal(el.attachment.hidden, true);
  }
});

test("previous and next visit each distinct cited range and fetch the lecture again", async () => {
  const {el, ask, lookups} = await browser(new Map());
  const second = {...proof, start: 21, end: 38, text: "Unrelated detail."};
  await ask([sources, {...proof, paragraph: 1, summary: "Summary."},
    {...second, paragraph: 1, summary: "More.", also: [proof]}]);
  const link = el.turns.all().find(n => n.tag === "a" && n.className === "cite");
  const opening = link.click();
  lookups[0].reply(proof.text);
  await opening;
  assert.equal(el.citationBar.hidden, false);
  assert.equal(el.citationCount.textContent, "Passage 1 of 2");
  assert.ok(el.prevCitation.disabled);
  const next = el.nextCitation.onclick();
  assert.equal(lookups[1].url, "/read/12/21/38");
  lookups[1].reply(second.text);
  await next;
  assert.ok(el.nextCitation.disabled);
  assert.equal(el.citationCount.textContent, "Passage 2 of 2");
  const back = el.prevCitation.onclick();
  assert.equal(lookups[2].url, lookups[0].url);
  lookups[2].reply(proof.text);
  await back;
  assert.equal(el.evidence.textContent, proof.text);
  el.closeReader.onclick();
  assert.equal(el.citationBar.hidden, true);
  assert.equal(el.nextCitation.onclick, null);
});

test("Ask again uses the new depth and keeps the passage and a separate draft", async () => {
  const {el, ask, lookups, replies, requests} = await browser(new Map());
  await ask([sources, proof]);
  const opening = el.turns.all().find(n => n.className === "cite").click();
  lookups[0].reply(proof.text);
  await opening;
  el.askPassage.onclick();
  await ask([sources, proof]);
  const retry = el.turns.all().filter(n => n.title === "Ask again with the current settings").at(-1);
  el.question.value = "Draft question";
  el.depth.value = "brief";
  el.depth.onchange();
  replies.push([sources, proof, {type: "done"}]);
  await retry.click();
  assert.equal(requests.length, 3);
  assert.equal(requests[2].depth, "brief");
  assert.equal(requests[2].anchor, "12/102/120");
  assert.equal(requests[2].previous, "");
  assert.equal(el.question.value, "Draft question");
});

test("a manual reader selection takes priority and sends Unicode offsets without the selected text", async () => {
  const {el, ask, lookups, selectText, requests, replies} = await browser(new Map());
  await ask([sources, proof]);
  const opening = el.turns.all().find(n => n.className === "cite").click();
  lookups[0].reply(proof.text);
  await opening;
  const line = el.lecture.querySelector("[data-pos]");
  line.textContent = "😀 Selected text here.";
  selectText(line, 3, 16);
  el.askPassage.onclick();
  assert.equal(el.anchorText.textContent, "Selected text");
  replies.push([sources, proof, {type: "done"}]);
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.at(-1).anchor, "12/202/215");
  assert.ok(!JSON.stringify(requests.at(-1)).includes("Selected text"));
});

test("a long cross-block reader selection keeps canonical Unicode offsets and reaches the ask flow", async () => {
  const {el, ask, lookups, selectRange, requests, replies} = await browser(new Map());
  await ask([sources, proof]);
  const opening = el.turns.all().find(n => n.className === "cite").click();
  lookups[0].reply(proof.text);
  await opening;
  const line = el.lecture.querySelector("[data-pos]");
  line.textContent = "😀 " + "long selection ".repeat(100);
  const next = new Element("[data-pos]");
  next.setAttribute("data-pos", "1600");
  next.textContent = "end!";
  el.lecture.querySelector("article").append(next);
  selectRange(line, 3, next, 3, line.textContent.slice(3) + "\n\nend");
  el.askPassage.onclick();
  replies.push([sources, proof, {type: "done"}]);
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.at(-1).anchor, "12/202/1603");
});

test("Simplify makes a fresh simple ask and preserves the draft and earlier context", async () => {
  const {el, ask, requests, replies} = await browser(new Map());
  await ask([sources, proof]);
  replies.push([sources, proof, {type: "done"}]);
  el.question.value = "How is that used?";
  await el.composer.onsubmit({preventDefault() {}});
  const original = requests.at(-1);
  el.question.value = "Unsent follow-up draft";
  const response = [{...sources, simple: true}, {...proof, paragraph: 1, summary: "Simple wording."}, {type: "done"}];
  replies.push(response);
  const simplify = el.turns.all().filter(node => node.title === "Simplify this answer").at(-1);
  assert.ok(simplify && !simplify.hidden);
  await simplify.onclick();
  assert.equal(requests.at(-1).question, original.question);
  assert.equal(requests.at(-1).previous, original.previous);
  assert.equal(requests.at(-1).style, "simple");
  assert.equal(el.question.value, "Unsent follow-up draft");
  assert.ok(el.turns.all().some(node => node.className === "explanation" && node.children.includes("Simple wording.")));
  replies.push(response);
  await el.turns.all().filter(node => node.title === "Ask again with the current settings").at(-1).onclick();
  assert.equal(requests.length, 4);
  assert.deepEqual(requests.at(-1), requests.at(-2));
});

test("a web command with an attached note stays in the composer until the passage is removed", async () => {
  const {el, ask, requests, lookups} = await browser(new Map());
  await ask([sources, proof]);
  const opening = el.turns.querySelector("a.cite").click();
  lookups[0].reply(proof.text);
  await opening;
  el.askPassage.onclick();
  el.question.value = "@websearch Is this correct?";
  el.question.oninput();
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.length, 1);
  assert.equal(el.attachment.hidden, false);
  assert.equal(el.question.value, "@websearch Is this correct?");
  assert.match(el.composer.querySelector("p.composer-hints").textContent, /Remove the reader passage/);
});

test("web prefixes are combinable, scoped locally without earlier turns and retained as safe external citations", async () => {
  const storage = new Map();
  const subjects = [{subject: "Networks", files: 2, chunks: 4, units: ["3"], collections: ["Lectures"]}];
  const {el, requests, replies, reload} = await browser(storage, undefined, new Map(), subjects);
  byTitle(el.subjects, "Networks").click();
  replies.push([sources, proof, {type: "done"}]);
  el.question.value = "Explain routing";
  await el.composer.onsubmit({preventDefault() {}});
  const webHit = {id: "web:https://example.org/route", title: "Route details", url: "https://example.org/route",
    location: "example.org", text: "Route details.", highlight: [0, 13]};
  const webProof = {type: "evidence", source: 1, start: 0, end: 14, text: "Route details.",
    paragraph: 1, summary: "A web explanation."};
  replies.push([{type: "sources", mode: "Web", ms: 8, hits: [webHit], web: true, provider: "duckduckgo", simple: true, search_query: "<script>routing</script> study topic"},
    webProof, {type: "done"}]);
  el.unit.value = "3";
  el.collection.value = "Lectures";
  const prompt = "@SiMpLe @WeBsArCh Explain this route";
  el.question.value = prompt;
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.at(-1).question, prompt);
  assert.equal(requests.at(-1).previous, "");
  assert.equal(requests.at(-1).subject, "Networks");
  assert.equal(requests.at(-1).unit, "3");
  assert.equal(requests.at(-1).collection, "Lectures");
  assert.equal(requests.at(-1).anchor, "");
  assert.equal(requests.at(-1).style, "simple");
  assert.equal(requests.at(-1).thinking, false);
  const citation = el.turns.all().find(node => node.className === "cite" && node.href === webHit.url);
  assert.equal(citation.href, webHit.url);
  assert.equal(citation.target, "_blank");
  assert.equal(citation.rel, "noopener noreferrer");
  assert.ok(storage.get(storeKey).includes(webHit.url));
  assert.equal(el.turns.querySelector("p.web-query").textContent, "Search query: <script>routing</script> study topic");
  assert.equal(el.turns.querySelector("script"), undefined);
  const restored = await reload();
  assert.equal(restored.requests.length, 0);
  assert.equal(restored.el.turns.querySelector("p.web-query").textContent, "Search query: <script>routing</script> study topic");
  assert.ok(restored.el.turns.all().some(node => node.className === "proof" && node.href === webHit.url));
  const flashcardButtons = el.turns.all().filter(node => node.title === "Make a flashcard");
  flashcardButtons.at(-1).onclick();
  el.cardContent.querySelector("textarea").value = "What does this web source say?";
  byTitle(el.cardContent, "Save card").onclick();
  assert.ok(storage.get("folio.cards.v1").includes(webHit.url));

  replies.push([sources, proof, {type: "done"}]);
  el.question.value = "What about the next step?";
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.at(-1).previous, "");
  assert.equal(requests.at(-1).style, "explain");
  replies.push([{type: "sources", mode: "Web", ms: 3, hits: [], web: true, provider: "firecrawl"}, {type: "done"}]);
  el.question.value = "@WEBSEARCH   ";
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.at(-1).question, "@WEBSEARCH");
  assert.equal(requests.at(-1).previous, "");
});

test("restored unsafe web citations are inert", async () => {
  const unsafe = {id: "web:javascript:alert(1)", url: "javascript:alert(1)", title: "Unsafe",
    text: "Unsafe source."};
  const credentials = {id: "web:https://user:pass@example.org/", url: "https://user:pass@example.org/",
    title: "Credentials", text: "Credential source."};
  const turn = {question: "What happened?", mode: "ask", hits: [unsafe, credentials],
    answer: "See [1] and [2].", evidence: []};
  const store = new Map([[storeKey, JSON.stringify([{subject: "", unit: "", collection: "", turns: [turn]}])]]);
  const {el, open} = await browser(store);
  open();
  const citation = el.turns.all().find(node => node.className === "cite");
  assert.ok(citation);
  assert.equal(citation.href, undefined);
  const unsafeLinks = el.turns.all().filter(node => node.className === "cite");
  assert.equal(unsafeLinks.length, 2);
  assert.ok(unsafeLinks.every(link => link.href === undefined));
});

test("web search has no picker and repeats automatically from a saved billing error", async () => {
  const question = "@websearch explain NAK";
  const turn = {question, web: true, provider: "ollama", mode: "ask", style: "explain",
    answer: "", hits: [], evidence: [], warning: "Ollama web search is unavailable. Try again later."};
  const storage = new Map([[storeKey, JSON.stringify([{id: "old", subject: "", unit: "", collection: "", turns: [turn]}])],
    ["pin.webProvider", "ollama"]]);
  const {el, requests, replies, open, reload} = await browser(storage);
  open();
  assert.equal(requests.length, 0);
  assert.equal(el.webProvider, undefined);
  assert.equal(el.turns.querySelector("button.web-retry"), undefined);
  assert.ok(el.turns.all().some(node => node.children.includes("Retry web search")));
  const webHit = {...hit, id: "web:https://example.org/", url: "https://example.org/"};
  const response = provider => [{...sources, web: true, hits: [webHit], mode: "Web search", provider},
    {...proof, paragraph: 1, summary: "Supported by the search."}, {type: "done"}];
  el.question.value = "Unsent private draft";
  replies.push(response("firecrawl"));
  await byTitle(el.turns, "Ask again with the current settings").click();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].question, question);
  assert.equal(requests[0].web_provider, undefined);
  assert.equal(requests[0].previous, "");
  assert.equal(el.question.value, "Unsent private draft");
  assert.equal(el.turns.querySelector("a.cite").href, webHit.url);
  assert.equal(el.turns.all().filter(node => node.children.includes("Retry web search")).length, 1);
  assert.ok(el.turns.all().some(node => node.children.includes("Ask again")));
  const restored = await reload();
  assert.equal(restored.requests.length, 0);
  assert.ok(restored.el.turns.all().some(n => n.textContent === "Web answer · Firecrawl"));
  restored.replies.push(response("duckduckgo"));
  await restored.el.turns.all().filter(n => n.title === "Ask again with the current settings").at(-1).click();
  assert.deepEqual(restored.requests[0], requests[0]);
  assert.ok(restored.el.turns.all().some(n => n.textContent === "Web answer · DuckDuckGo"));
});

test("web disclosure names both destinations and local questions still use Thinking", async () => {
  const {el, ask, requests} = await browser(new Map());
  el.question.value = "@simple @websarch explain a relay";
  el.question.oninput();
  assert.equal(el.thinking.hidden, true);
  assert.match(el.composer.querySelector("p.composer-hints").textContent, /matching notes.*locally.*DuckDuckGo.*Firecrawl.*study topic/);
  el.question.value = "Explain a relay";
  el.question.oninput();
  assert.equal(el.thinking.hidden, false);
  await ask([sources, proof]);
  assert.equal(requests[0].web_provider, undefined);
  assert.equal(requests[0].thinking, true);
});

test("a stale server cannot silently send a web question to Ollama", async () => {
  const {el, requests, ask} = await browser(new Map(), "", new Map(), [], false);
  el.question.value = "@websearch explain a relay";
  el.question.oninput();
  assert.match(el.composer.querySelector("p.composer-hints").textContent, /systemctl --user restart folio.service/);
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.length, 0);
  assert.match(el.notice.textContent, /Restart folio.service/);
  assert.equal(el.question.value, "@websearch explain a relay");
  await ask([sources, proof]);
  assert.equal(requests.length, 1);
});

test("automatic web search requires local query planning support", async () => {
  const {el, requests} = await browser(new Map(), "", new Map(), [], true, false);
  el.question.value = "@websearch explain a relay";
  await el.composer.onsubmit({preventDefault() {}});
  assert.equal(requests.length, 0);
  assert.match(el.notice.textContent, /Restart folio.service/);
});

test("Thinking starts on for Instruct, names the planner and respects an explicit opt-out", async () => {
  const store = new Map();
  const tag = "qwen3:4b-instruct";
  const {el, ask, reload} = await browser(store, tag);
  assert.equal(el.thinking["aria-checked"], "true");
  assert.match(el.thinking.title, /Qwen3 4B Instruct/);
  assert.equal((await ask([{...sources, planning: tag}, {...sources, thinking: tag}, proof])).thinking, true);
  assert.match(el.turns.querySelector("div.source-title").textContent, /Search planned with Qwen3 4B Instruct/);
  el.thinking.onclick();
  const reloaded = await reload();
  assert.equal((await reloaded.ask([sources, proof])).thinking, false);
});
