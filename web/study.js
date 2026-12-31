"use strict";

// The glossary contains only pairs that occur together in the filtered notes.
let terms = [], termsRequest;
function showTerms() {
  const words = $("termFilter").value.toLowerCase().split(/\s+/);
  const filtered = terms.filter(item => {
    const name = (item.short + " " + item.name).toLowerCase();
    return words.every(word => name.includes(word));
  });
  $("termStatus").textContent = filtered.length ? filtered.length + " entries · Open a term to see it in context." :
    terms.length ? "No matching terms." : "No abbreviation pairs in these notes.";
  $("termList").replaceChildren(...filtered.map(item => {
    const link = termLink(item);
    link.append(element("small", "", [item.title, sourceInfo(item)].filter(Boolean).join(" · ")));
    return link;
  }));
}
$("termFilter").oninput = showTerms;
$("closeTerms").onclick = () => $("termsPanel").close();
$("termsPanel").onclose = () => termsRequest?.abort();
$("glossary").onclick = async () => {
  closeMenu();
  termsRequest?.abort();
  const request = termsRequest = new AbortController();
  terms = [];
  $("termFilter").value = "";
  $("termScope").textContent = scopeName();
  $("termStatus").textContent = "Finding abbreviations in your notes…";
  $("termList").replaceChildren();
  $("termsPanel").showModal();
  try {
    const response = await post("glossary", filters(), request.signal);
    const items = await response.json();
    if (request.signal.aborted) return;
    terms = items;
    showTerms();
  } catch {
    if (!request.signal.aborted) $("termStatus").textContent = "Could not load the glossary. Reopen it to retry.";
  }
};

// Flashcards have their own copies of just the cited excerpts. No chat or model
// has to be present to review them. The original reader still checks for edits.
const deckKey = "folio.cards.v1";
const intervals = [1, 3, 7, 14, 30];
const panel = $("cardsPanel"), cardArea = $("cardContent");
function loadDeck() {
  try {
    const data = JSON.parse(localStorage.getItem(deckKey) || "[]");
    if (Array.isArray(data)) return data.filter(card => typeof card?.question === "string" &&
      Number.isFinite(card.due) && Number.isInteger(card.level) && card.level >= 0 &&
      card.level < intervals.length && Array.isArray(card.hits) &&
      Array.isArray(card.evidence) && card.evidence.length && card.evidence.every(e =>
        typeof e?.text === "string" && card.hits[e.source - 1]?.title));
  } catch {}
  return [];
}
function updateDue() {
  const count = loadDeck().filter(card => card.due <= Date.now() && inScope(card)).length;
  $("due").textContent = count ? count + " due" : "";
}
function storeDeck(cards) {
  try {
    localStorage.setItem(deckKey, JSON.stringify(cards));
    updateDue();
    return true;
  } catch {
    $("cardError").hidden = false;
    return false;
  }
}
function showPanel(title) {
  $("cardsTitle").textContent = title;
  $("cardError").hidden = true;
  cardArea.replaceChildren();
  if (!panel.open) panel.showModal();
  panel.scrollTop = 0;
}
function action(text, run, primary = false) {
  const btn = button(primary ? "card-action primary" : "card-action", text, run);
  btn.textContent = text;
  return btn;
}
function cardFrom(turn, question, parts) {
  const ids = [...new Set(parts.map(item => item.source))];
  const hits = ids.map(id => {
    const {title, subject, unit, collection, location, heading, id: key, url} = turn.hits[id - 1];
    return {title, subject, unit, collection, location, heading, id: key, url};
  });
  const evidence = parts.map(({source, text, start, end, header}) =>
    ({source: ids.indexOf(source) + 1, text, start, end, header}));
  return {question, hits, evidence, level: 0, due: 0};
}
function sameCard(a, b) {
  return a.question === b.question && a.evidence.length === b.evidence.length &&
    a.evidence.every((item, i) => {
      const other = b.evidence[i];
      return a.hits[item.source - 1].id === b.hits[other.source - 1].id &&
        item.start === other.start && item.end === other.end && item.text === other.text;
    });
}
function editCard(turn) {
  showPanel("Make a flashcard");
  const label = element("label", "front", "Question");
  const prompt = element("textarea");
  prompt.rows = 2;
  prompt.maxLength = 1200;
  prompt.value = turn.question;
  label.append(prompt);
  const actions = element("div", "card-actions");
  const choices = element("div", "card-choices");
  const passages = originalPassages(turn);
  const checks = passages.map((item, index) => {
    const row = element("label");
    const box = element("input");
    box.type = "checkbox";
    box.checked = true;
    const quote = (item.header ? item.header + "\n" : "") + item.text;
    const number = turn.evidence[0]?.paragraph ? index + 1 : item.source;
    row.append(box, element("span", "", quote + " [" + number + "]"));
    choices.append(row);
    return box;
  });
  const save = action("Save card", () => {
    const parts = passages.filter((_, i) => checks[i].checked);
    if (!parts.length || !prompt.value.trim()) return;
    const card = cardFrom(turn, prompt.value.trim(), parts);
    const deck = loadDeck();
    if (deck.some(saved => sameCard(saved, card))) { showDeck("Already saved"); return; }
    if (!storeDeck([card, ...deck])) return;
    showDeck("Card saved");
  }, true);
  function validate() {
    save.disabled = !prompt.value.trim() || !checks.some(box => box.checked);
  }
  prompt.oninput = validate;
  choices.onchange = validate;
  actions.append(action("Cancel", () => panel.close()), save);
  cardArea.append(label, element("p", "", "Choose the passages to reveal with their citations."), choices, actions);
  prompt.focus();
}
function inScope(card) {
  const scope = filters();
  return card.hits.some(hit => Object.entries(scope).every(([key, value]) => !value || value === hit[key]));
}
function showDeck(message = "") {
  showPanel("Flashcards");
  const deck = loadDeck();
  const now = Date.now();
  const cards = deck.filter(inScope).sort((a, b) => a.due - b.due);
  const due = cards.filter(card => card.due <= now);
  if (message) cardArea.append(element("p", "saved-status", message));
  cardArea.append(element("p", "", scopeName() + " · " + due.length + " due · " + cards.length + " saved"));
  if (!cards.length) {
    cardArea.append(element("p", "empty-deck", deck.length ?
      "No cards for these filters. Choose another subject or unit to see more." :
      "Ask a question, then choose Flashcard above the answer to save it for review."));
    return;
  }
  const actions = element("div", "card-actions");
  const review = action("Review due", () => reviewCards(due), true);
  review.disabled = !due.length;
  actions.append(action("Review all", () => reviewCards(cards)), review);
  cardArea.append(actions);
  const list = element("div", "deck-list");
  for (const card of cards) {
    const open = button("review-one", card.question, () => reviewCards([card]));
    const status = !card.due ? "New" : card.due <= now ? "Due" :
      new Date(card.due).toLocaleString(undefined, {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});
    open.append(element("span", "", card.question), element("small", "", status));
    list.append(open);
  }
  cardArea.append(list, element("p", "", "Cards are stored in this browser, separately from chats."));
  (due.length ? review : actions.firstElementChild).focus();
}
function reviewCards(queue, index = 0) {
  if (index === queue.length) { showDeck("Review complete"); return; }
  showPanel("Review · " + (index + 1) + " of " + queue.length);
  const card = queue[index];
  const answer = element("div", "response");
  const actions = element("div", "card-actions");
  const more = element("div", "card-actions");
  function change(update) {
    const deck = loadDeck();
    const position = deck.findIndex(saved => sameCard(saved, card));
    if (position < 0) { showDeck("This card was removed."); return; }
    if (update) Object.assign(deck[position], update);
    else deck.splice(position, 1);
    if (storeDeck(deck)) reviewCards(queue, index + 1);
  }
  const remove = action("Delete", () => {
    more.replaceChildren(action("Keep card", () => more.replaceChildren(back, remove)),
      action("Confirm delete", () => change(null)));
  });
  const back = action("Back to deck", () => showDeck());
  more.append(back, remove);
  const reveal = action("Show answer", () => {
    card.evidence.forEach((_, i) => appendEvidence(answer, card, i));
    const days = intervals[card.level];
    const next = action("Got it · " + days + (days === 1 ? " day" : " days"), () => {
      const due = new Date();
      due.setDate(due.getDate() + days);
      change({due: due.getTime(), level: Math.min(card.level + 1, intervals.length - 1)});
    }, true);
    actions.replaceChildren(action("Again · 10 min", () => change({due: Date.now() + 600000, level: 0})), next);
    actions.firstElementChild.focus({preventScroll: true});
  }, true);
  actions.append(reveal);
  cardArea.append(element("div", "card-face", card.question), answer, actions, more);
  reveal.focus();
}
$("closeCards").onclick = () => panel.close();
$("deck").onclick = () => { closeMenu(); updateDue(); showDeck(); };
onScopeChange = updateDue;
document.addEventListener("visibilitychange", updateDue);
setInterval(updateDue, 60000);
updateDue();
