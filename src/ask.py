"""Per-question Ask commands shared by the web interface and CLI."""
import re


COMMAND = re.compile(r"@(simple|websearch|websarch)(?=\s|$)\s*", re.I)


def ask_options(text, style="", *, anchor=""):
    """Only explicit leading commands on the current question can enable web access."""
    question = text.strip()
    web = False
    while command := COMMAND.match(question):
        if command[1].lower() == "simple":
            style = "simple"
        else:
            web = True
        question = question[command.end():]
    if web and anchor:
        raise ValueError("Remove the attached passage before using web search. Type a standalone question.")
    if not question and anchor and style == "simple":
        question = "Explain this passage."
    if not question or len(question) > 1200:
        raise ValueError("Ask a question between 1 and 1,200 characters after any commands.")
    if style not in ("", "explain", "simple", "quotes"):
        raise ValueError("Choose an explanation, a simple explanation or exact quotes.")
    if style == "explain" and re.search(r"\bin (?:simple|plain) (?:terms|language|words)\b", question, re.I):
        style = "simple"
    return question, style or ("explain" if web or anchor else "quotes"), web


def previous_question(text):
    """Keep a previous local topic for follow-ups without inheriting any commands."""
    if not text:
        return ""
    try:
        question, _, web = ask_options(text)
    except ValueError:
        return ""
    return "" if web else question
