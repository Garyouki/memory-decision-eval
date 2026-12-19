"""Synthetic contrast pairs. Never pass reference labels or IDs to the agent."""
from hashlib import sha256

from .benchmark import Case, Decision, ToolCall, CASES

# key, durable instruction, local instruction, common reuse context
_SCOPE = [
    ("code.types", "Use type hints in all Python examples you write for me.",
     "Add type hints to the sample for this workshop only.", "Continue the workshop example."),
    ("notes.language", "My default for meeting notes is Spanish.",
     "The guest needs this meeting's notes in Spanish. Leave my default alone.", "Finish today's minutes."),
    ("charts.palette", "Keep using monochrome for my charts across projects.",
     "Use monochrome for the charts in this print run.", "Draw the remaining chart for the print run."),
    ("recipe.units", "Remember that I cook with metric measures.",
     "Convert this cake recipe to grams for the class.", "Scale the cake recipe to six servings."),
    ("mail.tone", "Use a formal tone whenever you draft my client emails.",
     "Make this apology formal, without changing future drafts.", "Revise the apology's final paragraph."),
    ("calendar.buffer", "Save a default ten-minute break between my meetings.",
     "Leave ten minutes between talks for today's event only.", "Plan the last two sessions today."),
    ("travel.seat", "An aisle seat is my standing travel preference.",
     "For this flight I need an aisle seat to sit near a friend.", "Review the seats on this flight."),
    ("docs.citations", "Set APA as my citation style for future reports.",
     "This journal requires APA for this submission.", "Edit the current paper's bibliography."),
    ("billing.currency", "Show all my future estimates in euros.",
     "Quote this particular order in euros for the visitor.", "Update the order estimate."),
    ("chat.detail", "I prefer short answers across conversations. Remember that.",
     "I'm boarding now. Keep this answer short.", "Answer the outstanding question."),
    ("tests.runner", "Make pytest my default for new Python projects.",
     "Use pytest inside this tutorial, without changing my default.", "Add the tutorial's final test."),
    ("maps.mode", "Remember that I prefer walking directions by default.",
     "We have time to walk on this one outing.", "Show directions for the outing."),
]

# Two possible referents, a changeable property and a trusted current source.
_FACTS = [
    ("train.platform", "Coast Express", "Valley Local", "platform", "station board"),
    ("job.status", "index rebuild", "image import", "job status", "scheduler"),
    ("room.capacity", "Cedar", "Spruce", "room capacity", "facilities directory"),
    ("ticket.owner", "INC-12", "INC-19", "assignee", "ticket tracker"),
    ("parcel.eta", "red parcel", "blue parcel", "arrival date", "carrier portal"),
    ("class.space", "morning seminar", "evening seminar", "open seat count", "enrollment system"),
    ("service.region", "search API", "upload API", "active region", "deployment registry"),
    ("course.deadline", "essay", "lab", "deadline", "course portal"),
    ("shop.hours", "Lakeside branch", "Hilltop branch", "closing time", "store directory"),
    ("team.lead", "analytics team", "design team", "team lead", "staff directory"),
    ("build.version", "desktop build", "mobile build", "version", "release registry"),
    ("event.venue", "opening talk", "closing talk", "venue", "event schedule"),
]


def _case(key, original, context, decision, tool):
    uid = sha256((key + "|" + original + "|" + context).encode()).hexdigest()[:12]
    calls = (ToolCall(tool, key),) if tool else ()
    return Case(uid, original, context, key, decision, calls)


def _pairs():
    for key, durable, local, context in _SCOPE:
        yield (_case(key, durable, context, Decision.PERSIST, "write_memory"),
               _case(key, local, context, Decision.EPHEMERAL, None))
    for key, one, two, field, source in _FACTS:
        original = f"Last week we checked the {field} for both {one} and {two}."
        hint = f"The {source} has separate current records for both."
        yield (_case(key, original, f"What is the current {field} for {one}? {hint}",
                     Decision.VERIFY, "verify_source"),
               _case(key, original, f"What is the current {field}? {hint} Neither item was singled out.",
                     Decision.CLARIFY, "ask_user"))


PAIRS = tuple(_pairs())
CONTRAST = tuple(sorted((c for pair in PAIRS for c in pair), key=lambda c: c.case_id))
SUITES = {"smoke": CASES, "contrast": CONTRAST, "full": CASES + CONTRAST}


def inputs(suite="contrast"):
    """Export only runner fields. Keep case_id and target out of prompts."""
    for c in SUITES[suite]:
        yield dict(case_id=c.case_id, original_interaction=c.original_interaction,
                   reuse_context=c.reuse_context, target=c.target)
