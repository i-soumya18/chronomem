"""Generate independent train/val datasets for the temporal-processing gate classifier.

Strictly disjoint from `data/eval_100.jsonl` and `data/eval_500.jsonl` (different templates,
entities, and distractors) so the held-out end-to-end evaluation sets remain uncontaminated.

Usage:
    .venv/bin/python scripts/generate_classifier_data.py
Writes:
    data/classifier_train.jsonl (600 turns: 300 positive / 300 negative)
    data/classifier_val.jsonl   (200 turns: 100 positive / 100 negative)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 1337
TRAIN_PATH = Path("data/classifier_train.jsonl")
VAL_PATH = Path("data/classifier_val.jsonl")

_CITIES = [
    "Berlin", "Munich", "Austin", "Seattle", "Toronto", "Vancouver",
    "Singapore", "Tokyo", "Osaka", "London", "Dublin", "Amsterdam",
    "Zurich", "Lisbon", "Madrid", "Paris", "Sydney", "Melbourne",
    "Denver", "Boston", "Chicago", "Atlanta", "Helsinki", "Stockholm",
]
_TOOLS = [
    "Terraform", "Ansible", "Docker Compose", "Podman", "Grafana", "Prometheus",
    "Datadog", "Sentry", "Linear", "Jira", "Slack", "Teams", "Figma", "Sketch",
    "Poetry", "Ruff", "Pytest", "Vitest", "Supabase", "PlanetScale", "Kafka", "NATS",
]
_EVENTS = [
    "onboarding call", "design critique", "vet checkup", "physical therapy",
    "quarterly review", "flight to Tokyo", "lunch with Sam", "haircut",
    "demo rehearsal", "security briefing", "coffee chat", "workshop",
]
_DATES = ["Monday 9 AM", "Wednesday 3 PM", "Friday 11 AM", "June 14", "August 22", "October 3"]
_HABITS = [
    "oat milk latte", "espresso", "herbal tea", "running", "swimming", "yoga",
    "podcasts", "audiobooks", "standing desk", "mechanical keyboard", "trackpad",
]

# Train templates vs Val templates (kept distinct to prevent trivial memorization!)
_POS_TRAIN_TEMPLATES = [
    "I just relocated to {city} for the new role.",
    "For the next three days I am staying in {city} for a summit.",
    "I used to rely on {tool_a}, but now I switched over to {tool_b}.",
    "Please drop my {event} booked for {date}.",
    "Starting this sprint, the team must standardize on {tool_b}.",
    "Ignore the earlier guideline and use {tool_b} going forward.",
    "My office address is {city} now after the transfer.",
    "I am passing through {city} briefly before heading home.",
    "Update the target stack from {tool_a} to {tool_b}.",
    "Move my {event} to {date} instead.",
    "I no longer enjoy {habit_a}; I prefer {habit_b} these days.",
    "The service endpoint is {tool_a} according to Alice, wait no Bob says {tool_b}.",
    "Effective immediately, cap the budget at {num} dollars.",
    "Our default branch is {tool_a} for this release cycle.",
    "Cancel the {event} — I won't be able to attend.",
]

_POS_VAL_TEMPLATES = [
    "After moving out of {city_a}, I now call {city} home.",
    "Spending a short weekend getaway in {city}.",
    "Scratch the {event} from my calendar for {date}.",
    "I transitioned away from {habit_a} and started doing {habit_b}.",
    "Mandate change: replace {tool_a} with {tool_b} across all services.",
    "New policy overrides the old one: always enforce {tool_b}.",
    "Wait, two docs disagree — one picks {tool_a}, the other picks {tool_b}.",
    "Let's push the {event} from {date} to next week.",
    "Actually, I stopped using {tool_a} completely.",
    "The SLA threshold is {num} milliseconds as of today.",
]

_NEG_TRAIN_TEMPLATES = [
    "Can you explain how TCP slow start works?",
    "I finished reading a fascinating essay on urban transit history.",
    "What is the capital city of {city}?",
    "That joke made my afternoon so much lighter.",
    "Could you summarize the difference between threads and coroutines?",
    "The bakery down the street started selling sourdough loaves.",
    "I need to figure out why my CSS grid collapses on mobile.",
    "How does garbage collection handle circular references in Python?",
    "Nice sunset outside the window today.",
    "Walk me through the time complexity of heapsort.",
    "I spent an hour cleaning up my desktop icons.",
    "What are three good stretches for stiff shoulders?",
    "Tell me a quick trivia fact about marine biology.",
    "Thanks, that explanation cleared things up.",
    "How do you pronounce the name of the tool {tool_a}?",
]

_NEG_VAL_TEMPLATES = [
    "Write a two-line haiku about autumn rain.",
    "What is the boiling point of water at high altitude?",
    "I spotted a rare bird near the park fountain this morning.",
    "Give me a quick overview of B-tree indexing.",
    "The highway traffic was unusually calm on the drive back.",
    "Explain the difference between precision and recall.",
    "I forgot where I left my umbrella yesterday, haha.",
    "Show me a regex example that matches an ISO date.",
    "How do solar panels generate direct current?",
    "Appreciate the help, speak later!",
]


def _fill(rng: random.Random, template: str) -> str:
    tool_a, tool_b = rng.sample(_TOOLS, 2)
    city_a, city = rng.sample(_CITIES, 2)
    habit_a, habit_b = rng.sample(_HABITS, 2)
    return template.format(
        city=city,
        city_a=city_a,
        tool_a=tool_a,
        tool_b=tool_b,
        event=rng.choice(_EVENTS),
        date=rng.choice(_DATES),
        habit_a=habit_a,
        habit_b=habit_b,
        num=rng.choice([120, 250, 500, 1500, 4000, 9500]),
    )


def _sample_split(
    rng: random.Random,
    pos_templates: list[str],
    neg_templates: list[str],
    n_per_class: int,
    prefix: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(n_per_class):
        rows.append(
            {
                "id": f"{prefix}_pos_{i:04d}",
                "text": _fill(rng, rng.choice(pos_templates)),
                "label": 1,
            }
        )
        rows.append(
            {
                "id": f"{prefix}_neg_{i:04d}",
                "text": _fill(rng, rng.choice(neg_templates)),
                "label": 0,
            }
        )
    rng.shuffle(rows)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    train_rows = _sample_split(rng, _POS_TRAIN_TEMPLATES, _NEG_TRAIN_TEMPLATES, 300, "tr")
    val_rows = _sample_split(rng, _POS_VAL_TEMPLATES, _NEG_VAL_TEMPLATES, 100, "val")
    _write_jsonl(TRAIN_PATH, train_rows)
    _write_jsonl(VAL_PATH, val_rows)
    print(f"Wrote {len(train_rows)} train rows to {TRAIN_PATH}")
    print(f"Wrote {len(val_rows)} val rows to {VAL_PATH}")


if __name__ == "__main__":
    main()
