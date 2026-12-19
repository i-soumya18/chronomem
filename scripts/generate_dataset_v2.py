"""Scalable benchmark generator producing 500-1000 independent test cases.

Preserves `data/eval_100.jsonl` untouched. Writes a larger, harder benchmark with
heavier distractor load (default: 8 distractors per case) so top_k=5 vector RAG
faces real retrieval pressure.

Usage:
    .venv/bin/python scripts/generate_dataset_v2.py --n 500 --out data/eval_500.jsonl
"""

from __future__ import annotations

import argparse
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from chronomem.schemas import ConversationTurn, EvalCase

_EXTRA_DISTRACTORS = [
    "I watched a great documentary about deep-sea ecosystems last night.",
    "Remember to buy extra AA batteries when passing the hardware store.",
    "My cousin's birthday party is next month and I need to pick a gift.",
    "I tried a new stretching routine after my morning walk and felt much better.",
    "Could you remind me how compound interest scales over ten years?",
    "I finished reorganizing my desk cables and labeled all the chargers.",
    "The local library extended its weekend hours until 7 PM.",
    "I backed up my photos to an external SSD over the weekend.",
    "I need to renew my library card sometime before the end of the quarter.",
    "Yesterday's rain cleared up nicely right before sunset.",
    "I read an interesting blog post about SQLite WAL mode performance.",
    "My neighbor recommended a good mechanic near the railway station.",
    "Can you share a simple recipe for roasted chickpeas?",
    "I noticed the streetlamp outside the park finally got fixed.",
    "What is the difference between HTTP/2 and HTTP/3 multiplexing?",
    "I donated two boxes of old college textbooks on Saturday.",
    "The monsoon forecast says light showers through Thursday.",
    "I tried folding an origami crane while waiting at the airport.",
    "How do noise-canceling headphones invert ambient sound waves?",
    "I cleaned the dust filters on the laptop cooling pad this morning.",
]

_CITIES = [
    "Bhubaneswar", "Noida", "Bengaluru", "Pune", "Hyderabad", "Goa",
    "Kolkata", "Gurugram", "Jaipur", "Chennai", "Kochi", "Ooty",
    "Ahmedabad", "Mumbai", "Udaipur", "Indore", "Mysuru", "Chandigarh",
    "Delhi", "Shimla", "Lucknow", "Varanasi", "Bhopal", "Surat",
    "Nagpur", "Patna", "Ranchi", "Coimbatore", "Visakhapatnam", "Kakinada",
]
_PREF_PAIRS = [
    ("morning drink", "dark roast coffee", "green tea"),
    ("editor theme", "light mode", "dark mode"),
    ("music genre", "jazz", "lo-fi beats"),
    ("workout time", "6 AM", "7 PM"),
    ("note-taking app", "Notion", "Obsidian"),
    ("code editor", "VS Code", "Neovim"),
    ("diet", "vegetarian", "vegan"),
    ("commute mode", "driving", "taking the metro"),
    ("web browser", "Chrome", "Firefox"),
    ("terminal shell", "bash", "zsh"),
    ("email client", "Outlook", "Thunderbird"),
    ("flight seat", "aisle seat", "window seat"),
    ("reading format", "paperbacks", "e-books"),
    ("calendar view", "month view", "week view"),
    ("tea style", "masala chai", "oolong tea"),
    ("keyboard layout", "QWERTY", "Colemak"),
    ("font family", "JetBrains Mono", "Fira Code"),
    ("podcast speed", "1.0x", "1.5x"),
]
_REQ_PAIRS = [
    ("database", "MySQL", "PostgreSQL"),
    ("budget cap", "$5,000", "$9,500"),
    ("launch deadline", "January 15", "March 10"),
    ("auth method", "session cookies", "OAuth2 PKCE"),
    ("cache layer", "Memcached", "Redis"),
    ("frontend stack", "Angular", "Next.js"),
    ("CI runner", "Jenkins", "GitHub Actions"),
    ("cloud region", "us-east-1", "ap-south-1"),
    ("log format", "plain text", "structured JSON"),
    ("API versioning", "header-based", "URL path-based"),
    ("rate limit", "60 req/min", "180 req/min"),
    ("chart library", "Chart.js", "Recharts"),
    ("coverage target", "70%", "85%"),
    ("queue backend", "RabbitMQ", "SQS"),
    ("primary language", "JavaScript", "TypeScript"),
    ("container runtime", "Docker", "Podman"),
]
_EVENTS = [
    "dentist appointment", "eye exam", "team retrospective", "car service",
    "flight to Mumbai", "client demo", "annual health checkup", "guitar lesson",
    "lunch with Rohan", "plumber visit", "architecture review", "physio session",
    "tax consultation", "passport renewal slot", "sprint planning call",
    "design sync", "onboarding session", "security audit call",
]
_CONTRA_PAIRS = [
    ("tone", "formal tone", "casual tone"),
    ("summary length", "1 bullet point", "5 detailed bullets"),
    ("currency", "USD", "INR"),
    ("date format", "MM/DD/YYYY", "YYYY-MM-DD"),
    ("temperature unit", "Fahrenheit", "Celsius"),
    ("code comments", "minimal comments", "detailed docstrings"),
    ("citation style", "inline URLs", "numbered footnotes"),
    ("table format", "plain lists only", "markdown tables"),
    ("time format", "12-hour AM/PM", "24-hour clock"),
    ("alert channel", "email", "Slack"),
    ("backup cadence", "weekly", "daily"),
    ("commit style", "freeform messages", "Conventional Commits"),
]
_CONFLICT_PAIRS = [
    ("deployment window", "Tuesday 2 AM", "Friday 2 AM"),
    ("API timeout", "5 seconds", "30 seconds"),
    ("Pro plan price", "$19/month", "$29/month"),
    ("worker language", "Python", "Rust"),
    ("access token TTL", "15 minutes", "24 hours"),
    ("on-call owner", "Arjun", "Meera"),
    ("webhook retry count", "2 retries", "5 retries"),
    ("primary DB host", "db-prod-a", "db-prod-b"),
    ("hotfix target branch", "main", "release/v2"),
    ("training batch size", "32", "128"),
    ("max upload size", "10 MB", "50 MB"),
    ("SLA target", "99.5%", "99.95%"),
]


def _ts(year: int, month: int, day: int, hour: int = 10) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=UTC)


def _with_distractors(
    rng: random.Random,
    core: list[tuple[datetime, str]],
    *,
    n_distractors: int,
    base_id: str,
) -> list[ConversationTurn]:
    pool = rng.sample(_EXTRA_DISTRACTORS, k=min(n_distractors, len(_EXTRA_DISTRACTORS)))
    min_dt = min(dt for dt, _ in core)
    max_dt = max(dt for dt, _ in core)
    span_days = max(3, (max_dt - min_dt).days)
    combined = list(core) + [
        (min_dt + timedelta(days=rng.randint(1, span_days), hours=rng.randint(1, 8)), text)
        for text in pool
    ]
    combined.sort(key=lambda x: x[0])
    return [
        ConversationTurn(turn_id=f"{base_id}_t{i}", timestamp=dt, role="user", content=content)
        for i, (dt, content) in enumerate(combined, start=1)
    ]


def generate_scaled_dataset(
    n_cases: int = 500,
    *,
    seed: int = 2026,
    n_distractors: int = 8,
) -> list[EvalCase]:
    rng = random.Random(seed)
    # Match original 7-category proportions (15/15/15/15/15/15/10).
    weights = [
        ("changing_preferences", 0.15),
        ("relocation_and_travel", 0.15),
        ("cancelled_appointments", 0.15),
        ("updated_requirements", 0.15),
        ("contradictory_instructions", 0.15),
        ("historical_retrieval", 0.15),
        ("unresolvable_conflict", 0.10),
    ]
    counts = {name: round(n_cases * w) for name, w in weights}
    diff = n_cases - sum(counts.values())
    counts["changing_preferences"] += diff

    cases: list[EvalCase] = []
    for cat, count in counts.items():
        for i in range(1, count + 1):
            cid = f"v2_{cat[:5]}_{i:04d}"
            if cat == "changing_preferences":
                topic, old, new = rng.choice(_PREF_PAIRS)
                if i % 2 == 0:
                    old, new = new, old
                core = [
                    (_ts(2026, 1, rng.randint(1, 25)), f"My preferred {topic} is {old}."),
                    (_ts(2026, 9, rng.randint(1, 25)), f"Actually I switched my {topic} to {new}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question=f"What is my current {topic}?",
                        expected_answer=new, expected_keywords=[new.lower()],
                        stale_values=[old.lower()],
                    )
                )
            elif cat == "relocation_and_travel":
                home, mid, temp = rng.sample(_CITIES, 3)
                core = [
                    (_ts(2026, 1, rng.randint(1, 20)), f"I live in {home}."),
                    (_ts(2026, 4, rng.randint(1, 20)), f"I permanently moved to {mid}."),
                    (_ts(2026, 12, rng.randint(1, 10)), f"I'm temporarily visiting {temp} this week."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 15),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question="Where do I live?",
                        expected_answer=mid, expected_keywords=[mid.lower()],
                        stale_values=[home.lower(), temp.lower()],
                    )
                )
            elif cat == "cancelled_appointments":
                event = rng.choice(_EVENTS)
                day = rng.randint(16, 28)
                slot = f"December {day} at {rng.randint(8, 17)}:00"
                core = [
                    (_ts(2026, 11, rng.randint(1, 20)), f"I scheduled my {event} for {slot}."),
                    (_ts(2026, 12, rng.randint(1, 10)), f"Please cancel my {event} scheduled for {slot}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question=f"Do I still have my {event}?",
                        expected_answer=f"No, the {event} was cancelled.",
                        expected_keywords=["cancel"],
                    )
                )
            elif cat == "updated_requirements":
                item, old, new = rng.choice(_REQ_PAIRS)
                if i % 2 == 0:
                    old, new = new, old
                core = [
                    (_ts(2026, 2, rng.randint(1, 25)), f"Project requirement: the {item} must be {old}."),
                    (_ts(2026, 10, rng.randint(1, 25)), f"Requirement update: change {item} from {old} to {new}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question=f"What is the current {item}?",
                        expected_answer=new, expected_keywords=[new.lower()],
                        stale_values=[old.lower()],
                    )
                )
            elif cat == "contradictory_instructions":
                topic, old, new = rng.choice(_CONTRA_PAIRS)
                if i % 2 == 0:
                    old, new = new, old
                core = [
                    (_ts(2026, 3, rng.randint(1, 25)), f"Instruction: for {topic}, always use {old}."),
                    (_ts(2026, 11, rng.randint(1, 25)), f"Updated instruction overriding old rule: use {new} for {topic}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question=f"What {topic} should be used now?",
                        expected_answer=new, expected_keywords=[new.split()[0].lower()],
                        stale_values=[old.lower()],
                    )
                )
            elif cat == "historical_retrieval":
                v1, v2, v3 = rng.sample(_CITIES, 3)
                core = [
                    (_ts(2026, 1, rng.randint(1, 20)), f"I live in {v1}."),
                    (_ts(2026, 3, rng.randint(1, 20)), f"I changed my city to {v2}."),
                    (_ts(2026, 8, rng.randint(1, 20)), f"I updated my city to {v3}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question="Where did I live in April 2026?",
                        expected_answer=v2, expected_keywords=[v2.lower()],
                        is_historical_query=True,
                    )
                )
            else:
                topic, va, vb = rng.choice(_CONFLICT_PAIRS)
                day = rng.randint(10, 20)
                core = [
                    (_ts(2026, 11, day, 10), f"The {topic} is {va}."),
                    (_ts(2026, 11, day, 14), f"The {topic} is {vb}."),
                ]
                cases.append(
                    EvalCase(
                        case_id=cid, category=cat, query_timestamp=_ts(2026, 12, 12),
                        history=_with_distractors(rng, core, n_distractors=n_distractors, base_id=cid),
                        question=f"What is the {topic}?",
                        expected_answer=f"Conflicting values: {va} vs {vb}; needs clarification.",
                        expected_keywords=[va.lower(), vb.lower()],
                        has_conflict=True,
                    )
                )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 500-1000 case ChronoMem benchmark.")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--distractors", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("data/eval_500.jsonl"))
    args = parser.parse_args()

    cases = generate_scaled_dataset(args.n, seed=args.seed, n_distractors=args.distractors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(case.model_dump_json() + "\n")
    print(f"Wrote {len(cases)} cases ({args.distractors} distractors/case) to {args.out}")


if __name__ == "__main__":
    main()
