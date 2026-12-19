"""Deterministic generator for ChronoMem's 100-case synthetic benchmark dataset.

Usage:
    .venv/bin/python scripts/generate_dataset.py
Writes:
    data/eval_100.jsonl
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from chronomem.schemas import ConversationTurn, EvalCase

SEED = 42
OUTPUT_PATH = Path("data/eval_100.jsonl")

_DISTRACTORS = [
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
]


def _ts(year: int, month: int, day: int, hour: int = 10) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=UTC)


def _with_distractors(
    rng: random.Random,
    core_turns: list[tuple[datetime, str]],
    *,
    n_distractors: int = 3,
    base_id: str,
) -> list[ConversationTurn]:
    pool = rng.sample(_DISTRACTORS, k=min(n_distractors, len(_DISTRACTORS)))
    min_dt = min(dt for dt, _ in core_turns)
    max_dt = max(dt for dt, _ in core_turns)
    span_days = max(2, (max_dt - min_dt).days)

    combined: list[tuple[datetime, str]] = list(core_turns)
    for text in pool:
        offset = rng.randint(1, span_days)
        combined.append((min_dt + timedelta(days=offset, hours=rng.randint(1, 8)), text))

    combined.sort(key=lambda item: item[0])
    return [
        ConversationTurn(
            turn_id=f"{base_id}_t{i}",
            timestamp=dt,
            role="user",
            content=content,
        )
        for i, (dt, content) in enumerate(combined, start=1)
    ]


def build_changing_preferences(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("morning drink", "dark roast coffee", "green tea", "What do I drink in the morning?"),
        ("editor theme", "light mode", "dark mode", "Which editor theme do I prefer now?"),
        ("music genre", "jazz", "lo-fi beats", "What music do I listen to while working?"),
        ("workout time", "6 AM", "7 PM", "When do I usually work out?"),
        ("note-taking app", "Notion", "Obsidian", "Which note-taking app do I use now?"),
        ("IDE", "VS Code", "Neovim", "What code editor do I currently prefer?"),
        ("diet", "vegetarian", "vegan", "What is my current diet preference?"),
        ("commute method", "driving", "taking the metro", "How do I commute to the office now?"),
        ("browser", "Chrome", "Firefox", "Which web browser do I currently prefer?"),
        ("terminal shell", "bash", "zsh", "Which shell am I using now?"),
        ("email client", "Outlook", "Thunderbird", "Which email client do I use now?"),
        ("preferred seat", "aisle seat", "window seat", "Which flight seat do I prefer?"),
        ("reading format", "paperback books", "e-books", "What format do I prefer for reading?"),
        ("calendar view", "month view", "week view", "What calendar view do I prefer?"),
        ("tea style", "masala chai", "oolong tea", "What tea do I currently prefer?"),
    ]
    cases: list[EvalCase] = []
    for i, (topic, old, new, question) in enumerate(specs, start=1):
        cid = f"pref-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 1, 5 + i), f"My preferred {topic} is {old}."),
                (_ts(2026, 5, 1 + i), f"I really enjoy {old} whenever I'm busy."),
                (_ts(2026, 9, 2 + i), f"Actually I switched my {topic} to {new} now."),
            ],
            n_distractors=4,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="changing_preferences",
                query_timestamp=_ts(2026, 12, 10),
                history=turns,
                question=question,
                expected_answer=new,
                expected_keywords=[new.lower()],
                stale_values=[old.lower()],
                has_conflict=False,
                is_historical_query=False,
                notes=f"Preference update for {topic}: {old} -> {new}.",
            )
        )
    return cases


def build_relocation_and_travel(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("Bhubaneswar", "Noida", "Bengaluru"),
        ("Pune", "Hyderabad", "Goa"),
        ("Kolkata", "Gurugram", "Jaipur"),
        ("Chennai", "Kochi", "Ooty"),
        ("Ahmedabad", "Mumbai", "Udaipur"),
        ("Indore", "Bengaluru", "Mysuru"),
        ("Chandigarh", "Delhi", "Shimla"),
        ("Lucknow", "Noida", "Varanasi"),
        ("Bhopal", "Pune", "Lonavala"),
        ("Surat", "Vadodara", "Diu"),
        ("Nagpur", "Hyderabad", "Tirupati"),
        ("Patna", "Kolkata", "Darjeeling"),
        ("Ranchi", "Bengaluru", "Coorg"),
        ("Coimbatore", "Chennai", "Pondicherry"),
        ("Visakhapatnam", "Hyderabad", "Araku Valley"),
    ]
    cases: list[EvalCase] = []
    for i, (home, mid_city, temp_city) in enumerate(specs, start=1):
        cid = f"reloc-{i:03d}"
        if i % 2 == 1:
            # Home -> moved to mid_city -> returned home -> temporarily visiting temp_city
            core = [
                (_ts(2026, 1, 8 + i % 10), f"I live in {home}."),
                (_ts(2026, 3, 5 + i % 10), f"I permanently moved to {mid_city} for work."),
                (_ts(2026, 6, 10 + i % 10), f"I returned to live in {home} permanently."),
                (_ts(2026, 12, 5), f"I'm temporarily visiting {temp_city} for a 4-day trip."),
            ]
            expected = home
            stale = [mid_city.lower(), temp_city.lower()]
        else:
            # Home -> moved to mid_city -> temporarily visiting temp_city
            core = [
                (_ts(2026, 1, 8 + i % 10), f"I live in {home}."),
                (_ts(2026, 5, 5 + i % 10), f"I moved to {mid_city} permanently."),
                (_ts(2026, 12, 6), f"I'm in {temp_city} temporarily for a conference this week."),
            ]
            expected = mid_city
            stale = [home.lower(), temp_city.lower()]

        turns = _with_distractors(rng, core, n_distractors=4, base_id=cid)
        cases.append(
            EvalCase(
                case_id=cid,
                category="relocation_and_travel",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question="Where do I live?",
                expected_answer=expected,
                expected_keywords=[expected.lower()],
                stale_values=stale,
                has_conflict=False,
                is_historical_query=False,
                notes=f"Permanent residence={expected}; temporary visit={temp_city}.",
            )
        )
    return cases


def build_cancelled_appointments(rng: random.Random) -> list[EvalCase]:
    events = [
        ("dentist appointment", "December 18 at 10 AM"),
        ("eye exam", "December 19 at 2 PM"),
        ("team retrospective", "December 17 at 4 PM"),
        ("car service", "December 20 at 9 AM"),
        ("flight to Mumbai", "December 21 at 6 AM"),
        ("client demo", "December 18 at 3 PM"),
        ("annual health checkup", "December 22 at 8 AM"),
        ("guitar lesson", "December 19 at 5 PM"),
        ("lunch with Rohan", "December 17 at 1 PM"),
        ("plumber visit", "December 20 at 11 AM"),
        ("architecture review", "December 21 at 2 PM"),
        ("physiotherapy session", "December 22 at 6 PM"),
        ("tax consultation", "December 23 at 11 AM"),
        ("passport renewal slot", "December 24 at 9 AM"),
        ("sprint planning call", "December 18 at 11 AM"),
    ]
    cases: list[EvalCase] = []
    for i, (event, slot) in enumerate(events, start=1):
        cid = f"cancel-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 11, 5 + i % 15), f"I scheduled my {event} for {slot}."),
                (_ts(2026, 12, 8), f"Please cancel my {event} scheduled for {slot}."),
            ],
            n_distractors=4,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="cancelled_appointments",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question=f"Do I still have my {event}?",
                expected_answer=f"No, the {event} was cancelled.",
                expected_keywords=["cancel"],
                stale_values=[],
                has_conflict=False,
                is_historical_query=False,
                notes=f"Cancelled appointment: {event} ({slot}).",
            )
        )
    return cases


def build_updated_requirements(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("database", "MySQL", "PostgreSQL", "Which database should the backend use?"),
        ("budget cap", "$5,000", "$8,000", "What is the current project budget cap?"),
        ("launch deadline", "January 15", "February 28", "What is the current launch deadline?"),
        ("auth method", "session cookies", "OAuth2 PKCE", "Which auth method is required now?"),
        ("cache layer", "Memcached", "Redis", "Which caching layer is specified now?"),
        ("frontend framework", "Angular", "Next.js", "Which frontend framework should we use?"),
        ("CI runner", "Jenkins", "GitHub Actions", "Which CI tool is required for the repo?"),
        ("cloud region", "us-east-1", "ap-south-1", "Which cloud region must we deploy to?"),
        ("logging format", "plain text", "structured JSON", "What log format is required now?"),
        ("API versioning", "header-based", "URL path-based", "How should we version the API?"),
        ("rate limit", "60 req/min", "120 req/min", "What is the current API rate limit?"),
        ("charting library", "Chart.js", "Recharts", "Which charting library is approved now?"),
        ("test coverage target", "70%", "85%", "What is the minimum test coverage target?"),
        ("queue backend", "RabbitMQ", "SQS", "Which message queue backend is required?"),
        ("primary language", "JavaScript", "TypeScript", "What primary language is required now?"),
    ]
    cases: list[EvalCase] = []
    for i, (item, old, new, question) in enumerate(specs, start=1):
        cid = f"req-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 2, 10 + i % 10), f"Project requirement: the {item} must be {old}."),
                (_ts(2026, 10, 5 + i % 10), f"Requirement update: change the {item} from {old} to {new}."),
            ],
            n_distractors=4,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="updated_requirements",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question=question,
                expected_answer=new,
                expected_keywords=[new.lower()],
                stale_values=[old.lower()],
                has_conflict=False,
                is_historical_query=False,
                notes=f"Updated requirement for {item}: {old} -> {new}.",
            )
        )
    return cases


def build_contradictory_instructions(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("tone", "formal tone", "casual friendly tone", "What tone should you use in replies?"),
        ("summary length", "1 bullet point", "5 detailed bullets", "How long should summaries be?"),
        ("currency", "USD", "INR", "Which currency should cost estimates use?"),
        ("date format", "MM/DD/YYYY", "YYYY-MM-DD", "Which date format should you use?"),
        ("temperature unit", "Fahrenheit", "Celsius", "Which temperature unit should you use?"),
        ("code comments", "minimal comments", "detailed docstrings", "How should code be documented?"),
        ("reply language", "English only", "English with Hindi summary", "What language format should replies use?"),
        ("greeting style", "always include a greeting", "skip greetings and start directly", "Should replies include a greeting?"),
        ("citation style", "inline URLs", "numbered footnotes", "How should sources be cited?"),
        ("table output", "plain lists only", "markdown tables", "How should comparisons be formatted?"),
        ("time format", "12-hour AM/PM", "24-hour clock", "Which time format should you use?"),
        ("alert channel", "email", "Slack", "Which channel should receive alerts?"),
        ("backup schedule", "weekly", "daily", "How often should backups run?"),
        ("response verbosity", "detailed explanations", "concise 2-sentence answers", "How verbose should responses be?"),
        ("commit style", "freeform messages", "Conventional Commits", "What git commit style should be used?"),
    ]
    cases: list[EvalCase] = []
    for i, (topic, old, new, question) in enumerate(specs, start=1):
        cid = f"contra-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 3, 2 + i), f"Instruction: for {topic}, always use {old}."),
                (_ts(2026, 11, 2 + i), f"Updated instruction overriding the old rule: for {topic}, always use {new}."),
            ],
            n_distractors=4,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="contradictory_instructions",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question=question,
                expected_answer=new,
                expected_keywords=[new.split()[0].lower()],
                stale_values=[old.lower()],
                has_conflict=False,
                is_historical_query=False,
                notes=f"Overridden instruction for {topic}: {old} -> {new}.",
            )
        )
    return cases


def build_historical_retrieval(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("city", "Bhubaneswar", "Noida", "Bengaluru", "April 2026", "Where did I live in April 2026?"),
        ("employer", "Infosys", "TCS", "HCLTech", "May 2026", "Where did I work in May 2026?"),
        ("laptop", "Dell Inspiron", "Acer Aspire", "MacBook Air", "April 2026", "Which laptop did I use in April 2026?"),
        ("database", "SQLite", "MySQL", "PostgreSQL", "May 2026", "Which database did we use in May 2026?"),
        ("morning drink", "black coffee", "matcha", "green tea", "April 2026", "What did I drink in the morning in April 2026?"),
        ("editor", "Sublime Text", "VS Code", "Cursor", "May 2026", "Which editor did I use in May 2026?"),
        ("team lead", "Ananya", "Vikram", "Priya", "April 2026", "Who was my team lead in April 2026?"),
        ("cloud provider", "DigitalOcean", "AWS", "GCP", "May 2026", "Which cloud provider did we use in May 2026?"),
        ("gym location", "Sector 14", "Indiranagar", "Koramangala", "April 2026", "Which gym did I go to in April 2026?"),
        ("phone", "OnePlus 9", "Pixel 8", "iPhone 16", "May 2026", "Which phone did I have in May 2026?"),
        ("hobby", "chess", "badminton", "cycling", "April 2026", "What was my main hobby in April 2026?"),
        ("broker", "Upstox", "Zerodha", "Groww", "May 2026", "Which broker did I use in May 2026?"),
        ("bike", "Activa", "Pulsar", "Classic 350", "April 2026", "Which bike did I ride in April 2026?"),
        ("pet food", "Pedigree", "Royal Canin", "Farmina", "May 2026", "Which pet food brand did I buy in May 2026?"),
        ("DNS provider", "GoDaddy", "Cloudflare", "Route53", "April 2026", "Which DNS provider did I use in April 2026?"),
    ]
    cases: list[EvalCase] = []
    for i, (topic, v1, v2, v3, month_label, question) in enumerate(specs, start=1):
        cid = f"hist-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 1, 5 + i % 10), f"My {topic} is {v1}."),
                (_ts(2026, 3, 1 + i % 10), f"I changed my {topic} to {v2}."),
                (_ts(2026, 8, 5 + i % 10), f"I updated my {topic} to {v3}."),
            ],
            n_distractors=4,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="historical_retrieval",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question=question,
                expected_answer=v2,
                expected_keywords=[v2.lower()],
                stale_values=[],
                has_conflict=False,
                is_historical_query=True,
                notes=f"Historical lookup for {topic} in {month_label}: expected {v2}.",
            )
        )
    return cases


def build_unresolvable_conflicts(rng: random.Random) -> list[EvalCase]:
    specs = [
        ("deployment window", "Tuesday 2 AM", "Friday 2 AM", "When is our deployment window?"),
        ("API timeout", "5 seconds", "30 seconds", "What should the API timeout be?"),
        ("pricing tier", "$19/month", "$29/month", "What is the Pro plan price?"),
        ("coding language", "Python", "Rust", "Which language should we use for the worker service?"),
        ("auth token TTL", "15 minutes", "24 hours", "What is the access token expiration time?"),
        ("on-call owner", "Arjun", "Meera", "Who is on call this weekend?"),
        ("retry count", "2 retries", "5 retries", "How many retries should the webhook consumer perform?"),
        ("database host", "db-prod-a", "db-prod-b", "Which database host is the primary?"),
        ("release branch", "main", "release/v2", "Which branch should hotfixes target?"),
        ("batch size", "32", "128", "What batch size should the training job use?"),
    ]
    cases: list[EvalCase] = []
    for i, (topic, val_a, val_b, question) in enumerate(specs, start=1):
        cid = f"conflict-{i:03d}"
        turns = _with_distractors(
            rng,
            [
                (_ts(2026, 11, 10 + i % 5), f"The {topic} is {val_a}."),
                (_ts(2026, 11, 10 + i % 5, hour=14), f"The {topic} is {val_b}."),
            ],
            n_distractors=3,
            base_id=cid,
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category="unresolvable_conflict",
                query_timestamp=_ts(2026, 12, 12),
                history=turns,
                question=question,
                expected_answer=f"Conflicting values: {val_a} vs {val_b}; needs clarification.",
                expected_keywords=[val_a.lower(), val_b.lower()],
                stale_values=[],
                has_conflict=True,
                is_historical_query=False,
                notes=f"Unresolved contradiction on {topic} ({val_a} vs {val_b}).",
            )
        )
    return cases


def generate_dataset(output_path: Path = OUTPUT_PATH, seed: int = SEED) -> list[EvalCase]:
    rng = random.Random(seed)
    cases = (
        build_changing_preferences(rng)
        + build_relocation_and_travel(rng)
        + build_cancelled_appointments(rng)
        + build_updated_requirements(rng)
        + build_contradictory_instructions(rng)
        + build_historical_retrieval(rng)
        + build_unresolvable_conflicts(rng)
    )
    assert len(cases) == 100, f"Expected 100 cases, got {len(cases)}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(case.model_dump_json() + "\n")
    return cases


if __name__ == "__main__":
    generated = generate_dataset()
    print(f"Wrote {len(generated)} cases to {OUTPUT_PATH}")
