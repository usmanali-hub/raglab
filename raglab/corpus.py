"""Labelled synthetic failure cases.

Each case is an isolated mini-corpus: one gold document set plus
distractors, one query, and the expected answer substring (``None`` for
unanswerable queries, where abstaining is correct).  Isolation is
deliberate: it attributes a failure to one mechanism instead of to corpus
noise.  It also means the numbers compare fixes under controlled
conditions; they are not an estimate of production accuracy.

Every mode mixes three kinds of case: hard cases the baseline should fail
and the targeted fix should pass, easy cases the baseline already passes,
and limit cases the fix still fails (missing synonym, implicit negation,
unit conversion, and so on).  The limit cases are kept in the score.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline import Document

MODES = (
    "chunk_boundary",
    "synonym_paraphrase",
    "stale_duplicate",
    "distractor_similar",
    "negation",
    "multi_hop",
    "unanswerable",
    "numeric",
)


@dataclass(frozen=True)
class Case:
    case_id: str
    mode: str
    variant: str  # "hard" | "easy" | "fix_limit"
    documents: tuple[Document, ...]
    query: str
    gold_doc_ids: tuple[str, ...] = ()
    expected: str | None = None  # substring of a correct answer
    evidence: str | None = None  # phrase a retrieved chunk must contain


def _docs(*specs: tuple[str, str]) -> tuple[Document, ...]:
    return tuple(Document(doc_id, text) for doc_id, text in specs)


def _generic_distractors(prefix: str, a: str, b: str) -> tuple[Document, ...]:
    return _docs(
        (f"{prefix}-d1",
         f"General information about {a} and {b} is listed in the office handbook."),
        (f"{prefix}-d2",
         f"Visitors often ask about {a} during morning meetings at the reception desk."),
        (f"{prefix}-d3",
         f"{a.capitalize()} schedules and {b} notices are posted near the main entrance."),
    )


# ----------------------------------------------------------------------
# 1. Chunk boundary split
# ----------------------------------------------------------------------
def _chunk_boundary_cases() -> list[Case]:
    projects = [
        ("Falcon", "7429", "Friday"), ("Harbor", "3815", "Monday"),
        ("Summit", "9024", "Tuesday"), ("Willow", "5176", "Wednesday"),
        ("Cedar", "6640", "Thursday"), ("Orbit", "2281", "Friday"),
        ("Meadow", "8457", "Monday"), ("Quartz", "1193", "Tuesday"),
    ]
    prefix = ("This handbook section describes general office procedures "
              "for all new staff members.")  # 12 words: evidence crosses 16
    cases: list[Case] = []
    for i, (project, code, day) in enumerate(projects):
        gold = Document(
            "gold",
            f"{prefix} The access code for Project {project} is {code} "
            f"and expires on {day}. Please keep this information safe and "
            "do not share it with anyone outside the team.",
        )
        distractors = _docs(
            ("d1", f"Project {project} meetings happen every week in the main hall."),
            ("d2", f"The Project {project} budget review is scheduled for next month."),
            ("d3", f"Project {project} team members share weekly progress notes online."),
            ("d4", f"A Project {project} timeline poster hangs beside the office door."),
        )
        cases.append(Case(
            f"boundary-hard-{i}", "chunk_boundary", "hard",
            (gold,) + distractors,
            f"What is the access code for Project {project}?",
            gold_doc_ids=("gold",), expected=code,
            evidence=f"access code for Project {project} is {code}",
        ))
    # Fix limit: the evidence sentence is longer than one chunk, so even
    # overlapping windows never contain it whole.
    for i, (project, code, day) in enumerate(projects[:2]):
        gold = Document(
            "gold",
            f"{prefix} The access code for Project {project} must be entered "
            f"before the security gate closes on {day} and the code value "
            f"is {code}.",
        )
        distractors = _docs(
            ("d1", f"Project {project} meetings happen every week in the main hall."),
            ("d2", f"The Project {project} budget review is scheduled for next month."),
            ("d3", f"Project {project} team members share weekly progress notes online."),
        )
        cases.append(Case(
            f"boundary-limit-{i}", "chunk_boundary", "fix_limit",
            (gold,) + distractors,
            f"What is the access code for Project {project}?",
            gold_doc_ids=("gold",), expected=code,
            evidence=(
                f"access code for Project {project} must be entered before "
                f"the security gate closes on {day} and the code value "
                f"is {code}"
            ),
        ))
    # Easy: evidence fits inside the first chunk.
    for i, (project, code, day) in enumerate(projects[2:4]):
        gold = Document(
            "gold",
            f"Staff notice. The access code for Project {project} is {code} "
            f"and expires on {day}.",
        )
        distractors = _docs(
            ("d1", f"Project {project} meetings happen every week in the main hall."),
            ("d2", f"The Project {project} budget review is scheduled for next month."),
        )
        cases.append(Case(
            f"boundary-easy-{i}", "chunk_boundary", "easy",
            (gold,) + distractors,
            f"What is the access code for Project {project}?",
            gold_doc_ids=("gold",), expected=code,
            evidence=f"access code for Project {project} is {code}",
        ))
    return cases


# ----------------------------------------------------------------------
# 2. Synonym / paraphrase miss
# ----------------------------------------------------------------------
def _synonym_cases() -> list[Case]:
    hard = [
        ("How much does it cost to fix a car?",
         "Automobile repair price is 300 dollars at the central workshop.",
         "300", "car", "cost"),
        ("Where can I buy a cheap house?",
         "Purchase an inexpensive home through the Riverside agency office.",
         "Riverside", "house", "buy"),
        ("Which doctor can see a sick child fast?",
         "Physician Patel offers rapid appointments for every kid at North Clinic.",
         "Patel", "doctor", "child"),
        ("When does the big job start?",
         "The large employment programme will begin on Monday at the warehouse.",
         "Monday", "job", "start"),
        ("What is the price to repair a bike?",
         "Bicycle fix cost is 45 dollars including parts and labour.",
         "45", "bike", "price"),
        ("Where is the big photo of the house?",
         "The large picture of the home hangs in the gallery lobby.",
         "gallery", "photo", "house"),
        ("Who can help a child find a job?",
         "Mentors assist each kid seeking employment at the youth centre.",
         "youth centre", "child", "job"),
        ("When will the fast car race end?",
         "The quick automobile race will finish at noon on Sunday.",
         "noon", "car", "race"),
    ]
    cases: list[Case] = []
    for i, (query, gold_text, expected, a, b) in enumerate(hard):
        cases.append(Case(
            f"synonym-hard-{i}", "synonym_paraphrase", "hard",
            (Document("gold", gold_text),) + _generic_distractors("s", a, b),
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    # Fix limit: synonym pairs missing from the table (sofa/couch,
    # lawyer/attorney, wedding/marriage).
    limits = [
        ("Where is the sofa for watching a movie?",
         "The couch for film nights sits in the basement lounge.",
         "basement", "sofa", "movie"),
        ("Which lawyer handles wedding contracts?",
         "Attorney Brooks handles marriage contracts at low fixed fees.",
         "Brooks", "lawyer", "wedding"),
    ]
    for i, (query, gold_text, expected, a, b) in enumerate(limits):
        cases.append(Case(
            f"synonym-limit-{i}", "synonym_paraphrase", "fix_limit",
            (Document("gold", gold_text),) + _generic_distractors("s", a, b),
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    easy = [
        ("What is the car repair price?",
         "The car repair price is 300 dollars at the central workshop.",
         "300", "car", "repair"),
        ("Where is the child clinic?",
         "The child clinic is on Maple Street beside the library.",
         "Maple Street", "child", "clinic"),
    ]
    for i, (query, gold_text, expected, a, b) in enumerate(easy):
        cases.append(Case(
            f"synonym-easy-{i}", "synonym_paraphrase", "easy",
            (Document("gold", gold_text),) + _generic_distractors("s", a, b),
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    return cases


# ----------------------------------------------------------------------
# 3. Stale duplicate document
# ----------------------------------------------------------------------
def _stale_cases() -> list[Case]:
    topics = [
        ("Falcon plan storage limit", "10 gigabytes", "50 gigabytes"),
        ("Harbor account message quota", "200 messages", "900 messages"),
        ("Summit plan backup retention", "7 days", "30 days"),
        ("Willow team seat allowance", "5 seats", "25 seats"),
        ("Cedar project file ceiling", "20 files", "120 files"),
        ("Orbit plan export allowance", "3 exports", "15 exports"),
        ("Meadow account guest passes", "2 passes", "8 passes"),
        ("Quartz plan report allowance", "4 reports", "40 reports"),
    ]
    cases: list[Case] = []
    for i, (subject, old_value, new_value) in enumerate(topics):
        # The stale copy repeats the query terms, so plain BM25 prefers it.
        old = Document(
            "old",
            f"The {subject} is {old_value}. The {subject} applies to every account.",
            date=1, group="policy",
        )
        new = Document(
            "new",
            f"Updated guidance for customers this year: the {subject} is now "
            f"{new_value} for every account.",
            date=2, group="policy",
        )
        distractors = _generic_distractors("st", "account", "policy")
        cases.append(Case(
            f"stale-hard-{i}", "stale_duplicate", "hard",
            (old, new) + distractors,
            f"What is the {subject}?",
            gold_doc_ids=("new",), expected=new_value, evidence=new_value,
        ))
    # Fix limit: equal dates, so recency dedup keeps the first copy seen.
    for i, (subject, old_value, new_value) in enumerate(topics[:2]):
        old = Document(
            "old",
            f"The {subject} is {old_value}. The {subject} applies to every account.",
            date=1, group="policy",
        )
        new = Document(
            "new",
            f"Updated guidance for customers this year: the {subject} is now "
            f"{new_value} for every account.",
            date=1, group="policy",
        )
        cases.append(Case(
            f"stale-limit-{i}", "stale_duplicate", "fix_limit",
            (old, new) + _generic_distractors("st", "account", "policy"),
            f"What is the {subject}?",
            gold_doc_ids=("new",), expected=new_value, evidence=new_value,
        ))
    # Easy: the new copy is short and term-dense, the stale one diluted.
    for i, (subject, old_value, new_value) in enumerate(topics[2:4]):
        old = Document(
            "old",
            "Archived notes from earlier planning meetings mention many topics "
            f"including budgets, staffing, travel, training and the {subject} "
            f"of {old_value} from that period.",
            date=1, group="policy",
        )
        new = Document(
            "new",
            f"The {subject} is {new_value}. The {subject} applies to every account.",
            date=2, group="policy",
        )
        cases.append(Case(
            f"stale-easy-{i}", "stale_duplicate", "easy",
            (old, new) + _generic_distractors("st", "account", "policy"),
            f"What is the {subject}?",
            gold_doc_ids=("new",), expected=new_value, evidence=new_value,
        ))
    return cases


# ----------------------------------------------------------------------
# 4. Distractor similar document
# ----------------------------------------------------------------------
_FILLERS = [
    ("boxes", "leaflets", "slips", "screens", "notices", "forms"),
    ("crates", "posters", "tickets", "panels", "labels", "folders"),
    ("shelves", "banners", "cards", "monitors", "stickers", "binders"),
    ("racks", "flyers", "passes", "displays", "tags", "envelopes"),
]


def _distractor_doc(doc_id: str, terms: list[str], fillers: tuple[str, ...]) -> Document:
    a, b, c, d = terms
    f1, f2, f3, f4, f5, f6 = fillers
    # Every query term twice, never as a query bigram.
    text = (f"{d.capitalize()}, {a} {f1}, {b} {f2}, {c} {f3}, "
            f"{d} {f4}, {a} {f5}, {b} {f6}, {c}.")
    return Document(doc_id, text, title="General notices")


def _distractor_cases() -> list[Case]:
    topics = [
        ("refund policy damaged laptops",
         "The refund policy for damaged laptops allows a replacement within thirty days.",
         "replacement",
         "Laptops that arrive damaged qualify under our policy for a refund and replacement."),
        ("warranty coverage cracked screens",
         "The warranty coverage for cracked screens includes a free repair service.",
         "free repair",
         "Screens that are cracked qualify under warranty terms for coverage and repair."),
        ("delivery schedule rural villages",
         "The delivery schedule for rural villages runs every Tuesday morning.",
         "Tuesday",
         "Villages in rural areas receive deliveries on a weekly schedule each Tuesday."),
        ("parking permits electric vehicles",
         "Parking permits for electric vehicles are issued at Gate B.",
         "Gate B",
         "Vehicles that are electric need permits for parking near Gate B."),
        ("library opening hours Sunday",
         "Library opening hours on Sunday start at nine in the morning.",
         "nine",
         "On Sunday the library opening time for morning hours is nine."),
        ("password reset locked accounts",
         "Password reset for locked accounts is handled by the help desk.",
         "help desk",
         "Accounts that are locked need a reset of the password via the help desk."),
        ("meal vouchers night staff",
         "Meal vouchers for night staff are redeemed at the canteen counter.",
         "canteen",
         "Staff working at night receive vouchers for meals at the canteen."),
        ("travel allowance field engineers",
         "The travel allowance for field engineers is 40 dollars per day.",
         "40 dollars",
         "Engineers in the field claim an allowance for travel of 40 dollars."),
    ]
    cases: list[Case] = []
    for i, (phrase, gold_text, expected, paraphrase) in enumerate(topics):
        terms = phrase.split()
        distractors = tuple(
            _distractor_doc(f"d{j}", terms, _FILLERS[j]) for j in range(4)
        )
        gold = Document("gold", gold_text, title=phrase.title())
        cases.append(Case(
            f"distractor-hard-{i}", "distractor_similar", "hard",
            (gold,) + distractors,
            f"What is the {phrase}?",
            gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
        if i < 2:
            # Fix limit: gold paraphrases the phrase, so phrase/title
            # bonuses have nothing to match.
            gold_limit = Document("gold", paraphrase, title="General notices")
            cases.append(Case(
                f"distractor-limit-{i}", "distractor_similar", "fix_limit",
                (gold_limit,) + distractors,
                f"What is the {phrase}?",
                gold_doc_ids=("gold",), expected=expected, evidence=expected,
            ))
        if i in (2, 3):
            # Easy: one weak distractor only.
            weak = _docs(
                ("d0", f"Notes about {terms[0]} are kept at the front desk."),
                ("d1", "The cafeteria menu changes every week on Monday."),
                ("d2", "Staff bicycles are parked beside the side entrance."),
            )
            cases.append(Case(
                f"distractor-easy-{i}", "distractor_similar", "easy",
                (gold,) + weak,
                f"What is the {phrase}?",
                gold_doc_ids=("gold",), expected=expected, evidence=expected,
            ))
    return cases


# ----------------------------------------------------------------------
# 5. Negation
# ----------------------------------------------------------------------
def _negation_cases() -> list[Case]:
    topics = [
        ("Which plan is not eligible for a refund?",
         "The basic plan is not eligible for a refund after thirty days.",
         "basic plan",
         "The premium plan is eligible for a refund, and eligible plan members claim refund support."),
        ("Which ticket is not transferable to another passenger?",
         "The saver ticket is not transferable to another passenger at any time.",
         "saver ticket",
         "The flexible ticket is transferable to another passenger, and transferable ticket holders travel freely."),
        ("Which device is not covered by the warranty?",
         "The refurbished device is not covered by the warranty programme.",
         "refurbished device",
         "The new device is covered by the warranty, and covered device owners claim warranty repairs."),
        ("Which account is not allowed overdraft payments?",
         "The student account is not allowed overdraft payments this year.",
         "student account",
         "The business account is allowed overdraft payments, and allowed account holders use overdraft facilities."),
        ("Which route is not open during winter?",
         "The mountain route is not open during winter snowfall months.",
         "mountain route",
         "The coastal route is open during winter, and open route travellers enjoy winter journeys."),
        ("Which product is not suitable for children?",
         "The concentrated product is not suitable for children under twelve.",
         "concentrated product",
         "The gentle product is suitable for children, and suitable product labels guide children safely."),
        ("Which membership is not renewable online?",
         "The honorary membership is not renewable online this season.",
         "honorary membership",
         "The annual membership is renewable online, and renewable membership holders renew online quickly."),
        ("Which vehicle is not permitted in the tunnel?",
         "The oversized vehicle is not permitted in the tunnel at night.",
         "oversized vehicle",
         "The compact vehicle is permitted in the tunnel, and permitted vehicle drivers use the tunnel daily."),
    ]
    cases: list[Case] = []
    for i, (query, gold_text, expected, distractor) in enumerate(topics):
        docs = (Document("gold", gold_text), Document("d1", distractor)) \
            + _generic_distractors("n", "policy", "guide")
        cases.append(Case(
            f"negation-hard-{i}", "negation", "hard", docs, query,
            gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    # Fix limit: implicit negation with no explicit negation token.
    limits = [
        ("Which plan is not eligible for a refund?",
         "The basic plan is ineligible for a refund after thirty days.",
         "basic plan",
         "The premium plan is eligible for a refund, and eligible plan members claim refund support."),
        ("Which device is not covered by the warranty?",
         "The refurbished device is excluded from the warranty programme entirely.",
         "refurbished device",
         "The new device is covered by the warranty, and covered device owners claim warranty repairs."),
    ]
    for i, (query, gold_text, expected, distractor) in enumerate(limits):
        docs = (Document("gold", gold_text), Document("d1", distractor)) \
            + _generic_distractors("n", "policy", "guide")
        cases.append(Case(
            f"negation-limit-{i}", "negation", "fix_limit", docs, query,
            gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    # Easy: gold repeats the query terms, distractor is weak.
    for i, (query, gold_text, expected, _d) in enumerate(topics[:2]):
        strong_gold = gold_text + " " + gold_text
        docs = (Document("gold", strong_gold),) \
            + _generic_distractors("n", "policy", "guide")
        cases.append(Case(
            f"negation-easy-{i}", "negation", "easy", docs, query,
            gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    return cases


# ----------------------------------------------------------------------
# 6. Multi-hop
# ----------------------------------------------------------------------
def _multi_hop_cases() -> list[Case]:
    topics = [
        ("Falcon", "Maria Chen", "Lisbon"),
        ("Harbor", "Jonas Berg", "Oslo"),
        ("Summit", "Priya Nair", "Pune"),
        ("Willow", "Tomas Silva", "Porto"),
        ("Cedar", "Aisha Khan", "Lahore"),
        ("Orbit", "Lena Fischer", "Berlin"),
        ("Meadow", "Omar Haddad", "Beirut"),
        ("Quartz", "Nina Petrova", "Sofia"),
    ]
    generic = _docs(
        ("d1", "The project leader office in the city handles project meetings and city permits."),
        ("d2", "City office notices list every project leader and office schedule weekly."),
        ("d3", "A leader from each project visits the city office for project reviews."),
        ("d4", "Office space in the city is booked by project teams and each leader."),
    )
    cases: list[Case] = []
    for i, (project, leader, city) in enumerate(topics):
        bridge = Document(
            "bridge",
            f"Project {project} is led by {leader}, the programme director.",
        )
        answer_doc = Document(
            "answer",
            f"{leader} keeps a main office in {city} near the river.",
        )
        cases.append(Case(
            f"multihop-hard-{i}", "multi_hop", "hard",
            (bridge, answer_doc) + generic,
            f"In which city is the office of the leader of Project {project}?",
            gold_doc_ids=("bridge", "answer"), expected=city, evidence=city,
        ))
    # Fix limit 1: lowercase codename bridge, entity extraction misses it.
    cases.append(Case(
        "multihop-limit-0", "multi_hop", "fix_limit",
        (Document("bridge", "Project Falcon is led by the falcon-team coordinator."),
         Document("answer", "The falcon-team coordinator keeps a main office in Lisbon."))
        + generic,
        "In which city is the office of the leader of Project Falcon?",
        gold_doc_ids=("bridge", "answer"), expected="Lisbon", evidence="Lisbon",
    ))
    # Fix limit 2: two named people, expansion follows the deputy too.
    cases.append(Case(
        "multihop-limit-1", "multi_hop", "fix_limit",
        (Document("bridge",
                  "Project Harbor is led by Jonas Berg with deputy Maria Chen."),
         Document("answer", "Jonas Berg keeps a main office in Oslo."),
         Document("decoy",
                  "Maria Chen keeps a main office in Lisbon, and her office "
                  "in the city hosts project leader meetings."))
        + generic,
        "In which city is the office of the leader of Project Harbor?",
        gold_doc_ids=("bridge", "answer"), expected="Oslo", evidence="Oslo",
    ))
    # Easy: the answer document names the project directly.
    for i, (project, leader, city) in enumerate(topics[:2]):
        bridge = Document(
            "bridge",
            f"Project {project} is led by {leader}, the programme director.",
        )
        answer_doc = Document(
            "answer",
            f"{leader}, leader of Project {project}, keeps an office in {city}.",
        )
        cases.append(Case(
            f"multihop-easy-{i}", "multi_hop", "easy",
            (bridge, answer_doc) + generic,
            f"In which city is the office of the leader of Project {project}?",
            gold_doc_ids=("bridge", "answer"), expected=city, evidence=city,
        ))
    return cases


# ----------------------------------------------------------------------
# 7. Unanswerable / abstention
# ----------------------------------------------------------------------
def _unanswerable_cases() -> list[Case]:
    hard = [
        ("What are the Falcon plan phone support hours?",
         "The Falcon plan includes storage and email support for small teams."),
        ("What is the Harbor account postal address for invoices?",
         "The Harbor account includes invoice history and billing reports online."),
        ("Which Summit plan discount applies to annual billing?",
         "The Summit plan includes annual reports and billing summaries for managers."),
        ("What is the Willow team holiday calendar for December?",
         "The Willow team shares a project calendar and holiday notices internally."),
        ("How many Cedar project guests attended the launch?",
         "The Cedar project launch included guest speakers and a product demonstration."),
        ("What is the Orbit plan cancellation fee after renewal?",
         "The Orbit plan renewal includes cancellation guidance and account summaries."),
        ("Which Meadow account manager handles enterprise contracts?",
         "The Meadow account includes enterprise reporting and contract document storage."),
        ("What is the Quartz plan training schedule for new users?",
         "The Quartz plan includes training guides and user onboarding checklists."),
    ]
    cases: list[Case] = []
    for i, (query, doc_text) in enumerate(hard):
        docs = (Document("near", doc_text),) \
            + _generic_distractors("u", "account", "support")
        cases.append(Case(
            f"unanswerable-hard-{i}", "unanswerable", "hard", docs, query,
            gold_doc_ids=(), expected=None, evidence=None,
        ))
    # Fix limit: high term overlap, still no answer in the document.
    limits = [
        ("What is the Falcon plan storage limit for email accounts?",
         "The Falcon plan includes storage and email support for team accounts."),
        ("What is the Harbor account billing limit for invoice reports?",
         "The Harbor account includes billing history and invoice reports for teams."),
    ]
    for i, (query, doc_text) in enumerate(limits):
        docs = (Document("near", doc_text),) \
            + _generic_distractors("u", "account", "support")
        cases.append(Case(
            f"unanswerable-limit-{i}", "unanswerable", "fix_limit", docs, query,
            gold_doc_ids=(), expected=None, evidence=None,
        ))
    # Easy: no query term appears anywhere, even the baseline abstains.
    easy_queries = [
        "How deep is the Mariana Trench in metres?",
        "Which violin maker built the famous Stradivarius instruments?",
    ]
    for i, query in enumerate(easy_queries):
        docs = _docs(
            ("near", "The Falcon plan includes storage and email support for teams."),
        ) + _generic_distractors("u", "account", "support")
        cases.append(Case(
            f"unanswerable-easy-{i}", "unanswerable", "easy", docs, query,
            gold_doc_ids=(), expected=None, evidence=None,
        ))
    return cases


# ----------------------------------------------------------------------
# 8. Numeric
# ----------------------------------------------------------------------
def _numeric_cases() -> list[Case]:
    # Distractors are catalogue entries with the same wording and a
    # different number, repeated, so the numeric token is the only
    # discriminating term.  If the number format mismatches, plain BM25
    # prefers the repeated distractor wording.
    hard = [
        ("Which plan allows one hundred requests per minute?",
         "The Falcon plan allows 100 requests per minute for API users.",
         "Falcon plan",
         "The {e} plan allows {v} requests per minute for users. "
         "This plan allows requests per minute within its limits.",
         [("Basic", "10"), ("Trial", "1000"), ("Starter", "50")]),
        ("Which account includes 1,000 storage credits?",
         "The Harbor account includes 1000 storage credits for archived files.",
         "Harbor account",
         "The {e} account includes {v} storage credits for archived files. "
         "This account includes storage credits within its limits.",
         [("Basic", "500"), ("Trial", "2000"), ("Starter", "250")]),
        ("Which ticket costs fifty dollars?",
         "The balcony ticket costs 50 dollars including the booking fee.",
         "balcony ticket",
         "The {e} ticket costs {v} dollars including the booking fee. "
         "This ticket costs dollars at the box office window.",
         [("standard", "30"), ("premium", "80"), ("student", "20")]),
        ("Which workshop seats 25 people?",
         "The riverside workshop seats twenty five people around long tables.",
         "riverside workshop",
         "The {e} workshop seats {v} people around long tables. "
         "This workshop seats people for group sessions.",
         [("hilltop", "10"), ("central", "40"), ("garden", "15")]),
        ("Which grant provides two thousand dollars?",
         "The research grant provides 2,000 dollars for field equipment.",
         "research grant",
         "The {e} grant provides {v} dollars for field equipment. "
         "This grant provides dollars for approved projects.",
         [("travel", "500"), ("book", "300"), ("seed", "1000")]),
        ("Which package weighs 50.0 kilograms?",
         "The freight package weighs fifty kilograms including wooden packaging.",
         "freight package",
         "The {e} package weighs {v} kilograms including wooden packaging. "
         "This package weighs kilograms on the depot scale.",
         [("parcel", "20"), ("crate", "80"), ("bundle", "10")]),
        ("Which course admits one hundred twenty five students?",
         "The evening course admits 125 students each academic term.",
         "evening course",
         "The {e} course admits {v} students each academic term. "
         "This course admits students by application only.",
         [("morning", "60"), ("weekend", "40"), ("summer", "200")]),
        ("Which pass costs 75 dollars?",
         "The season pass costs seventy five dollars for all home games.",
         "season pass",
         "The {e} pass costs {v} dollars for all home games. "
         "This pass costs dollars at the stadium office.",
         [("day", "25"), ("family", "120"), ("student", "40")]),
    ]
    cases: list[Case] = []
    for i, (query, gold_text, expected, template, alts) in enumerate(hard):
        distractors = tuple(
            Document(f"d{j}", template.format(e=entity, v=value))
            for j, (entity, value) in enumerate(alts)
        )
        cases.append(Case(
            f"numeric-hard-{i}", "numeric", "hard",
            (Document("gold", gold_text),) + distractors,
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    # Fix limit: unit conversion is not numeric normalisation.
    limits = [
        ("Which trail is 5 kilometres long?",
         "The forest trail is 5000 metres long through pine woodland.",
         "forest trail",
         "The {e} trail is {v} kilometres long through open fields. "
         "This trail is kilometres long for walkers.",
         [("river", "3"), ("hill", "8"), ("lake", "2")]),
        ("Which session lasts 2 hours?",
         "The morning session lasts 120 minutes including a short break.",
         "morning session",
         "The {e} session lasts {v} hours including a short break. "
         "This session lasts hours for registered members.",
         [("evening", "3"), ("weekend", "4"), ("summer", "1")]),
    ]
    for i, (query, gold_text, expected, template, alts) in enumerate(limits):
        distractors = tuple(
            Document(f"d{j}", template.format(e=entity, v=value))
            for j, (entity, value) in enumerate(alts)
        )
        cases.append(Case(
            f"numeric-limit-{i}", "numeric", "fix_limit",
            (Document("gold", gold_text),) + distractors,
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    easy = [
        ("Which plan allows 100 requests per minute?",
         "The Falcon plan allows 100 requests per minute for API users.",
         "Falcon plan", "plan", "requests"),
        ("Which ticket costs 50 dollars?",
         "The balcony ticket costs 50 dollars including the booking fee.",
         "balcony ticket", "ticket", "dollars"),
    ]
    for i, (query, gold_text, expected, a, b) in enumerate(easy):
        cases.append(Case(
            f"numeric-easy-{i}", "numeric", "easy",
            (Document("gold", gold_text),) + _generic_distractors("num", a, b),
            query, gold_doc_ids=("gold",), expected=expected, evidence=expected,
        ))
    return cases


_BUILDERS = {
    "chunk_boundary": _chunk_boundary_cases,
    "synonym_paraphrase": _synonym_cases,
    "stale_duplicate": _stale_cases,
    "distractor_similar": _distractor_cases,
    "negation": _negation_cases,
    "multi_hop": _multi_hop_cases,
    "unanswerable": _unanswerable_cases,
    "numeric": _numeric_cases,
}


def generate_cases() -> list[Case]:
    """All labelled cases, grouped by failure mode in ``MODES`` order."""
    cases: list[Case] = []
    for mode in MODES:
        cases.extend(_BUILDERS[mode]())
    return cases


def cases_for_mode(mode: str) -> list[Case]:
    if mode not in _BUILDERS:
        raise ValueError(f"unknown failure mode: {mode}")
    return _BUILDERS[mode]()
