"""Stage 5 quality-scoring rubric: Homelands Group of Companies sales
call QA criteria.

Homelands is a real estate / land development company. Agents on these
calls pitch land/property "projects" to prospective customers, describe
project USPs and location, invite them to site visits, and qualify leads
(location, purchase intent, occupation, income, budget) to gauge how far
along the sales pipeline they are.
"""

COMPANY_CONTEXT = (
    "This call is for Homelands Group of Companies, a real estate / land development company. "
    "The Agent is calling or receiving a call from a prospective customer to pitch one of the "
    "company's land/property \"projects\": describing its unique selling points (USPs) and "
    "location, inviting the customer to a site visit, and qualifying the lead (where they're "
    "based, how serious their interest is, their occupation/income, and budget) to judge how far "
    "along the sales pipeline they are."
)

RUBRIC_CRITERIA = [
    {
        "name": "greeting_and_introduction",
        "description": "Warm wishes/greetings and a proper company introduction at the start of the call.",
        "max_score": 3,
    },
    {
        "name": "project_usps",
        "description": "Describes the project's USPs (unique selling points) while answering the customer's questions.",
        "max_score": 3,
    },
    {
        "name": "pitch_visit",
        "description": "Pitches some type of visit (e.g. a site visit) to the customer.",
        "max_score": 3,
    },
    {
        "name": "positive_closure",
        "description": "Closes the call on a positive note (clear next step, no abrupt/negative ending).",
        "max_score": 3,
    },
    {
        "name": "communication_skills",
        "description": "Great overall communication skills throughout the call.",
        "max_score": 3,
    },
    {
        "name": "voice_tone",
        "description": "Pleasant, professional voice tone throughout the call.",
        "max_score": 3,
    },
    {
        "name": "project_location",
        "description": "Clearly describes the project's location.",
        "max_score": 4,
    },
    {
        "name": "relatable_language",
        "description": "Uses language the customer can relate to (appropriate register, local terms, clarity).",
        "max_score": 4,
    },
    {
        "name": "fast_convincing",
        "description": "Convinces the customer efficiently, without unnecessary delay or rambling.",
        "max_score": 4,
    },
    {
        "name": "adaptive_skills",
        "description": (
            "Collaborative, adaptive skills to get close to the customer and gauge how far they "
            "will go in the sales pipeline."
        ),
        "max_score": 4,
    },
    {
        "name": "customer_qualification",
        "description": (
            "Qualifies the customer using the 5 factors: geographic location, purchase intention, "
            "occupation, income sources, and budget allocation."
        ),
        "max_score": 5,
    },
]

MAX_TOTAL_SCORE = sum(c["max_score"] for c in RUBRIC_CRITERIA)


def build_rubric_text() -> str:
    lines = [f"- {c['name']} (0-{c['max_score']} points): {c['description']}" for c in RUBRIC_CRITERIA]
    return "\n".join(lines)
