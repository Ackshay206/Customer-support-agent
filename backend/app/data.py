"""The mock CRM: five customers, their contracts, the plan rules and the per-session action log.

    tools --read--> CUSTOMERS, CONTRACTS
    tools --write-> LOG[session_id]   (credits, plan changes, tickets)

The log is keyed by session so every reviewer can run every scenario: one reviewer's credit for
Ava never uses up the next reviewer's. It resets when the server restarts.
"""

# Contracts and charges are dated around config.DEMO_TODAY (2026-12-01).
CUSTOMERS: dict[str, dict] = {
    "C-1001": {
        "id": "C-1001", "name": "Ava Patel", "email": "ava@acme.test", "pin": "1111",
        "tier": "pro", "seats": 5, "monthly_price": 49.00, "billing_status": "current",
        "charges": [
            {"date": "2026-10-01", "description": "Pro plan", "amount": 49.00},
            {"date": "2026-11-01", "description": "Pro plan", "amount": 49.00},
            {"date": "2026-12-01", "description": "Pro plan", "amount": 49.00},
            {"date": "2026-12-01", "description": "Pro plan", "amount": 49.00},
        ],
    },
    "C-1002": {
        "id": "C-1002", "name": "Ben Ortiz", "email": "ben@orbit.test", "pin": "2222",
        "tier": "enterprise", "seats": 40, "monthly_price": 900.00, "billing_status": "current",
        "charges": [
            {"date": "2026-10-01", "description": "Enterprise plan", "amount": 900.00},
            {"date": "2026-11-01", "description": "Enterprise plan", "amount": 900.00},
            {"date": "2026-12-01", "description": "Enterprise plan", "amount": 900.00},
        ],
    },
    "C-1003": {
        "id": "C-1003", "name": "Chen Li", "email": "chen@lumenfans.test", "pin": "3333",
        "tier": "pro", "seats": 3, "monthly_price": 49.00, "billing_status": "past due",
        "charges": [
            {"date": "2026-08-01", "description": "Pro plan", "amount": 49.00},
            {"date": "2026-09-01", "description": "Pro plan", "amount": 49.00},
            {"date": "2026-10-01", "description": "Pro plan", "amount": 49.00},
        ],
    },
    "C-1004": {
        "id": "C-1004", "name": "Dana Kim", "email": "dana@kite.test", "pin": "4444",
        "tier": "enterprise", "seats": 25, "monthly_price": 900.00, "billing_status": "under review",
        "charges": [
            {"date": "2026-10-01", "description": "Enterprise plan", "amount": 900.00},
            {"date": "2026-11-01", "description": "Enterprise plan", "amount": 900.00},
            {"date": "2026-12-01", "description": "Enterprise plan", "amount": 900.00},
        ],
    },
    "C-1005": {
        "id": "C-1005", "name": "Eli Brooks", "email": "eli@solo.test", "pin": "5555",
        "tier": "free", "seats": 1, "monthly_price": 0.00, "billing_status": "current",
        "charges": [
            {"date": "2026-10-01", "description": "Free plan", "amount": 0.00},
            {"date": "2026-11-01", "description": "Free plan", "amount": 0.00},
            {"date": "2026-12-01", "description": "Free plan", "amount": 0.00},
        ],
    },
}

CONTRACTS: dict[str, dict] = {
    "C-1001": {"status": "active", "start": "2026-03-01", "end": "2027-03-01",
               "terms": "Annual term, renews automatically."},
    "C-1002": {"status": "active", "start": "2026-01-15", "end": "2027-01-15",
               "terms": "Annual term with a dedicated support contact."},
    "C-1003": {"status": "expired", "start": "2025-11-01", "end": "2026-11-01",
               "terms": "Annual term, ended and not renewed."},
    "C-1004": {"status": "disputed", "start": "2026-02-01", "end": "2027-02-01",
               "terms": "Annual term. Billing is under dispute and the contract is on hold."},
    "C-1005": {"status": "active", "start": "2026-06-01", "end": "2027-06-01",
               "terms": "Free plan, no commitment."},
}

PLANS = {"free", "pro", "enterprise"}
# Which plans may receive each action. Enforced by the guard node, not by the tools.
ACTION_RULES: dict[str, set[str]] = {
    "credit": {"pro", "enterprise"},
    "plan_change": {"free", "pro", "enterprise"},
}
# Most the agent may credit one customer in a session, in USD per plan.
CREDIT_LIMITS: dict[str, int] = {"free": 0, "pro": 200, "enterprise": 2000}
# Hours until a person replies to a ticket, per plan.
SLA_HOURS: dict[str, int] = {"free": 72, "pro": 24, "enterprise": 4}
# For tickets opened before the customer is known.
DEFAULT_SLA_HOURS = 72

# Each kind's first reference number; later ones in the same session count up from it.
REFERENCE_BASES = {"credit": ("CR", 1042), "plan_change": ("PC", 3001), "ticket": ("T", 2051)}

LOG: dict[str, list[dict]] = {}


def normalize_id(customer_id: str) -> str:
    """The customer id in upper case with every space removed, so 'c-1001' and 'c 1001' find C-1001."""
    compact = "".join(customer_id.split()).upper()
    # Speech to text often drops the hyphen ("C 1001", "C1001"), so it is put back.
    if compact.startswith("C") and compact[1:].isdigit():
        return f"C-{compact[1:]}"
    return compact


def find_customer(email: str, pin: str) -> dict | None:
    """The customer whose email (any case, spaces around it) and PIN (spaces anywhere) match, or None."""
    email = email.strip().lower()
    # Speech to text may write a spoken PIN as "11 11".
    pin = "".join(pin.split())
    for customer in CUSTOMERS.values():
        if customer["email"] == email and customer["pin"] == pin:
            return customer
    return None


def record(session_id: str, kind: str, details: dict) -> str:
    """Log an action for the session and return its reference, e.g. CR-1042."""
    entries = LOG.setdefault(session_id, [])
    earlier = sum(1 for entry in entries if entry["kind"] == kind)
    prefix, base = REFERENCE_BASES[kind]
    reference = f"{prefix}-{base + earlier}"
    entries.append({"kind": kind, "reference": reference, **details})
    return reference


def session_log(session_id: str) -> list[dict]:
    """Every action logged for the session, oldest first."""
    return LOG.get(session_id, [])


def actions_for(session_id: str, kind: str, customer_id: str) -> list[dict]:
    """The session's logged actions of one kind for one customer, oldest first."""
    return [entry for entry in session_log(session_id)
            if entry["kind"] == kind and entry["customer_id"] == customer_id]


def reset() -> None:
    """Forget every session's log."""
    LOG.clear()
