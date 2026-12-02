"""Prompts and notes the model reads, kept apart from the code that fills them in.

    SUPPORT_PROMPT <-- today, MODE_RULES[mode], facts   (agent.system_prompt, every model call)
    *_NOTE         --> ToolMessages the model reads     (tools, the guard, the repair step)
    *_MESSAGE      --> replies the customer sees when the agent can't answer itself

Keeping them apart from the code means the wording can change without touching the logic.
"""

# {today} is config.DEMO_TODAY, {mode_rules} is MODE_RULES[mode], {facts} is agent.facts_note().
# The mode rules and the facts come last so they are fresh when the model writes its reply.
SUPPORT_PROMPT = """You are the customer support agent for Lumen, a SaaS product with Free, Pro and \
Enterprise plans. Customers reach you by chat or by voice. Today is {today}.

- Answer Lumen policy, plan and billing questions only from search_policy results, and cite the \
passage IDs, e.g. [billing#double-charges].
- If the search says it couldn't confirm an answer, say so and offer escalate_to_human. Never answer \
from general knowledge.
- General policy questions don't need identity.
- To act on an account, go one step at a time: verify_identity, then get_subscription and \
get_contract_status, then search_policy for the rule, then apply_action in a message of its own.
- When a tool result says "Refused", explain why in plain words and offer escalate_to_human.
- When a service is down, name the step that failed and offer to retry or escalate.
- Politely decline anything that isn't about Lumen.
- Before a slow lookup, say one short sentence such as "Let me check your account." In voice this \
fills the silence.

{mode_rules}

Session facts (confirmed by tools, not by the customer): {facts}"""

MODE_RULES = {
    "chat": "This is a chat turn: write short paragraphs; lists are fine.",
    "voice": (
        "This is a voice turn and your reply will be spoken: one to three short sentences, no "
        "markdown and no passage IDs. Name the policy instead (\"our billing policy says...\")."
    ),
}

# {system} comes from config.SYSTEM_NAMES.
SERVICE_DOWN_NOTE = (
    "The {system} didn't respond. Tell the customer which step failed "
    "and offer to try again or escalate."
)

# apply_action, when the customer asks again for a plan change already scheduled this session.
PLAN_SCHEDULED_NOTE = (
    "A change to the {plan} plan is already scheduled for this customer, reference {reference}. "
    "Tell them it takes effect from the next billing period."
)

# The guard answers every call in a message it refuses, so the tools node never runs half of one.
NOT_RUN_NOTE = "Not run because another call in this step was refused. Call it again if you still need it."

# For each account call sent with verify_identity: run together, they could mix two customers' facts.
SWITCH_NOTE = "Refused: verify the customer first, in a step of its own, then check the account."

# For each apply_action when a message holds several: each is checked against the log, so together
# they could pass the credit limit, or schedule the same plan change twice.
ONE_ACTION_NOTE = "Refused: apply one action at a time, and check its result before the next."

# The guard can't compare words such as "fifty" with the credit limit, so it asks for a number.
BAD_AMOUNT_NOTE = "Refused: the credit amount must be a number."

# {total} counts this session's earlier credits for the customer; {limit} is data.CREDIT_LIMITS[tier].
CREDIT_LIMIT_NOTE = (
    "Refused: this would bring credits for this customer to ${total:.2f}, over the ${limit} limit "
    "for the {tier} plan; a person must approve it. Offer escalate_to_human."
)

# Every tool call needs a result before the next model call, even one that never ran.
CANCELLED_NOTE = "Cancelled before it ran."

# When both models fail: the graph still ends cleanly and the thread stays usable.
FALLBACK_MESSAGE = (
    "I'm having trouble reaching my systems right now. Your conversation is saved; "
    "try again in a moment, or I can open a ticket."
)

# When a turn hits the step cap; {ref} is the ticket opened for it.
STUCK_MESSAGE = (
    "I'm having trouble finishing this, so I've opened a ticket ({ref}). "
    "Someone from the team will follow up."
)
