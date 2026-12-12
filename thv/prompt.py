"""Structured prompt constructor Phi_prompt (Eq. 3-4) and the direct-prompt baseline."""
from __future__ import annotations

from .clauses import ClauseRepository, MandatoryClause

DELIM = "\n\n### "


def phi_role(contract_type: str, jurisdiction_name: str) -> str:
    return (f"ROLE\nYou are a qualified contract drafter practising in {jurisdiction_name}. "
            f"You draft {contract_type}s that are complete, enforceable and compliant "
            f"with the law of {jurisdiction_name}.")


def phi_req(requirements: str) -> str:
    return ("REQUIREMENTS\nUse only the facts below. Where a required detail (name, date, "
            "amount) is not given, insert a bracketed placeholder such as [PARTY_NAME] "
            "instead of inventing it. Do not cite case law or statutes unless they are "
            "named below.\n\n" + requirements.strip())


def phi_clauses(mandatory: list[MandatoryClause]) -> str:
    lines = [f"{i}. {m.name}: {m.template}" for i, m in enumerate(mandatory, 1)]
    return ("MANDATORY CLAUSES\nThe contract MUST contain a separate, headed section for each "
            "of the following:\n" + "\n".join(lines))


def phi_fmt() -> str:
    return ("FORMAT\nNumber each section as '1. Heading'. Write in formal legal English. "
            "Output only the contract text, with no commentary before or after it.")


def build_structured_prompt(requirements: str, contract_type: str, jurisdiction: str,
                            repo: ClauseRepository, triggers: dict | None = None) -> str:
    """P = phi_role(C,J) (+) phi_req(R) (+) phi_clauses(M_{C,J}) (+) phi_fmt."""
    m = repo.mandatory(contract_type, jurisdiction, triggers)
    blocks = [phi_role(contract_type, repo.jurisdiction_name(jurisdiction)),
              phi_req(requirements), phi_clauses(m), phi_fmt()]
    return "### " + DELIM.join(blocks)


def build_direct_prompt(requirements: str, contract_type: str) -> str:
    """Single instruction used by the GPT-4 / Llama-3 Direct baselines (Section 4.2)."""
    return f"Write a full contract of {contract_type} for the following situation: {requirements.strip()}"


def build_rag_prompt(requirements: str, contract_type: str, retrieved: list[str]) -> str:
    ctx = "\n".join(f"- {s}" for s in retrieved)
    return (f"Write a full contract of {contract_type} for the following situation: "
            f"{requirements.strip()}\n\nRelevant template clauses:\n{ctx}")


def feedback_block(missing: list[str], rejected: list[str], comments: str) -> str:
    """Feedback(Delta_t) appended to P for the refinement loop (Eq. 20)."""
    parts = ["REVISION FEEDBACK\nRevise the previous draft as follows."]
    if missing:
        parts.append("Add these missing mandatory clauses: " + "; ".join(missing) + ".")
    if rejected:
        parts.append("Remove or correct these unsupported statements:\n" +
                     "\n".join(f"- {s}" for s in rejected))
    if comments.strip():
        parts.append("Reviewer comments: " + comments.strip())
    return "\n".join(parts)
