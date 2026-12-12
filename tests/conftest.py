import re

import pytest

from thv import ClauseRepository, Method, Store, THVConfig, THVRunner
from thv.llm import EchoLLM
from thv.models import HashingEncoder, LexicalNLI

REQ = """Contract type: Non-Disclosure Agreement (mutual).
Disclosing/receiving parties: Acme Software Pvt Ltd, Bengaluru and Beta Logistics Ltd, Mumbai.
Purpose: evaluating a possible supply arrangement.
Confidential information includes business plans, pricing and technical data.
Confidentiality must last 3 years after disclosure."""

FULL = """MUTUAL NON-DISCLOSURE AGREEMENT

1. Parties
This agreement is entered into between Acme Software Pvt Ltd, Bengaluru and Beta Logistics Ltd, Mumbai, referred to as the parties.

2. Effective Date
This agreement takes effect on the effective date and remains in force for the stated term.

3. Confidentiality
Each party shall keep confidential information such as business plans, pricing and technical data secret and use it only for evaluating a possible supply arrangement, for 3 years after disclosure.

4. Payment Terms
No fees or consideration are payable under this agreement and no payment schedule or invoicing applies.

5. Liability
Liability of each party is limited and indirect or consequential damages are excluded, subject to indemnification for breach.

6. Termination
Either party may terminate this agreement on written notice or for material breach, and confidentiality obligations survive termination.

7. Governing Law
This agreement shall be governed by and construed in accordance with the laws of India.

8. Intellectual Property Rights
No intellectual property rights are assigned or licensed and each party keeps ownership of its pre-existing materials.

9. Dispute Resolution
Disputes arising out of this agreement shall be resolved by arbitration seated in Bengaluru.

10. Force Majeure
Neither party is liable for delay or failure to perform caused by events beyond its reasonable control such as natural disasters, war or epidemics.

11. Severability
If any provision of this agreement is held invalid or unenforceable, the remaining provisions shall continue in full force and effect.
"""

NO_FM = re.sub(r"10\. Force Majeure\n.*?\n\n", "", FULL, flags=re.S)


@pytest.fixture
def repo():
    from thv.clauses import STARTER_REPO
    return ClauseRepository.load(STARTER_REPO)


@pytest.fixture
def enc():
    return HashingEncoder()


@pytest.fixture
def nli():
    return LexicalNLI()


@pytest.fixture
def cfg():
    # The hashing stand-in encoder gives lower similarities than SBERT, so the tests
    # use lower thresholds. Reported runs use the paper's tau=0.78, delta=0.55.
    return THVConfig(tau=0.35, template_tau=0.6, delta=0.35)


@pytest.fixture
def runner(tmp_path, repo, enc, nli, cfg):
    st = Store(tmp_path / "runs.db")
    st.add_case("c1", "NDA", "IN", REQ, "test")
    st.add_case("c2", "NDA", "IN", REQ, "test")
    r = THVRunner(st, repo, enc, nli, cfg)
    drafts = iter([NO_FM, FULL, FULL, FULL])
    r.register(Method("THV", "thv", EchoLLM(lambda p: next(drafts)), show_reports=True, cfg=cfg))
    r.register(Method("GPT-4 Direct", "direct", EchoLLM(NO_FM), cfg=cfg))
    return r
