"""THV pipeline (Algorithm 1, Eq. 2 and 20) and the baselines (Section 4.2).

Generation runs automatically; expert review is asynchronous (the review web app
calls `submit_review`). Verification and hallucination assessment are run on every
draft of every method so CCS / HR can be measured for the baselines too; whether the
reviewer *sees* those reports is controlled by `show_reports` (main vs. matched-
interface condition, Section 4.4)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .clauses import ClauseRepository
from .config import THVConfig
from .hallucination import assess_hallucinations
from .llm import LLM
from .prompt import (build_direct_prompt, build_rag_prompt, build_structured_prompt,
                     feedback_block)
from .review import APPROVE, APPROVE_WITH_MOD, REJECT, ReviewInput, count_edits
from .store import Store
from .verify import verify_clauses


class Retriever:
    """Dense top-k retrieval over clause snippets (FAISS flat L2; numpy fallback)."""

    def __init__(self, snippets: list[str], encoder):
        self.snippets = list(dict.fromkeys(snippets))
        self.encoder = encoder
        self.emb = encoder.encode(self.snippets).astype(np.float32)
        try:
            import faiss
            self.index = faiss.IndexFlatL2(self.emb.shape[1])
            self.index.add(self.emb)
        except ImportError:
            self.index = None

    def top_k(self, query: str, k: int = 5) -> list[str]:
        q = self.encoder.encode([query]).astype(np.float32)
        k = min(k, len(self.snippets))
        if self.index is not None:
            _, idx = self.index.search(q, k)
            return [self.snippets[i] for i in idx[0]]
        d = ((self.emb - q) ** 2).sum(axis=1)
        return [self.snippets[i] for i in np.argsort(d)[:k]]


@dataclass
class Method:
    """A generation condition. kind: 'thv' | 'direct' | 'rag'."""
    name: str
    kind: str
    llm: LLM
    show_reports: bool = False
    cfg: THVConfig = field(default_factory=THVConfig)

    @property
    def loops(self) -> bool:
        return self.kind == "thv" and self.cfg.use_hitl_loop


class THVRunner:
    def __init__(self, store: Store, repo: ClauseRepository, encoder, nli,
                 cfg: THVConfig | None = None, retriever: Retriever | None = None):
        self.store, self.repo, self.encoder, self.nli = store, repo, encoder, nli
        self.cfg = cfg or THVConfig()
        self.retriever = retriever
        self.methods: dict[str, Method] = {}

    def register(self, method: Method):
        self.methods[method.name] = method

    # ---- Phi_prompt + Phi_gen + (Phi_ver, Phi_hal)
    def _prompt(self, case: dict, m: Method, feedback: str | None) -> str:
        R, C, J = case["requirements"], case["contract_type"], case["jurisdiction"]
        if m.kind == "thv":
            trig = (case.get("meta") or {}).get("triggers")
            p = (build_structured_prompt(R, C, J, self.repo, trig) if m.cfg.use_structured_prompt
                 else build_direct_prompt(R, C))
        elif m.kind == "direct":
            p = build_direct_prompt(R, C)
        elif m.kind == "rag":
            if self.retriever is None:
                self.retriever = Retriever(self.repo.snippets(), self.encoder)
            p = build_rag_prompt(R, C, self.retriever.top_k(f"{C}. {R}", m.cfg.rag_k))
        else:
            raise ValueError(m.kind)
        return p + ("\n\n### " + feedback if feedback else "")

    def generate(self, case_id: str, method: str, iteration: int = 0,
                 feedback: str | None = None) -> int:
        m = self.methods[method]
        case = self.store.case(case_id)
        cfg = m.cfg
        timings = {}
        prompt = self._prompt(case, m, feedback)
        gen = m.llm.generate(prompt, temperature=cfg.temperature, top_p=cfg.top_p,
                             max_tokens=cfg.max_tokens, seed=cfg.seed)
        timings["generation"] = gen.seconds
        mand = self.repo.mandatory(case["contract_type"], case["jurisdiction"],
                                   (case.get("meta") or {}).get("triggers"))
        t0 = time.perf_counter()
        ver = verify_clauses(gen.text, mand, self.encoder, cfg.tau_per_category or cfg.tau,
                             cfg.use_exemplars, cfg.tau)
        timings["verification"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        hal = assess_hallucinations(gen.text, case["requirements"], self.repo.boilerplate,
                                    self.encoder, self.nli, cfg.delta, cfg.alpha,
                                    cfg.template_tau, cfg.nli_top_k)
        timings["hallucination"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        did = self.store.add_draft(
            case_id=case_id, method=method, iteration=iteration, prompt=prompt,
            output=gen.text, model=gen.model, params=cfg.to_dict() | {"usage": gen.usage},
            verification=ver.to_dict(), hallucination=hal.to_dict(), timings=timings,
            show_reports=int(m.show_reports))
        timings["logging"] = time.perf_counter() - t0
        self.store.db.execute("UPDATE drafts SET timings=? WHERE draft_id=?",
                              (json.dumps(timings), did))
        self.store.db.commit()
        return did

    # ---- Phi_hitl: record d_e and run the refinement loop (Eq. 20)
    def submit_review(self, draft_id: int, review: ReviewInput) -> int | None:
        d = self.store.draft(draft_id)
        m = self.methods.get(d["method"])
        n_flags = len(d["hallucination"].get("flagged", []))
        review.validate(n_flags, d["verification"]["clause_ids"])
        cfg = m.cfg if m else self.cfg
        n_edits = count_edits(d["output"], review.final_text, cfg.trivial_edit_ratio) \
            if review.decision != APPROVE else 0
        self.store.add_review(
            draft_id=draft_id, reviewer=review.reviewer, decision=review.decision,
            final_text=review.final_text or d["output"], comments=review.comments,
            dispositions={str(k): v for k, v in review.dispositions.items()},
            ratings=review.ratings, gt_presence=review.gt_presence,
            quality_q=review.quality_q, minutes=review.minutes, n_edits=n_edits,
            is_primary=int(review.is_primary))
        if not review.is_primary:
            return None              # reliability second review: no effect on the loop
        self.store.set_status(draft_id, "reviewed")
        if review.decision in (APPROVE, APPROVE_WITH_MOD):
            return None              # loop terminates (Eq. 20)
        if m is None or not m.loops or d["iteration"] >= cfg.t_max:
            return None              # final Reject (safety bound T_max)
        flags = d["hallucination"].get("flagged", [])
        rejected = [f["statement"] for f in flags
                    if review.dispositions.get(str(f["index"]),
                                               review.dispositions.get(f["index"])) == "rej"]
        missing = [n for cid, n in zip(d["verification"]["clause_ids"],
                                       d["verification"]["clause_names"])
                   if cid in d["verification"]["missing"]] if cfg.use_verification else []
        fb = feedback_block(missing, rejected, review.comments)
        self.store.set_status(draft_id, "superseded")
        return self.generate(d["case_id"], d["method"], d["iteration"] + 1, fb)

    def run_all(self, method: str, split: str | None = None, skip_existing=True) -> list[int]:
        ids = []
        done = {(r["case_id"]) for r in self.store.drafts(method=method)} if skip_existing else set()
        for c in self.store.cases(split):
            if c["case_id"] not in done:
                ids.append(self.generate(c["case_id"], method))
        return ids
