"""Hyperparameters of the THV framework (paper Table 2 / Section 4.4)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class THVConfig:
    # Clause verification (Eq. 8)
    tau: float = 0.78                      # cosine threshold for clause presence (global)
    tau_per_category: dict = field(default_factory=dict)   # clause id -> threshold (from thv bench)
    use_exemplars: bool = True             # match against real clause exemplars as well
    # Hallucination assessment (Eq. 13-15)
    delta: float = 0.55                    # support threshold
    alpha: float = 0.5                     # weight of similarity vs NLI in sigma
    nli_top_k: int | None = 5              # NLI only on the k most similar requirement
                                           # statements (None = all; paper's exact max)
    template_tau: float = 0.78             # similarity to a boilerplate clause for IsTemplate
    # Trust score (Eq. 23, 26)
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20)   # (w_C, w_E, w_L)
    theta_high: float = 90.0
    theta_med: float = 80.0
    # HITL loop (Eq. 20)
    t_max: int = 3
    # Decoding
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 4096
    seed: int = 42
    # Retrieval baseline
    rag_k: int = 5
    # Models
    encoder_name: str = "sentence-transformers/all-mpnet-base-v2"
    nli_name: str = "cross-encoder/nli-deberta-v3-base"
    # Edit counting (HRE): sentence pairs at least this similar count as trivial fixes
    trivial_edit_ratio: float = 0.97
    # Ablation switches (Section 5.6)
    use_structured_prompt: bool = True
    use_verification: bool = True
    use_hallucination: bool = True
    use_hitl_loop: bool = True
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["weights"] = list(self.weights)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "THVConfig":
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        if "weights" in kw:
            kw["weights"] = tuple(kw["weights"])
        cfg = cls(**kw)
        if abs(sum(cfg.weights) - 1.0) > 1e-6 or min(cfg.weights) < 0:
            raise ValueError("Trust-score weights must be non-negative and sum to 1")
        return cfg

    def apply_thresholds(self, path: str | Path, support_variant: str = "combined (alpha=0.5)") -> dict:
        """Use the thresholds that `thv bench` tuned on dev data (thresholds.json)."""
        t = json.loads(Path(path).read_text(encoding="utf-8"))
        used = {}
        if "verifier" in t:
            v = t["verifier"]
            self.tau = float(v["global_tau"])
            self.tau_per_category = {k: float(x) for k, x in v.get("per_category_tau", {}).items()}
            self.use_exemplars = bool(v.get("use_exemplars", True))
            used["verifier"] = v.get("variant")
        if "support" in t:
            if support_variant not in t["support"]:
                raise KeyError(f"support variant {support_variant!r} not in {list(t['support'])}")
            sv = t["support"][support_variant]
            self.alpha, self.delta = float(sv["alpha"]), float(sv["delta"])
            used["support"] = support_variant
        return used

    @classmethod
    def load(cls, path: str | Path | None) -> "THVConfig":
        if path is None:
            return cls()
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix in {".yaml", ".yml"}:
            import yaml
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data)
