"""E2 diagnostics (plan-adw-e2-diagnostics; pre-registration in experiments/tier2/README.md, "E2 diagnostics
(descriptive)"). What A2's one-pass writer state carries beyond the next token. Descriptive only: nothing here is a
gate, and nothing reopens E2's vec arms automatically.

Pieces (pure functions on tensors and label lists; the runner is `scripts/analysis/tier2_e2_diag.py`):
  mode_table / values_by_key   the conditional frequency baselines: the most frequent fit-train label per key (the
                               first token, a fed prefix), ties to the smallest str(label); the labels seen per key.
  unique_first_share           D1: the share of rows whose first token belongs to no other entity of a set.
  derange_within               the shuffled control: each fit-train row takes the state of another row with the same
                               key (a seeded cycle inside each key group), so the key's signal stays and the rest goes.
                               A one-row group keeps its own state (counted).
  restricted_argmax            the argmax over a per-row allowed class set (D3: the entities of G(t), the second
                               tokens / lengths seen after t); -1 when a row has none.
  LinearPath                   `entity_vector.logistic_path` over a lambda grid (run 2's protocol, or D7's grid and
                               iteration cap), every fit kept so that the selection rule is the caller's.
  MLPPath                      Linear(d, 512) -> GELU -> Dropout(0.1) -> Linear(512, C), AdamW, fp32, one network per
                               weight decay, early stop on fit-val accuracy (restricted when the target is
                               conditional), patience 10; deterministic per seed.
  select                       the grid value with the best fit-val accuracy; ties to the larger value (more
                               regularisation), as `entity_vector._best`.
  paired                       a paired, person-clustered bootstrap difference (`callosum.eval.bootstrap.diff_ci`).
"""
from __future__ import annotations

import copy
import random
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn

from callosum.eval import entity_vector as ev
from callosum.eval.bootstrap import diff_ci

RUN2_LAMS = ev.LOGIT_LAMS                                   # run 2's grid (amendment 1)
D7_LAMS = (0.0, 1e-8, 1e-7, 1e-6) + tuple(ev.LOGIT_LAMS)    # D7: unregularised, three lower values, run 2's grid
D7_MAX_ITER = 2000
D5_MIN_ROWS = (5, 10, 15)
D5_CURVE = (2, 4, 6, None)                                  # rows per class; None = all
D5_CURVE_M = 10
MLP_WDS = (0.0, 1e-4, 1e-2)
TOL = 0.02                                                  # "within +-0.02" (the "absent" wording row)
NONLIN_MARGIN = 0.05                                        # MLP over the best linear readout
N_BOOT = 1000
MID_LAYERS = (7, 14, 21)
STEPS = (0, 1, 2, 3)
END = -1                                                    # the second-token target of a one-token name


# ---------------------------------------------------------------- frequency baselines


def mode_table(labels: Sequence, keys: Sequence[Hashable], idx: Sequence[int]) -> dict:
    """key -> the most frequent label among the `idx` rows with that key (ties: the smallest str(label))."""
    cnt: dict = defaultdict(Counter)
    for i in idx:
        cnt[keys[i]][labels[i]] += 1
    return {k: min(c.items(), key=lambda kv: (-kv[1], str(kv[0])))[0] for k, c in cnt.items()}


def values_by_key(labels: Sequence, keys: Sequence[Hashable], idx: Sequence[int]) -> dict:
    """key -> the distinct labels of the `idx` rows with that key (sorted by str)."""
    out: dict = defaultdict(set)
    for i in idx:
        out[keys[i]].add(labels[i])
    return {k: sorted(v, key=str) for k, v in out.items()}


def table_predict(table: dict, keys: Sequence[Hashable], idx: Sequence[int]) -> list:
    return [table.get(keys[i]) for i in idx]


def unique_first_share(row_first: Sequence[int], row_label: Sequence, entity_first: dict) -> float:
    """The share of rows whose first token belongs to no entity of `entity_first` (entity -> first token) other than
    the row's own."""
    per = Counter(entity_first.values())
    n = 0
    for f, lab in zip(row_first, row_label):
        others = per.get(f, 0) - (1 if entity_first.get(lab) == f else 0)
        n += others == 0
    return n / max(1, len(row_first))


# ---------------------------------------------------------------- the shuffled-within-group control


def derange_within(keys: Sequence[Hashable], idx: Sequence[int], seed: int, tag: str = "") -> list[int]:
    """Donor row per `idx` row: inside each key group (sorted, then shuffled by "<seed>:e2-diag-derange:<tag>") row
    k takes row k+1's state, cyclically, so no row of a group of >= 2 keeps its own. A one-row group maps to itself."""
    groups: dict = defaultdict(list)
    for i in idx:
        groups[keys[i]].append(i)
    rng = random.Random(f"{seed}:e2-diag-derange:{tag}")
    donor: dict[int, int] = {}
    for k in sorted(groups, key=str):
        g = sorted(groups[k])
        rng.shuffle(g)
        for a, b in zip(g, g[1:] + g[:1]):
            donor[a] = b
    return [donor[i] for i in idx]


def with_donors(X: torch.Tensor, idx: Sequence[int], donors: Sequence[int]) -> torch.Tensor:
    """X with the `idx` rows replaced by their donors' rows (the other rows untouched)."""
    Xs = X.clone()
    Xs[torch.as_tensor(list(idx))] = X[torch.as_tensor(list(donors))]
    return Xs


# ---------------------------------------------------------------- restricted readouts


def restricted_argmax(S: torch.Tensor, allowed: Sequence[Sequence[int] | None]) -> list[int]:
    """Per row the argmax of S over its allowed class indices (None: every class); -1 when the set is empty."""
    M = torch.zeros(S.shape, dtype=torch.bool)
    for r, a in enumerate(allowed):
        if a is None:
            M[r] = True
        elif len(a):
            M[r, torch.as_tensor(list(a))] = True
    j = S.float().masked_fill(~M, float("-inf")).argmax(-1)
    return [int(x) if bool(M[r].any()) else -1 for r, x in enumerate(j.tolist())]


def allowed_ix(classes: Sequence, per_row: Sequence[Sequence | None]) -> list[list[int] | None]:
    """Label sets -> class index sets (labels that are not classes dropped)."""
    cix = {c: j for j, c in enumerate(classes)}
    return [None if a is None else [cix[x] for x in a if x in cix] for a in per_row]


@dataclass
class LinearPath:
    mx: torch.Tensor
    sx: torch.Tensor
    classes: list
    fits: dict          # lam -> (W, b)
    iters: dict         # lam -> L-BFGS iterations
    max_iter: int

    def logits(self, X: torch.Tensor, lam) -> torch.Tensor:
        W, b = self.fits[lam]
        with torch.no_grad():
            return ((X.float().cpu() - self.mx) / self.sx) @ W + b

    @property
    def grid(self) -> list:
        return list(self.fits)


def fit_linear(X: torch.Tensor, labels: Sequence, tr: Sequence[int], lams: Sequence[float] = RUN2_LAMS,
               max_iter: int = ev.LBFGS["max_iter"]) -> LinearPath:
    """Run 2's probe protocol (`entity_vector.fit_logistic`: classes = the `tr` labels, fit-train standardisation,
    `logistic_path`) with every lambda's fit kept."""
    Xf = X.float().cpu()
    tr_l = list(tr)
    classes = sorted({labels[i] for i in tr_l}, key=str)
    cix = {c: j for j, c in enumerate(classes)}
    mx, sx = Xf[tr_l].mean(0), Xf[tr_l].std(0, unbiased=False) + 1e-6
    Z = (Xf - mx) / sx
    y = torch.tensor([cix.get(labels[i], -1) for i in range(len(labels))])
    path = ev.logistic_path(Z, y, len(classes), tr_l, lams, dict(ev.LBFGS, max_iter=max_iter))
    return LinearPath(mx, sx, classes, {k: (w, b) for k, (w, b, _) in path.items()},
                      {k: it for k, (_, _, it) in path.items()}, max_iter)


@dataclass
class MLPProbeConfig:
    hidden: int = 512
    dropout: float = 0.1
    lr: float = 1e-3
    batch: int = 256
    max_epochs: int = 200
    patience: int = 10


class _MLP(nn.Module):
    def __init__(self, d: int, c: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, c))

    def forward(self, z):
        return self.net(z)


@dataclass
class MLPPath:
    mx: torch.Tensor
    sx: torch.Tensor
    classes: list
    fits: dict          # weight decay -> state dict at the best fit-val epoch
    info: dict          # weight decay -> {"epochs", "best_epoch", "val_acc"}
    d: int
    cfg: dict

    def logits(self, X: torch.Tensor, wd) -> torch.Tensor:
        c = self.cfg
        net = _MLP(self.d, len(self.classes), c["hidden"], c["dropout"])
        net.load_state_dict(self.fits[wd])
        net.eval()
        with torch.no_grad():
            return net((X.float().cpu() - self.mx) / self.sx)

    @property
    def grid(self) -> list:
        return list(self.fits)


MASKED = -1e9   # the logit of a class outside a row's allowed set in a restricted cross-entropy


def _mask(allowed: Sequence[Sequence[int] | None], n_cls: int) -> torch.Tensor:
    """Allowed class index sets -> (n, n_cls) bool (None: every class)."""
    M = torch.zeros(len(allowed), n_cls, dtype=torch.bool)
    for r, a in enumerate(allowed):
        if a is None:
            M[r] = True
        elif len(a):
            M[r, torch.as_tensor(list(a))] = True
    return M


def _acc_ix(S: torch.Tensor, y: Sequence[int], allowed: Sequence | None) -> float:
    if not len(y):
        return 0.0
    pred = restricted_argmax(S, allowed) if allowed is not None else S.argmax(-1).tolist()
    return sum(int(p == t) for p, t in zip(pred, y)) / len(y)


def fit_mlp(X: torch.Tensor, labels: Sequence, tr: Sequence[int], va: Sequence[int], seed: int,
            wds: Sequence[float] = MLP_WDS, cfg: MLPProbeConfig | None = None,
            allowed_va: Sequence[Sequence | None] | None = None,
            allowed_tr: Sequence[Sequence] | None = None) -> MLPPath:
    """One network per weight decay on the `tr` rows (classes = their labels), full fp32 on CPU; each keeps the
    state of its best fit-val accuracy epoch (strict improvement; the `va` rows whose label is a class, restricted to
    `allowed_va` label sets when given) and stops after `patience` epochs without one. Deterministic per seed.
    `allowed_tr` (per `tr` row a label set holding its own label): the training cross-entropy is restricted to it
    (the protocol fix's group-restricted MLP)."""
    cfg = cfg or MLPProbeConfig()
    Xf = X.float().cpu()
    tr_l, va_l = list(tr), list(va)
    classes = sorted({labels[i] for i in tr_l}, key=str)
    cix = {c: j for j, c in enumerate(classes)}
    mx, sx = Xf[tr_l].mean(0), Xf[tr_l].std(0, unbiased=False) + 1e-6
    Z = (Xf - mx) / sx
    keep = [k for k, i in enumerate(va_l) if labels[i] in cix]
    va_s = [va_l[k] for k in keep]
    yv = [cix[labels[i]] for i in va_s]
    av = None if allowed_va is None else allowed_ix(classes, [allowed_va[k] for k in keep])
    zt = Z[tr_l]
    yt = torch.tensor([cix[labels[i]] for i in tr_l])
    mt = None if allowed_tr is None else _mask(allowed_ix(classes, allowed_tr), len(classes))
    fits, info = {}, {}
    for k, wd in enumerate(wds):
        torch.manual_seed(seed * 1000 + k)
        g = torch.Generator().manual_seed(seed * 1000 + k)
        net = _MLP(Z.shape[1], len(classes), cfg.hidden, cfg.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=wd)
        best, best_ep, best_sd, wait, ep = -1.0, -1, None, 0, 0
        for ep in range(cfg.max_epochs):
            net.train()
            perm = torch.randperm(len(tr_l), generator=g)
            for s in range(0, len(tr_l), cfg.batch):
                j = perm[s:s + cfg.batch]
                opt.zero_grad()
                out = net(zt[j])
                if mt is not None:
                    out = out.masked_fill(~mt[j], MASKED)
                nn.functional.cross_entropy(out, yt[j]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                acc = _acc_ix(net(Z[va_s]), yv, av) if va_s else 0.0
            if acc > best:
                best, best_ep, best_sd, wait = acc, ep, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        fits[wd] = best_sd
        info[wd] = {"epochs": ep + 1, "best_epoch": best_ep, "val_acc": best}
    return MLPPath(mx, sx, classes, fits, info, Z.shape[1], asdict(cfg))


# ---------------------------------------------------------------- selection and scoring


def predict(path: LinearPath | MLPPath, param, X: torch.Tensor, idx: Sequence[int],
            allowed: Sequence[Sequence | None] | None = None) -> list:
    """Labels predicted for the `idx` rows (None where a row's allowed set holds no class)."""
    idx = list(idx)
    if not idx:
        return []
    S = path.logits(X[torch.as_tensor(idx)], param)
    if allowed is None:
        return [path.classes[j] for j in S.argmax(-1).tolist()]
    j = restricted_argmax(S, allowed_ix(path.classes, allowed))
    return [None if x < 0 else path.classes[x] for x in j]


def accuracy(pred: Sequence, labels: Sequence, idx: Sequence[int]) -> float:
    return sum(int(p == labels[i]) for p, i in zip(pred, idx)) / max(1, len(idx))


def select(path: LinearPath | MLPPath, X: torch.Tensor, labels: Sequence, va: Sequence[int],
           allowed: Sequence[Sequence | None] | None = None) -> tuple:
    """-> (the grid value with the best accuracy on the `va` rows, accuracy per value). Ties go to the larger
    value. `allowed`: per `va` row its label set (conditional targets)."""
    acc = {p: accuracy(predict(path, p, X, va, allowed), labels, va) for p in path.grid}
    return max(acc, key=lambda p: (acc[p], p)), acc


# ---------------------------------------------------------------- reporting


def mean_range(xs: Sequence[float]) -> dict:
    xs = [float(x) for x in xs]
    return {"mean": round(sum(xs) / len(xs), 4), "range": [round(min(xs), 4), round(max(xs), 4)]} if xs else {}


def paired(ids: Sequence[str], subjects: Sequence[str], a: Sequence[float], b: Sequence[float],
           n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """a - b on the same rows (0/1 flags), person-clustered bootstrap (`diff_ci`): point and 95 % interval."""
    if not ids:
        return {"n": 0, "a": None, "b": None, "diff": None, "ci": None}
    A = [{"id": i, "keys": [s], "correct": float(x)} for i, s, x in zip(ids, subjects, a)]
    B = [{"id": i, "keys": [s], "correct": float(x)} for i, s, x in zip(ids, subjects, b)]
    r = diff_ci(A, B, n_boot=n_boot, seed=seed)
    return {"n": len(ids), "a": round(sum(a) / len(a), 4), "b": round(sum(b) / len(b), 4),
            "diff": round(r["mean"], 4), "ci": [round(r["lo"], 4), round(r["hi"], 4)]}


# ---------------------------------------------------------------- protocol fix (plan-adw-e2-protocol-fix)

CONTROL_MIN = 0.95                                           # the first-token control, on fit-val, every seed
R1_LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2)            # head-anchored flat readout (penalty toward A2's head)
R2_LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1)                 # group-restricted (conditional) readout
R3_KS = (3, 5, 8)                                            # pool entities with < k fit-train rows
R4_LAMS = (1e-1, 1.0, 1e1, 1e2)                              # run 2's flat readout, grid moved up
TIE_ORDER = ("R4", "R1", "R2", "R2-MLP", "R3")               # ties go to the earliest (owner, 2026-12-02)
OTHER = "__other__"


def masked_path(Z: torch.Tensor, y: torch.Tensor, n_cls: int, tr: Sequence[int], lams: Sequence[float],
                mask: torch.Tensor | None = None, W0: torch.Tensor | None = None,
                max_iter: int = 500) -> dict[float, tuple[torch.Tensor, torch.Tensor, int]]:
    """`entity_vector.logistic_path` with two options: `mask` ((len(tr), n_cls) bool) restricts each training row's
    cross-entropy to its allowed classes (the conditional logit), and `W0` ((d, n_cls)) is both the start and the
    centre of the penalty, lam * ||W - W0||^2 (an anchored fit; zero by default, which is run 2's protocol).
    Full-batch L-BFGS, run 2's tolerances, `max_iter`. -> lam -> (W, b, iterations)."""
    tr_l = list(tr)
    zt, yt = Z[tr_l], y[tr_l]
    W0 = torch.zeros(Z.shape[1], n_cls) if W0 is None else W0.float()
    out = {}
    for lam in lams:
        W = W0.clone().requires_grad_(True)
        b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, line_search_fn="strong_wolfe",
                                **dict(ev.LBFGS, max_iter=max_iter))

        def closure(W=W, b=b, opt=opt, lam=lam):
            opt.zero_grad()
            lg = zt @ W + b
            if mask is not None:
                lg = lg.masked_fill(~mask, MASKED)
            loss = nn.functional.cross_entropy(lg, yt) + lam * (W - W0).pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        out[lam] = (W.detach().clone(), b.detach().clone(), int(opt.state[opt._params[0]].get("n_iter", 0)))
    return out


def class_keys(classes: Sequence, key_of_label) -> list:
    """The group key (first token) of every class."""
    return [key_of_label(c) for c in classes]


def group_sets(classes: Sequence, ckeys: Sequence, row_keys: Sequence) -> list[list]:
    """Per row: the classes whose key equals the row's key (labels, not indices)."""
    by: dict = defaultdict(list)
    for c, k in zip(classes, ckeys):
        by[k].append(c)
    return [by.get(k, []) for k in row_keys]


def fit_conditional(X: torch.Tensor, labels: Sequence, keys: Sequence, key_of_label, tr: Sequence[int],
                    lams: Sequence[float] = R2_LAMS, max_iter: int = 500) -> LinearPath:
    """R2's second stage: classes = the `tr` labels; each training row's cross-entropy runs over the classes of its
    own (true) group only (`keys[i]`, e.g. the true first token); fit-train standardisation; run 2's L-BFGS.
    Rows whose group has one class add nothing and are left out. Read it with `predict(..., allowed=group_sets(...))`
    keyed on the first stage's group (A2's argmax first token)."""
    Xf = X.float().cpu()
    tr_l = list(tr)
    classes = sorted({labels[i] for i in tr_l}, key=str)
    cix = {c: j for j, c in enumerate(classes)}
    ck = class_keys(classes, key_of_label)
    sets = group_sets(classes, ck, [keys[i] for i in tr_l])
    keep = [k for k, s in enumerate(sets) if len(s) >= 2]
    tr_k = [tr_l[k] for k in keep]
    mask = _mask(allowed_ix(classes, [sets[k] for k in keep]), len(classes))
    mx, sx = Xf[tr_l].mean(0), Xf[tr_l].std(0, unbiased=False) + 1e-6
    Z = (Xf - mx) / sx
    y = torch.tensor([cix.get(labels[i], -1) for i in range(len(labels))])
    path = masked_path(Z, y, len(classes), tr_k, lams, mask=mask, max_iter=max_iter)
    return LinearPath(mx, sx, classes, {k: (w, b) for k, (w, b, _) in path.items()},
                      {k: it for k, (_, _, it) in path.items()}, max_iter)


def fit_anchored(X: torch.Tensor, labels: Sequence, tr: Sequence[int], head_row, lams: Sequence[float] = R1_LAMS,
                 max_iter: int = 500) -> LinearPath:
    """R1: a flat logistic over the `tr` labels on the RAW state (no standardisation), each class's weight column
    starting at, and penalised toward, `head_row(class)` (A2's tied head row of the class's first token), bias from
    zero. At large lam its logits are A2's head logits of the classes' first tokens."""
    Xf = X.float().cpu()
    tr_l = list(tr)
    classes = sorted({labels[i] for i in tr_l}, key=str)
    cix = {c: j for j, c in enumerate(classes)}
    W0 = torch.stack([torch.as_tensor(head_row(c)).float() for c in classes], 1)
    y = torch.tensor([cix.get(labels[i], -1) for i in range(len(labels))])
    path = masked_path(Xf, y, len(classes), tr_l, lams, W0=W0, max_iter=max_iter)
    d = Xf.shape[1]
    return LinearPath(torch.zeros(d), torch.ones(d), classes, {k: (w, b) for k, (w, b, _) in path.items()},
                      {k: it for k, (_, _, it) in path.items()}, max_iter)


def pool_labels(labels: Sequence, keys: Sequence, tr: Sequence[int], k: int) -> list:
    """R3: entities with < k rows among `tr` become (OTHER, key) - one pooled class per group - on every row."""
    cnt = Counter(labels[i] for i in tr)
    return [lab if cnt.get(lab, 0) >= k else (OTHER, key) for lab, key in zip(labels, keys)]


def is_other(label) -> bool:
    return isinstance(label, tuple) and len(label) == 2 and label[0] == OTHER


def implied_first(pred: Sequence, first_of) -> list:
    """The first token each predicted label implies (None for no prediction)."""
    return [None if p is None else first_of(p) for p in pred]


def choose(fitval: dict[str, float], eligible: dict[str, bool]) -> str | None:
    """The primary readout: the eligible candidate with the best mean fit-val identity accuracy (rounded to 4
    decimals); ties go to the earliest in `TIE_ORDER`. None when no candidate is eligible."""
    ok = [c for c in TIE_ORDER if eligible.get(c) and c in fitval]
    if not ok:
        return None
    best = max(round(fitval[c], 4) for c in ok)
    return next(c for c in ok if round(fitval[c], 4) == best)
