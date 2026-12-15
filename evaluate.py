"""Metrics. Minimal version: argmax predictions + leaderboard-style accuracy + cross-entropy.

Novelty scores, rejection thresholds, and temperature scaling get added here next.

Leaderboard definitions (reference/simple_cnn_demo.ipynb, last cell):
  super seen   = images whose true superclass is known (INCLUDES novel subclasses of known superclasses)
  super unseen = images whose true superclass is novel
  sub seen     = known superclass AND known subclass
  sub unseen   = true subclass is novel (includes all novel-superclass images)
"""
import torch
import torch.nn.functional as F

from data import N_SUPER, NOVEL_SUB, NOVEL_SUPER, SUPER_NAMES


def _acc(pred, y, mask):
    n = int(mask.sum())
    return None if n == 0 else round(100.0 * (pred[mask] == y[mask]).float().mean().item(), 2)


def leaderboard_metrics(super_pred, sub_pred, y_super, y_sub):
    """Accuracies (%) exactly as the leaderboard computes them. None = no images in that group."""
    everyone = torch.ones_like(y_super, dtype=torch.bool)
    seen_super = y_super != NOVEL_SUPER
    return {
        "super_overall": _acc(super_pred, y_super, everyone),
        "super_seen": _acc(super_pred, y_super, seen_super),
        "super_unseen": _acc(super_pred, y_super, ~seen_super),
        "sub_overall": _acc(sub_pred, y_sub, everyone),
        "sub_seen": _acc(sub_pred, y_sub, seen_super & (y_sub != NOVEL_SUB)),
        "sub_unseen": _acc(sub_pred, y_sub, y_sub == NOVEL_SUB),
    }


def per_superclass(super_pred, sub_pred, y_super, y_sub):
    """Super and sub accuracy broken down by true superclass (bird / dog / reptile)."""
    return {name: {"n": int((y_super == k).sum()),
                   "super_acc": _acc(super_pred, y_super, y_super == k),
                   "sub_acc": _acc(sub_pred, y_sub, y_super == k)}
            for k, name in enumerate(SUPER_NAMES)}


def known_class_ce(super_logits, sub_logits, y_super, y_sub):
    """Mean cross-entropy over images with known labels. Not the leaderboard CE (which uses hard labels and
    includes novel); this measures how well-calibrated the probabilities are on seen classes."""
    m = (y_super != NOVEL_SUPER) & (y_sub != NOVEL_SUB)
    return {"ce_super": round(F.cross_entropy(super_logits[m], y_super[m]).item(), 4),
            "ce_sub": round(F.cross_entropy(sub_logits[m], y_sub[m]).item(), 4)}


@torch.no_grad()
def evaluate_heads(heads, z, y_super, y_sub):
    """Argmax baseline: can never output 'novel' (that's what rejection will fix)."""
    super_logits, sub_logits = heads(z)
    super_pred, sub_pred = super_logits.argmax(1), sub_logits.argmax(1)
    return {**leaderboard_metrics(super_pred, sub_pred, y_super, y_sub),
            **known_class_ce(super_logits, sub_logits, y_super, y_sub),
            "per_superclass": per_superclass(super_pred, sub_pred, y_super, y_sub)}


# ======================================================================================================
# Novelty detection, rejection, and calibration (post-hoc: nothing here changes the trained heads)
# ======================================================================================================
#
# Every function below works on one "level" at a time (super head or sub head). Convention: a novelty score
# s(x) is a *known-ness* score -- HIGH means "looks like a training class", LOW means "probably novel".
# Rejection rule:  predict novel  iff  s(x) < tau.
#
# Scores (all three are computed for every run so they can be compared in the report):
#   msp       max_c softmax(l / T)_c                       (Hendrycks & Gimpel 2017)
#   energy    T * log sum_c exp(l_c / T)  (= -energy)      (Liu et al. 2020)
#   centroid  max_c cos(z_std, mu_c)  with mu_c the mean standardized training feature of class c
#
# Two-level rule (CLAUDE.md): if s_super < tau_super -> super = novel AND sub = novel;
#                             else super = argmax, and if s_sub < tau_sub -> sub = novel.
#
# Probability for the novel class (used for cross-entropy):
#   p_novel(x) = sigmoid((tau - s(x)) / t),   p(c | x) = (1 - p_novel(x)) * softmax(l / T)_c   for known c.

import numpy as np

SCORES = ("msp", "energy", "centroid")


def fit_temperature(logits, y, iters=200):
    """Temperature scaling (Guo et al. 2017): the single scalar T > 0 minimizing NLL of softmax(logits / T).
    Optimizes log T so T stays positive. Argmax predictions are unchanged by T; only confidence changes."""
    if len(y) == 0:
        return 1.0
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def class_centroids(z_std, y, n_classes):
    """Unit-norm mean feature per class (rows for classes with no training images are zero -> never nearest)."""
    c = torch.zeros(n_classes, z_std.shape[1])
    for k in range(n_classes):
        m = y == k
        if m.any():
            c[k] = F.normalize(z_std[m].mean(0), dim=0)
    return c


def novelty_score(kind, logits, T=1.0, z_std=None, centroids=None):
    if kind == "msp":
        return F.softmax(logits / T, dim=1).max(1).values
    if kind == "energy":
        return T * torch.logsumexp(logits / T, dim=1)
    if kind == "centroid":
        return (F.normalize(z_std, dim=1) @ centroids.T).max(1).values
    raise ValueError(kind)


def auroc(score, is_novel):
    """P(score of a random known image > score of a random novel image); ties count 1/2. None if a group is empty.
    0.5 = the score can't tell novel from known at all, 1.0 = perfect separation. Threshold-free, so it compares
    scores fairly before any tau is chosen."""
    from sklearn.metrics import roc_auc_score
    if is_novel.all() or not is_novel.any():
        return None
    return round(float(roc_auc_score((~is_novel).numpy(), score.double().numpy())), 4)


def choose_tau(score, is_novel, correct_if_kept, w_seen=0.5, fallback_q=0.0):
    """Pick tau maximizing  w_seen * acc(known) + (1 - w_seen) * acc(novel)  on validation, where
         acc(known) = fraction of known images that are kept (s >= tau) AND classified correctly,
         acc(novel) = fraction of novel images that are rejected (s < tau).
    If validation has no novel images, the objective is undefined: fall back to the fallback_q quantile of the
    known scores (fallback_q = 0 -> reject nothing)."""
    if is_novel.all():
        return -float("inf")
    if not is_novel.any():
        return float(torch.quantile(score[~is_novel].float(), fallback_q)) - 1e-6 if fallback_q > 0 else -float("inf")
    cands = torch.unique(score)
    cands = torch.cat([cands, cands.max().unsqueeze(0) + 1])  # tau above everything = reject all
    # vectorized over candidates: (C, N) keep matrix would be big for N~3k, C~3k -> chunk it
    best, best_tau = -1.0, -float("inf")
    for chunk in cands.split(512):
        keep = score.unsqueeze(0) >= chunk.unsqueeze(1)
        acc_k = (keep[:, ~is_novel] & correct_if_kept[~is_novel]).float().mean(1)
        acc_n = (~keep[:, is_novel]).float().mean(1)
        obj = w_seen * acc_k + (1 - w_seen) * acc_n
        i = int(obj.argmax())
        if obj[i] > best:
            best, best_tau = float(obj[i]), float(chunk[i])
    return best_tau


def fit_novel_scale(score, tau, is_novel, probs_known, y):
    """Choose t in p_novel = sigmoid((tau - s) / t) minimizing cross-entropy on val (grid search, log-spaced in
    units of the score's spread). Returns t (a positive float)."""
    spread = float(score.std()) + 1e-6
    tau_eff = tau if np.isfinite(tau) else float(score.min()) - 3 * spread
    best_t, best_ce = spread, float("inf")
    for t in spread * np.logspace(-3, 1, 41):
        p = full_probs(score, tau_eff, t, probs_known)
        ce = novel_aware_ce(p, y, is_novel)
        if ce < best_ce:
            best_t, best_ce = float(t), ce
    return best_t


def full_probs(score, tau, t, probs_known):
    """(N, K+1) probabilities: K known classes scaled by (1 - p_novel), last column = p_novel."""
    if not np.isfinite(tau):
        p_novel = torch.full((len(score),), 1e-4)
    else:
        p_novel = torch.sigmoid((tau - score) / t)
    p_novel = p_novel.clamp(1e-4, 1 - 1e-4)
    return torch.cat([(1 - p_novel).unsqueeze(1) * probs_known, p_novel.unsqueeze(1)], dim=1)


def novel_aware_ce(p, y, is_novel):
    """Mean -log p(true class); novel images' true class is the last column."""
    idx = torch.where(is_novel, torch.full_like(y, p.shape[1] - 1), y.clamp_min(0))
    return float(-torch.log(p[torch.arange(len(y)), idx].clamp_min(1e-12)).mean())


class PostHoc:
    """Everything fit on validation to turn two heads into leaderboard predictions (with 'novel') + probabilities.

    fit() learns, per level: temperature T, rejection threshold tau, novel-probability scale t.
    predict() applies the two-level rule; optionally ("consistent") restricts the subclass argmax to children of
    the predicted superclass, so we never output e.g. super = dog, sub = iguana.
    """

    def __init__(self, score="energy", w_seen_super=0.5, w_seen_sub=0.5, consistent=True,
                 super_fallback_q=0.0, sub_fallback_q=0.0):
        self.score, self.consistent = score, consistent
        self.w = {"super": w_seen_super, "sub": w_seen_sub}
        self.fallback_q = {"super": super_fallback_q, "sub": sub_fallback_q}
        self.params = {}

    def _scores(self, level, logits, z_std, ctx):
        T = self.params.get(level, {}).get("T", 1.0)
        return novelty_score(self.score, logits, T, z_std, ctx["centroids_" + level])

    def _sub_logits(self, sub_logits, super_pred, ctx):
        if not self.consistent:
            return sub_logits
        s2s = ctx["sub_to_super"][: sub_logits.shape[1]]
        allowed = s2s.unsqueeze(0) == super_pred.unsqueeze(1)          # (N, 87)
        allowed[super_pred == NOVEL_SUPER] = True                       # rejected anyway
        return sub_logits.masked_fill(~allowed, -1e9)

    def fit(self, sup_l, sub_l, z_std, y_super, y_sub, ctx):
        known_sup = y_super != NOVEL_SUPER
        known_sub = y_sub != NOVEL_SUB
        # 1. temperatures, on images whose class the head actually knows
        T_sup = fit_temperature(sup_l[known_sup], y_super[known_sup])
        T_sub = fit_temperature(sub_l[known_sub], y_sub[known_sub])
        self.params = {"super": {"T": T_sup}, "sub": {"T": T_sub}}
        # 2. super threshold: novel = novel superclass
        s_sup = self._scores("super", sup_l, z_std, ctx)
        correct_sup = sup_l.argmax(1) == y_super
        tau_sup = choose_tau(s_sup, ~known_sup, correct_sup, self.w["super"], self.fallback_q["super"])
        # 3. sub threshold, on images that survive the super rejection (the two-level rule)
        kept = s_sup >= tau_sup
        sup_pred = torch.where(kept, sup_l.argmax(1), torch.full_like(y_super, NOVEL_SUPER))
        s_sub = self._scores("sub", sub_l, z_std, ctx)
        correct_sub = self._sub_logits(sub_l, sup_pred, ctx).argmax(1) == y_sub
        tau_sub = choose_tau(s_sub[kept], ~known_sub[kept], correct_sub[kept], self.w["sub"], self.fallback_q["sub"])
        # 4. novel-probability scales
        p_sup = F.softmax(sup_l / T_sup, 1)
        p_sub = F.softmax(sub_l / T_sub, 1)
        t_sup = fit_novel_scale(s_sup, tau_sup, ~known_sup, p_sup, y_super)
        t_sub = fit_novel_scale(s_sub, tau_sub, ~known_sub, p_sub, y_sub)
        self.params["super"].update(tau=tau_sup, t=t_sup)
        self.params["sub"].update(tau=tau_sub, t=t_sub)
        return self

    @torch.no_grad()
    def predict(self, sup_l, sub_l, z_std, ctx):
        """Returns super_pred (N,) in 0..3, sub_pred (N,) in 0..87, p_super (N,4), p_sub (N,88)."""
        ps, pb = self.params["super"], self.params["sub"]
        s_sup = self._scores("super", sup_l, z_std, ctx)
        s_sub = self._scores("sub", sub_l, z_std, ctx)
        rej_sup = s_sup < ps["tau"]
        super_pred = torch.where(rej_sup, torch.full_like(s_sup, NOVEL_SUPER, dtype=torch.long), sup_l.argmax(1))
        sub_pred = self._sub_logits(sub_l, super_pred, ctx).argmax(1)
        sub_pred = torch.where(rej_sup | (s_sub < pb["tau"]), torch.full_like(sub_pred, NOVEL_SUB), sub_pred)
        p_super = full_probs(s_sup, ps["tau"], ps["t"], F.softmax(sup_l / ps["T"], 1))
        p_sub = full_probs(s_sub, pb["tau"], pb["t"], F.softmax(sub_l / pb["T"], 1))
        # hierarchy: if the image is a novel superclass, it is also a novel subclass
        p_sub_novel = 1 - (1 - p_sub[:, -1]) * (1 - p_super[:, -1])
        p_sub = torch.cat([p_sub[:, :-1] * ((1 - p_sub_novel) / (1 - p_sub[:, -1])).unsqueeze(1),
                           p_sub_novel.unsqueeze(1)], 1)
        return super_pred, sub_pred, p_super, p_sub

    def state(self):
        return {"score": self.score, "consistent": self.consistent, "w_seen": self.w, "params": self.params}


def make_context(heads, z_train, y_super_train, y_sub_train, sub_to_super):
    """Per-run constants needed by the scores: class centroids (from *training* features only) + hierarchy map."""
    with torch.no_grad():
        z_std = (z_train - heads.mu) / heads.sigma
    return {"centroids_super": class_centroids(z_std, y_super_train, NOVEL_SUPER),
            "centroids_sub": class_centroids(z_std, y_sub_train, NOVEL_SUB),
            "sub_to_super": torch.as_tensor(sub_to_super, dtype=torch.long)}


def posthoc_metrics(super_pred, sub_pred, p_super, p_sub, y_super, y_sub):
    m = leaderboard_metrics(super_pred, sub_pred, y_super, y_sub)
    m["ce_super_novel_aware"] = round(novel_aware_ce(p_super, y_super, y_super == NOVEL_SUPER), 4)
    m["ce_sub_novel_aware"] = round(novel_aware_ce(p_sub, y_sub, y_sub == NOVEL_SUB), 4)
    # leaderboard-style "overall" re-weighted to the test-set composition inferred from the baseline's numbers
    # (~21% seen sub, ~51% novel sub of a known super, ~28% novel super; see README). None if a group is missing.
    m["est_test_sub_overall"] = _reweight(sub_pred, y_sub, y_super)
    return m


def _reweight(sub_pred, y_sub, y_super, pri=(0.21, 0.51, 0.28)):
    groups = [(y_super != NOVEL_SUPER) & (y_sub != NOVEL_SUB),
              (y_super != NOVEL_SUPER) & (y_sub == NOVEL_SUB),
              y_super == NOVEL_SUPER]
    accs, ws = [], []
    for g, w in zip(groups, pri):
        if g.any():
            accs.append((sub_pred[g] == y_sub[g]).float().mean().item())
            ws.append(w)
    return round(100 * sum(a * w for a, w in zip(accs, ws)) / sum(ws), 2) if ws else None


@torch.no_grad()
def novelty_report(heads, z_val, y_super, y_sub, ctx, seed=0, **posthoc_kwargs):
    """For each score: AUROCs + leaderboard metrics under 2-fold *cross-fitting* on val (fit T/tau/t on one half,
    measure on the other, then swap), so the reported numbers aren't tuned on the images they're measured on.
    Also returns PostHoc objects fit on ALL of val, which are what a submission should use."""
    sup_l, sub_l = heads(z_val)
    z_std = (z_val - heads.mu) / heads.sigma
    g = torch.Generator().manual_seed(seed)
    fold = torch.randperm(len(z_val), generator=g) % 2 == 0
    report, fitted = {}, {}
    for score in SCORES:
        out = {}
        kw = dict(posthoc_kwargs)
        if isinstance(kw.get("super_fallback_q"), dict):       # per-score quantile (e.g. from LOSO runs)
            kw["super_fallback_q"] = kw["super_fallback_q"][score]
        ph_all = PostHoc(score, **kw).fit(sup_l, sub_l, z_std, y_super, y_sub, ctx)
        s_sup = novelty_score(score, sup_l, ph_all.params["super"]["T"], z_std, ctx["centroids_super"])
        s_sub = novelty_score(score, sub_l, ph_all.params["sub"]["T"], z_std, ctx["centroids_sub"])
        known_sup = y_super != NOVEL_SUPER
        out["auroc_super"] = auroc(s_sup, ~known_sup)
        out["auroc_sub_within_known_super"] = auroc(s_sub[known_sup], (y_sub == NOVEL_SUB)[known_sup])
        preds = [torch.empty(len(z_val), dtype=torch.long) for _ in range(2)]
        probs = [torch.empty(len(z_val), N_SUPER + 1), torch.empty(len(z_val), NOVEL_SUB + 1)]
        for f in (fold, ~fold):
            ph = PostHoc(score, **kw).fit(sup_l[~f], sub_l[~f], z_std[~f], y_super[~f], y_sub[~f], ctx)
            sp, bp, ps, pb = ph.predict(sup_l[f], sub_l[f], z_std[f], ctx)
            preds[0][f], preds[1][f], probs[0][f], probs[1][f] = sp, bp, ps, pb
        out["crossfit"] = posthoc_metrics(preds[0], preds[1], probs[0], probs[1], y_super, y_sub)
        out["fit_on_all_val"] = ph_all.state()
        report[score], fitted[score] = out, ph_all
    return report, fitted
