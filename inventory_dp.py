"""
Шаг 1 проекта: дискретная задача управления запасами.
Точное DP (minimax / stochastic / entropic) + soft DP + оценка политик + датасет.
Запуск:  python inventory_dp.py
"""
from dataclasses import dataclass, asdict
import numpy as np


# ----------------------------- модель -------------------------------------
@dataclass(frozen=True)
class Config:
    T: int = 20
    I_min: int = -20
    I_max: int = 100
    Q_max: int = 20
    d_max: int = 15
    c_h: float = 1.0
    c_s: float = 5.0
    c_o: float = 2.0
    lam: float = 5.0
    terminal: float = 0.0


class Model:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.states = np.arange(cfg.I_min, cfg.I_max + 1)
        self.actions = np.arange(cfg.Q_max + 1)
        self.demands = np.arange(cfg.d_max + 1)
        self.nS, self.nA, self.nD = len(self.states), len(self.actions), len(self.demands)

        I = self.states[:, None, None]
        q = self.actions[None, :, None]
        d = self.demands[None, None, :]

        nxt = np.clip(I + q - d, cfg.I_min, cfg.I_max)
        self.idx = (nxt - cfg.I_min).astype(np.int64)              # (nS,nA,nD)
        self.cost = (cfg.c_o * q
                     + cfg.c_h * np.maximum(nxt, 0)
                     + cfg.c_s * np.maximum(-nxt, 0))              # (nS,nA,nD)
        self.feasible = (self.states[:, None] + self.actions[None, :] <= cfg.I_max)

        p = np.empty(self.nD)                                      # усечённый Пуассон
        p[0] = np.exp(-cfg.lam)
        for k in range(1, self.nD):
            p[k] = p[k - 1] * cfg.lam / k
        self.p = p / p.sum()


# ------------------------- мягкие операторы --------------------------------
def _lse(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def softmin(z, tau, axis):
    return z.min(axis=axis) if tau <= 0 else -tau * _lse(-z / tau, axis)


def softmax_tau(z, tau, axis):
    return z.max(axis=axis) if tau <= 0 else tau * _lse(z / tau, axis)


def entropic(z, p, tau, axis):
    """tau*log E exp(z/tau): tau->0 даёт E[z], tau->inf даёт max z."""
    if tau <= 1e-12:
        return (z * p).sum(axis=axis)
    with np.errstate(divide="ignore"):
        logp = np.where(p > 0, np.log(p), -np.inf)
    return tau * _lse(logp + z / tau, axis)


# ------------------------------ DP -----------------------------------------
def solve(model: Model, mode="minimax", tau=0.0, risk_tau=None):
    """
    mode: 'minimax' | 'stochastic' | 'entropic'
    tau:      температура мягкого min по действиям (0 = жёсткий argmin)
    risk_tau: температура природы (minimax) или энтропийного риска (entropic)
    Возвращает V (T+1,nS), Q (T,nS,nA), policy (T,nS), probs (T,nS,nA)
    """
    cfg, nS, nA = model.cfg, model.nS, model.nA
    tau_nat = tau if risk_tau is None else risk_tau

    V = np.zeros((cfg.T + 1, nS))
    V[cfg.T] = cfg.terminal
    Q = np.zeros((cfg.T, nS, nA))
    policy = np.zeros((cfg.T, nS), dtype=np.int64)
    probs = np.zeros((cfg.T, nS, nA))

    for t in range(cfg.T - 1, -1, -1):
        Z = model.cost + V[t + 1][model.idx]                       # (nS,nA,nD)
        if mode == "minimax":
            A = softmax_tau(Z, tau_nat, axis=2)
        elif mode == "stochastic":
            A = (Z * model.p).sum(axis=2)
        elif mode == "entropic":
            A = entropic(Z, model.p, 1.0 if risk_tau is None else risk_tau, axis=2)
        else:
            raise ValueError(mode)

        A = np.where(model.feasible, A, np.inf)
        Q[t] = A
        V[t] = softmin(A, tau, axis=1)
        policy[t] = np.argmin(A, axis=1)

        if tau > 0:
            w = np.exp(-(A - V[t][:, None]) / tau)
            probs[t] = w / w.sum(axis=1, keepdims=True)
        else:
            probs[t] = np.eye(nA)[policy[t]]
    return V, Q, policy, probs


# --------------------- оценка фиксированной политики -----------------------
def evaluate(model: Model, policy, mode="expected", risk_tau=1.0):
    """Точная (не Монте-Карло) стоимость политики из каждого начального состояния."""
    cfg, nS = model.cfg, model.nS
    rows = np.arange(nS)
    W = np.full(nS, cfg.terminal, dtype=float)
    for t in range(cfg.T - 1, -1, -1):
        a = policy[t]
        Z = model.cost[rows, a, :] + W[model.idx[rows, a, :]]      # (nS,nD)
        if mode == "expected":
            W = (Z * model.p).sum(axis=1)
        elif mode == "worst":
            W = Z.max(axis=1)
        elif mode == "entropic":
            W = entropic(Z, model.p, risk_tau, axis=1)
        else:
            raise ValueError(mode)
    return W


def simulate(model: Model, policy, n_ep=5000, I0=0, seed=0):
    """Монте-Карло-прогон среды (векторизован по эпизодам)."""
    cfg = model.cfg
    rng = np.random.default_rng(seed)
    D = rng.choice(model.nD, size=(n_ep, cfg.T), p=model.p)
    i = np.full(n_ep, I0 - cfg.I_min)
    total = np.zeros(n_ep)
    hold = short = ordered = 0.0
    boundary = 0
    for t in range(cfg.T):
        q = policy[t][i]
        d = D[:, t]
        nxt = model.idx[i, q, d]
        s = model.states[nxt]
        total += model.cost[i, q, d]
        hold += np.maximum(s, 0).sum()
        short += np.maximum(-s, 0).sum()
        ordered += q.sum()
        boundary += int(((nxt == 0) | (nxt == model.nS - 1)).sum())
        i = nxt
    return dict(mean_cost=total.mean(), std_cost=total.std(),
                holding=hold / n_ep, shortage=short / n_ep,
                ordered=ordered / n_ep, boundary_hits=boundary / (n_ep * cfg.T))


# --------------------------- базовые политики ------------------------------
def base_stock(model: Model, S):
    q = np.clip(S - model.states, 0, model.cfg.Q_max)
    return np.tile(q, (model.cfg.T, 1))


def random_policy(model: Model, seed=0):
    rng = np.random.default_rng(seed)
    cnt = model.feasible.sum(axis=1)          # (nS,) допустимых действий в каждом состоянии
    base = rng.integers(0, cnt)               # (nS,) случайное допустимое действие
    return np.tile(base, (model.cfg.T, 1))    # (T, nS)


def best_base_stock(model: Model, mode="expected"):
    i0 = 0 - model.cfg.I_min
    scores = [(evaluate(model, base_stock(model, S), mode)[i0], S)
              for S in range(0, model.cfg.I_max + 1)]
    cost, S = min(scores)
    return S, cost


# ------------------------------ датасет ------------------------------------
def make_dataset(model: Model, mode="stochastic", tau=0.5):
    Vh, Qh, polh, _ = solve(model, mode=mode, tau=0.0)
    Vs, Qs, _, Ps = solve(model, mode=mode, tau=tau)
    t = np.repeat(np.arange(model.cfg.T), model.nS)
    I = np.tile(model.states, model.cfg.T)
    return dict(t=t, I=I,
                V_hard=Vh[:model.cfg.T].ravel(),
                q_hard=polh.ravel(),
                Q_hard=Qh.reshape(-1, model.nA),
                V_soft=Vs[:model.cfg.T].ravel(),
                P_soft=Ps.reshape(-1, model.nA),
                states=model.states, actions=model.actions, tau=tau,
                config=np.array([str(asdict(model.cfg))]))


# ------------------------------ эксперименты -------------------------------
def main():
    cfg = Config()
    m = Model(cfg)
    i0 = 0 - cfg.I_min
    bound_coef = cfg.T * (np.log(m.nA) + np.log(m.nD))

    print(f"Состояний: {m.nS}, действий: {m.nA}, спрос: {m.nD}, T={cfg.T}")
    print(f"Теоретическая оценка: ||V^tau - V||_inf <= {bound_coef:.2f} * tau\n")

    # (A) сходимость soft DP -> hard DP при tau -> 0
    Vh, _, polh, _ = solve(m, mode="minimax", tau=0.0)
    print("=== (A) Минимакс: сходимость мягкой версии ===")
    print(f"{'tau':>7} {'max|dV|':>12} {'оценка':>12} {'совп.действий,%':>17} {'worst-стоимость':>17}")
    for tau in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]:
        Vs, _, pols, _ = solve(m, mode="minimax", tau=tau)
        err = np.abs(Vs[0] - Vh[0]).max()
        match = 100.0 * (pols == polh).mean()
        wc = evaluate(m, pols, "worst")[i0]
        print(f"{tau:7.2f} {err:12.4f} {bound_coef*tau:12.2f} {match:17.2f} {wc:17.3f}")

    # (B) сравнение методов
    print("\n=== (B) Сравнение политик (старт I0=0) ===")
    _, _, pol_stoch, _ = solve(m, mode="stochastic", tau=0.0)
    _, _, pol_soft, _ = solve(m, mode="stochastic", tau=0.5)
    _, _, pol_ent, _ = solve(m, mode="entropic", tau=0.0, risk_tau=2.0)
    S_exp, _ = best_base_stock(m, "expected")
    S_wcs, _ = best_base_stock(m, "worst")

    methods = {
        "random":            random_policy(m),
        f"base-stock S={S_exp}": base_stock(m, S_exp),
        f"base-stock S={S_wcs}": base_stock(m, S_wcs),
        "DP stochastic":     pol_stoch,
        "DP minimax":        polh,
        "DP entropic b=0.5": pol_ent,
        "soft DP tau=0.5":   pol_soft,
    }
    print(f"{'метод':>22} {'E[затраты]':>12} {'worst-case':>12} {'MC mean':>10} {'MC std':>9}")
    for name, pol in methods.items():
        e = evaluate(m, pol, "expected")[i0]
        w = evaluate(m, pol, "worst")[i0]
        mc = simulate(m, pol, n_ep=5000, I0=0)
        print(f"{name:>22} {e:12.3f} {w:12.3f} {mc['mean_cost']:10.3f} {mc['std_cost']:9.3f}")

    # (C) структурная проверка: есть ли base-stock-структура у оптимума
    y = m.states[None, :] + pol_stoch
    print("\n=== (C) Структура оптимальной политики (stochastic) ===")
    for t in [0, 5, 10, 15, 19]:
        core = (m.states >= -5) & (m.states <= 60)
        vals, cnts = np.unique(y[t][core], return_counts=True)
        print(f"t={t:2d}: modal order-up-to S={vals[cnts.argmax()]:3d}, "
              f"доля состояний с ним {cnts.max()/core.sum():.2f}")

    mc = simulate(m, pol_stoch, n_ep=5000)
    print(f"\nДиагностика среды: {mc}")

    ds = make_dataset(m, mode="stochastic", tau=0.5)
    np.savez_compressed("dp_dataset.npz", **ds)
    print(f"\nДатасет сохранён: dp_dataset.npz, примеров = {len(ds['t'])}")


if __name__ == "__main__":
    main()