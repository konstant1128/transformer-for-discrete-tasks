"""
Шаг 2 проекта: задача ДП как развёрнутая сеть Хопфилда.

Показываем:
1. мягкий оператор Беллмана = дифференцируемый слой;
2. ДП = развёрнутый во времени вычислительный граф;
3. через граф текут градиенты по параметрам (ценам).

Запуск:  python soft_hopfield.py
Зависимости: numpy, torch.
"""
import numpy as np
import torch
import torch.nn as nn

from inventory_dp import Config, Model, solve


# ----------------------- мягкие операторы на torch -------------------------
def _softmin(z, tau, dim):
    return z.min(dim=dim).values if tau <= 0 else -tau * torch.logsumexp(-z / tau, dim=dim)


def _softmax_tau(z, tau, dim):
    return z.max(dim=dim).values if tau <= 0 else tau * torch.logsumexp(z / tau, dim=dim)


# ----------------------------- один шаг ДП ---------------------------------
class SoftBellmanStep(nn.Module):
    """Один шаг мягкого ДП: из оценки будущего делает оценку текущего шага."""

    def __init__(self, idx, feasible, p, mode, tau_action, tau_nature):
        super().__init__()
        self.register_buffer('idx', idx)            # (nS,nA,nD) long
        self.register_buffer('feasible', feasible)  # (nS,nA) bool
        self.register_buffer('p', p)                # (nD,)
        self.mode = mode
        self.tau_action = tau_action
        self.tau_nature = tau_nature

    def forward(self, V_next, cost):
        Z = cost + V_next[self.idx]                  # (nS,nA,nD)
        if self.mode == 'minimax':
            A = _softmax_tau(Z, self.tau_nature, dim=2)
        elif self.mode == 'stochastic':
            A = (Z * self.p).sum(dim=2)
        else:
            raise ValueError(self.mode)
        A = torch.where(self.feasible, A,
                        torch.full_like(A, float('inf')))
        V_t = _softmin(A, self.tau_action, dim=1)    # (nS,)
        return V_t, A


# ---------------------- развёрнутая сеть Хопфилда --------------------------
class SoftHopfieldNet(nn.Module):
    """Применяет шаг ДП от терминального условия к начальному."""

    def __init__(self, cfg, mode='minimax', tau=0.5):
        super().__init__()
        self.cfg = cfg
        m = Model(cfg)
        self.nS = m.nS

        # параметры, по которым потом можно пускать градиент
        self.c_o = nn.Parameter(torch.tensor(cfg.c_o))
        self.c_h = nn.Parameter(torch.tensor(cfg.c_h))
        self.c_s = nn.Parameter(torch.tensor(cfg.c_s))

        # буферы для стоимости
        actions = torch.tensor(m.actions, dtype=torch.float32)
        states = torch.tensor(m.states, dtype=torch.float32)
        idx = torch.tensor(m.idx, dtype=torch.long)
        self.register_buffer('idx', idx)
        self.register_buffer('q_vals', actions[None, :, None])       # (1,nA,1)
        self.register_buffer('nxt_states', states[idx])              # (nS,nA,nD)

        feasible = torch.tensor(m.feasible, dtype=torch.bool)
        p = torch.tensor(m.p, dtype=torch.float32)
        self.steps = nn.ModuleList([
            SoftBellmanStep(idx, feasible, p, mode, tau, tau)
            for _ in range(cfg.T)
        ])

    def _cost(self):
        return (self.c_o * self.q_vals
                + self.c_h * self.nxt_states.clamp(min=0)
                + self.c_s * (-self.nxt_states).clamp(min=0))

    def forward(self, V_T):
        cost = self._cost()
        V = V_T
        V_list, Q_list = [], []
        
        # Идём от T-1 до 0 (reversed)
        for step in reversed(self.steps):
            V, A = step(V, cost)
            V_list.append(V)
            Q_list.append(A)
        
        # Разворачиваем, чтобы V_list[0] соответствовало t=0
        V_list.reverse()
        Q_list.reverse()
        
        # ИСПРАВЛЕНИЕ: Собираем итоговый тензор: [V_0, V_1, ..., V_{T-1}, V_T]
        V_all = torch.stack(V_list + [V_T], dim=0)   # (T+1, nS)
        Q_all = torch.stack(Q_list, dim=0)           # (T, nS, nA)
        policy = Q_all.argmin(dim=2)
        return V_all, Q_all, policy


# --------------------------- проверки --------------------------------------
def check_against_numpy(mode='minimax', tau=0.5):
    """Развёрнутая сеть должна воспроизвести dp_soft из inventory_dp."""
    cfg = Config()
    net = SoftHopfieldNet(cfg, mode=mode, tau=tau)
    V_T = torch.full((net.nS,), cfg.terminal, dtype=torch.float32)
    
    print(f"\n=== mode={mode}, tau={tau} ===")
    V_torch, Q_torch, pol_torch = net(V_T)
    V_np, Q_np, pol_np, _ = solve(Model(cfg), mode=mode, tau=tau)
    
    print(f"V_torch[0] (начало):    min={V_torch[0].min().item():8.4f}, max={V_torch[0].max().item():8.4f}")
    print(f"V_np[0]    (начало):    min={V_np[0].min():8.4f}, max={V_np[0].max():8.4f}")
    print(f"V_torch[T] (терминал):  min={V_torch[cfg.T].min().item():8.4f}, max={V_torch[cfg.T].max().item():8.4f}")
    print(f"V_np[T]    (терминал):  min={V_np[cfg.T].min():8.4f}, max={V_np[cfg.T].max():8.4f}")
    
    dV = np.abs(V_torch.detach().numpy() - V_np).max()
    dPol = int((pol_torch.numpy() != pol_np).sum())
    print(f"max|dV|={dV:.2e}, расхождений в политике={dPol}/{pol_np.size}")


def demo_gradients():
    """Показываем, что градиенты текут по ценам через всю развёрнутую сеть."""
    cfg = Config()
    net = SoftHopfieldNet(cfg, mode='minimax', tau=0.5)
    V_T = torch.full((net.nS,), cfg.terminal, dtype=torch.float32)
    V_all, _, _ = net(V_T)
    
    # Теперь V_all[0] - это начальное состояние (t=0), которое зависит от цен!
    loss = V_all[0].mean()          
    loss.backward()
    
    print(f"\nloss (средняя стоимость в начале) = {loss.item():.4f}")
    for name, prm in [('c_o', net.c_o), ('c_h', net.c_h), ('c_s', net.c_s)]:
        g = prm.grad.item() if prm.grad is not None else float('nan')
        print(f"d(loss)/d({name}) = {g:.6f}")


if __name__ == "__main__":
    for mode in ['minimax', 'stochastic']:
        for tau in [0.0, 0.5]:
            check_against_numpy(mode, tau)
    demo_gradients()