import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from inventory_dp import (Config, Model, solve, simulate, evaluate,
                          base_stock, best_base_stock)


# модель
class InventoryMLP(nn.Module):
    """MLP с двумя головами: политика (softmax по действиям) и ценность."""

    def __init__(self, n_actions=21, hidden=128, n_layers=3):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


# данные 
def load_dataset(path="dp_dataset.npz"):
    d = np.load(path, allow_pickle=True)
    cfg = Config()
    m = Model(cfg)

    t = d['t'].astype(np.float32)
    I = d['I'].astype(np.float32)

    # нормализация входов в [0, 1]
    I_norm = (I - cfg.I_min) / (cfg.I_max - cfg.I_min)
    t_norm = t / max(cfg.T - 1, 1)
    X = np.stack([I_norm, t_norm], axis=1)

    P_soft = d['P_soft'].astype(np.float32)    # (N, nA) гиббсовское распределение
    V_soft = d['V_soft'].astype(np.float32)    # (N,)
    q_hard = d['q_hard'].astype(np.int64)      # (N,)

    v_mean, v_std = float(V_soft.mean()), float(V_soft.std())
    V_norm = (V_soft - v_mean) / v_std

    return (torch.tensor(X), torch.tensor(P_soft),
            torch.tensor(V_norm), torch.tensor(q_hard),
            v_mean, v_std, m, cfg)


# обучение 
def train(X, P_soft, V_norm, epochs=300, lr=1e-3, batch_size=256, alpha=1.0):
    n = len(X)
    perm = torch.randperm(n)
    n_val = max(n // 5, 1)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_dl = DataLoader(TensorDataset(X[train_idx], P_soft[train_idx], V_norm[train_idx]),
                          batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(TensorDataset(X[val_idx], P_soft[val_idx], V_norm[val_idx]),
                        batch_size=batch_size)

    net = InventoryMLP(n_actions=P_soft.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val, best_state = float('inf'), None
    for epoch in range(epochs):
        net.train()
        tr_loss = 0.0
        for xb, pb, vb in train_dl:
            logits, value = net(xb)
            pol_loss = -(pb * F.log_softmax(logits, dim=1)).sum(1).mean()
            val_loss = F.mse_loss(value, vb)
            loss = pol_loss + alpha * val_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_idx)

        net.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for xb, pb, vb in val_dl:
                logits, value = net(xb)
                pol_loss = -(pb * F.log_softmax(logits, dim=1)).sum(1).mean()
                val_loss = F.mse_loss(value, vb)
                vl_loss += (pol_loss + alpha * val_loss).item() * len(xb)
        vl_loss /= len(val_idx)
        sched.step()

        if vl_loss < best_val:
            best_val = vl_loss
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:4d}/{epochs}: train={tr_loss:.4f}  val={vl_loss:.4f}")

    net.load_state_dict(best_state)
    return net


# оценка 
def mlp_to_policy_table(net, cfg, m):
    """Пакетное преобразование MLP → таблица политики (T, nS)."""
    net.eval()
    s_norm = (m.states - cfg.I_min) / (cfg.I_max - cfg.I_min)
    t_norm = np.arange(cfg.T) / max(cfg.T - 1, 1)
    tg, sg = np.meshgrid(t_norm, s_norm, indexing='ij')
    X = np.stack([sg.ravel(), tg.ravel()], axis=1).astype(np.float32)
    with torch.no_grad():
        logits, _ = net(torch.tensor(X))
    return logits.argmax(1).numpy().reshape(cfg.T, m.nS)


def evaluate_mlp(net, cfg, m, v_mean, v_std):
    i0 = 0 - cfg.I_min
    pol_mlp = mlp_to_policy_table(net, cfg, m)
    _, _, pol_dp, _ = solve(m, mode='stochastic', tau=0.0)
    S_exp, _ = best_base_stock(m, "expected")
    pol_bs = base_stock(m, S_exp)

    # точность политики
    match = (pol_mlp == pol_dp).mean() * 100

    # MSE ценности
    s_norm = (m.states - cfg.I_min) / (cfg.I_max - cfg.I_min)
    t_norm = np.arange(cfg.T) / max(cfg.T - 1, 1)
    tg, sg = np.meshgrid(t_norm, s_norm, indexing='ij')
    X = np.stack([sg.ravel(), tg.ravel()], axis=1).astype(np.float32)
    net.eval()
    with torch.no_grad():
        _, v_pred = net(torch.tensor(X))
    v_pred = v_pred.numpy() * v_std + v_mean
    V_dp = solve(m, mode='stochastic', tau=0.5)[0][:cfg.T].ravel()
    v_mse = float(((v_pred - V_dp) ** 2).mean())

    # стоимость
    rows = {}
    for name, pol in [('MLP', pol_mlp), ('DP', pol_dp), (f'BS(S={S_exp})', pol_bs)]:
        rows[name] = dict(
            E_cost=evaluate(m, pol, "expected")[i0],
            worst=evaluate(m, pol, "worst")[i0],
            MC_mean=simulate(m, pol, n_ep=5000, I0=0)['mean_cost'],
        )
    return match, v_mse, rows

def main():
    print("Загрузка датасета...")
    X, P_soft, V_norm, q_hard, v_mean, v_std, m, cfg = load_dataset()
    print(f"  примеров: {len(X)}, действий: {P_soft.shape[1]}")

    print("\nОбучение MLP (3 скрытых слоя × 128)...")
    net = train(X, P_soft, V_norm, epochs=300)

    print("\nОценка...")
    match, v_mse, rows = evaluate_mlp(net, cfg, m, v_mean, v_std)

    print(f"\n=== Результаты ===")
    print(f"Совпадение политики с ДП: {match:.2f}%")
    print(f"MSE функции ценности:     {v_mse:.4f}")
    print(f"\n{'метод':>12} {'E[затраты]':>12} {'worst-case':>12} {'MC mean':>10}")
    for name, r in rows.items():
        print(f"{name:>12} {r['E_cost']:12.3f} {r['worst']:12.3f} {r['MC_mean']:10.3f}")

    torch.save(net.state_dict(), "mlp_agent.pt")
    print("\nМодель сохранена: mlp_agent.pt")


if __name__ == "__main__":
    main()