import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from inventory_dp import (Config, Model, solve, simulate, evaluate,
                          base_stock, best_base_stock)
from mlp_agent import InventoryMLP, load_dataset


# генерация траекторий 

def generate_trajectories(policy, model, cfg, n_ep=2000, seed=0):
    """Генерирует траектории для обучения Transformer.
    policy: таблица (T, nS) — оптимальная ДП-политика.
    """
    rng = np.random.default_rng(seed)
    states = model.states

    X, Y_pol, Y_val = [], [], []
    for _ in range(n_ep):
        I = rng.integers(cfg.I_min, cfg.I_max + 1)
        history = []

        for t in range(cfg.T):
            history.append((I, t))
            X.append(list(history))

            a_star = policy[t, I - cfg.I_min]
            Y_pol.append(a_star)
            V_opt = 0.0
            V_dp, _, _, _ = solve(model, mode='stochastic', tau=0.0)
            V_opt = V_dp[t, I - cfg.I_min]
            Y_val.append(V_opt)

            q = a_star
            d = rng.choice(model.demands, p=model.p)
            I = int(np.clip(I + q - d, cfg.I_min, cfg.I_max))

    return X, np.array(Y_pol), np.array(Y_val)


class HistoryDataset(Dataset):
    def __init__(self, trajectories, y_pol, y_val, cfg):
        self.trajectories = trajectories
        self.y_pol = torch.tensor(y_pol, dtype=torch.long)
        self.y_val = torch.tensor(y_val, dtype=torch.float32)
        self.cfg = cfg

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        t_current = traj[-1][1]
        I_current = traj[-1][0]

        # токены: (I_norm, t_norm) для каждого шага истории
        tokens = []
        for (I, t) in traj:
            I_n = (I - self.cfg.I_min) / (self.cfg.I_max - self.cfg.I_min)
            t_n = t / max(self.cfg.T - 1, 1)
            tokens.append([I_n, t_n])

        # паддинг до максимальной длины T (хотя в нашей схеме это не нужно)
        return torch.tensor(tokens, dtype=torch.float32), self.y_pol[idx], self.y_val[idx]


# модель Transformer
class InventoryTransformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, n_actions=21, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.policy_head = nn.Linear(d_model, n_actions)
        self.value_head = nn.Linear(d_model, 1)

    def forward(self, tokens):
        h = self.input_proj(tokens)
        h = self.encoder(h)
        last = h[:, -1, :]
        return self.policy_head(last), self.value_head(last).squeeze(-1)


# collate для DataLoader 
def collate_fn(batch):
    tokens_list, pol_list, val_list = zip(*batch)
    max_len = max(t.shape[0] for t in tokens_list)
    tokens_padded = torch.zeros(len(batch), max_len, 2)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, t in enumerate(tokens_list):
        tokens_padded[i, :t.shape[0]] = t
        mask[i, :t.shape[0]] = True
    return tokens_padded, torch.stack(pol_list), torch.stack(val_list), mask


# обучение 
def train_transformer(X, y_pol, y_val, cfg, epochs=30, lr=3e-4, batch_size=128, alpha=1.0):
    n = len(X)
    perm = torch.randperm(n)
    n_val = max(n // 5, 1)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = HistoryDataset([X[i] for i in train_idx], y_pol[train_idx], y_val[train_idx], cfg)
    val_ds = HistoryDataset([X[i] for i in val_idx], y_pol[val_idx], y_val[val_idx], cfg)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_fn)

    net = InventoryTransformer(d_model=64, nhead=4, num_layers=2)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    v_mean, v_std = float(y_val.mean()), float(y_val.std())

    best_val, best_state = float('inf'), None
    for epoch in range(epochs):
        net.train()
        tr_loss = 0.0
        for tokens, pol, val, _ in train_dl:
            logits, value = net(tokens)
            pol_loss = F.cross_entropy(logits, pol)
            val_loss = F.mse_loss(value, (val - v_mean) / v_std)
            loss = pol_loss + alpha * val_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(pol)
        tr_loss /= len(train_idx)

        net.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for tokens, pol, val, _ in val_dl:
                logits, value = net(tokens)
                pol_loss = F.cross_entropy(logits, pol)
                val_loss = F.mse_loss(value, (val - v_mean) / v_std)
                vl_loss += (pol_loss + alpha * val_loss).item() * len(pol)
        vl_loss /= len(val_idx)
        sched.step()

        if vl_loss < best_val:
            best_val = vl_loss
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:4d}/{epochs}: train={tr_loss:.4f}  val={vl_loss:.4f}")

    net.load_state_dict(best_state)
    return net, v_mean, v_std


# оценка
def transformer_to_policy_table(net, cfg, m):
    """Преобразование Transformer → таблица политики через симуляцию истории."""
    pol_table = np.zeros((cfg.T, m.nS), dtype=np.int64)
    net.eval()
    with torch.no_grad():
        for s_idx, I0 in enumerate(m.states):
            history = []
            for t in range(cfg.T):
                history.append((I0, t))
                tokens = []
                for (I, t) in history:
                    I_n = (I - cfg.I_min) / (cfg.I_max - cfg.I_min)
                    t_n = t / max(cfg.T - 1, 1)
                    tokens.append([I_n, t_n])
                x = torch.tensor([tokens], dtype=torch.float32)
                logits, _ = net(x)
                a = logits.argmax(1).item()
                pol_table[t, s_idx] = a
                # симулируем переход на средний спрос для стабильности
                d_mean = int(np.round((m.p * m.demands).sum()))
                I0 = int(np.clip(I0 + a - d_mean, cfg.I_min, cfg.I_max))
    return pol_table


def evaluate_transformer(net, cfg, m):
    i0 = 0 - cfg.I_min
    pol_tr = transformer_to_policy_table(net, cfg, m)
    _, _, pol_dp, _ = solve(m, mode='stochastic', tau=0.0)
    S_exp, _ = best_base_stock(m, "expected")
    pol_bs = base_stock(m, S_exp)

    match = (pol_tr == pol_dp).mean() * 100

    rows = {}
    for name, pol in [('Transformer', pol_tr), ('DP', pol_dp), (f'BS(S={S_exp})', pol_bs)]:
        rows[name] = dict(
            E_cost=evaluate(m, pol, "expected")[i0],
            worst=evaluate(m, pol, "worst")[i0],
            MC_mean=simulate(m, pol, n_ep=3000, I0=0)['mean_cost'],
        )
    return match, rows



def main():
    print("Генерация траекторий для обучения Transformer...")
    cfg = Config()
    m = Model(cfg)
    _, _, pol_dp, _ = solve(m, mode='stochastic', tau=0.0)
    X, y_pol, y_val = generate_trajectories(pol_dp, m, cfg, n_ep=1500)
    print(f"  траекторий: {len(X)}")

    print("\nОбучение Transformer (2 слоя × 4 головы)...")
    net, v_mean, v_std = train_transformer(X, y_pol, y_val, cfg, epochs=25)

    print("\nОценка...")
    match, rows = evaluate_transformer(net, cfg, m)

    print(f"\n=== Сравнение методов ===")
    print(f"Совпадение политики Transformer с ДП: {match:.2f}%")
    print(f"\n{'метод':>14} {'E[затраты]':>12} {'worst-case':>12} {'MC mean':>10}")
    for name, r in rows.items():
        print(f"{name:>14} {r['E_cost']:12.3f} {r['worst']:12.3f} {r['MC_mean']:10.3f}")

    torch.save(net.state_dict(), "transformer_agent.pt")
    print("\nМодель сохранена: transformer_agent.pt")


if __name__ == "__main__":
    main()