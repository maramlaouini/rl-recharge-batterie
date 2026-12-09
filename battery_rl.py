"""
Recharge intelligente d'une batterie de véhicule électrique par apprentissage par renforcement.

Tout est codé from scratch avec NumPy (pas de Gym, pas de PyTorch) :
  - l'environnement (le MDP),
  - des politiques de référence (baselines),
  - la programmation dynamique (solution optimale avec prix connus = "oracle"),
  - l'algorithme Q-learning tabulaire.

Ce fichier est utilisé par le notebook ET par l'interface Streamlit (app.py).
Les blocs "# %% [nom]" servent à découper le code en cellules du notebook.
"""

# %% [config]
from dataclasses import dataclass

import numpy as np


def price_profile(name: str) -> np.ndarray:
    """Prix moyen de l'électricité (€/kWh) pour chaque heure de la journée (0..23)."""
    h = np.arange(24)
    if name == "spot":
        # Marché spot : creux vers 3-4 h, petite bosse le matin, gros pic vers 19 h.
        p = 0.19 + 0.06 * np.cos(2 * np.pi * (h - 19) / 24) + 0.03 * np.cos(2 * np.pi * (h - 8) / 12)
    elif name == "hphc":
        # Tarif heures pleines / heures creuses (creuses de 22 h à 6 h).
        p = np.where((h >= 22) | (h < 6), 0.21, 0.27)
    elif name == "pic_soir":
        # Prix bas sauf un pic très marqué le soir (et un plus petit le matin).
        p = 0.16 + 0.18 * np.exp(-0.5 * ((h - 19.5) / 1.5) ** 2) + 0.05 * np.exp(-0.5 * ((h - 8) / 1.5) ** 2)
    else:
        raise ValueError(f"Profil inconnu : {name}")
    return p.astype(float)


PROFILES = {
    "spot": "Marché spot (variation douce)",
    "hphc": "Heures pleines / heures creuses",
    "pic_soir": "Pic du soir marqué",
}


@dataclass(frozen=True)
class Config:
    capacity_kwh: float = 60.0           # capacité de la batterie E_cap
    n_levels: int = 40                   # SoC discrétisé : 0 %, 2.5 %, ..., 100 %  (1 niveau = 1.5 kWh)
    efficiency: float = 0.90             # rendement de charge η
    action_levels: tuple = (0, 2, 4, 6)  # niveaux de SoC gagnés en 1 h pour chaque action
    arrival_hour: int = 18               # heure de branchement
    departure_hour: int = 7              # heure de départ (le lendemain)
    target_soc: float = 0.80             # SoC voulu au départ
    soc_init_range: tuple = (0.0, 0.80)  # SoC à l'arrivée tiré au hasard dans cet intervalle
    profile: str = "spot"                # profil de prix moyen
    price_noise: float = 0.02            # écart-type σ du bruit sur le prix (€/kWh)
    wear_cost: float = 0.003             # λ : coût d'usure en €/kW² par heure
    penalty: float = 1.0                 # β : pénalité en € par kWh manquant au départ
    n_price_bins: int = 3                # prix observé par l'agent : bas / moyen / haut

    @property
    def kwh_per_level(self) -> float:
        return self.capacity_kwh / self.n_levels

    @property
    def horizon(self) -> int:
        """Nombre d'heures de branchement T."""
        T = (self.departure_hour - self.arrival_hour) % 24
        return T if T > 0 else 24

    @property
    def n_actions(self) -> int:
        return len(self.action_levels)

    @property
    def target_level(self) -> int:
        return int(round(self.target_soc * self.n_levels))

    def power_kw(self, levels) -> float:
        """Puissance tirée du réseau (kW) pour gagner `levels` niveaux en Δt = 1 h."""
        return np.asarray(levels) * self.kwh_per_level / self.efficiency

    def hours(self) -> list:
        """Heure d'horloge correspondant à chaque pas de temps t = 0..T-1."""
        return [(self.arrival_hour + t) % 24 for t in range(self.horizon)]


# %% [env]
class ChargingEnv:
    """Environnement = le MDP de la recharge.

    État observé par l'agent : s = (t, d, b)
        t : heure écoulée depuis le branchement (0..T-1)
        d : déficit = niveaux de SoC qu'il manque pour atteindre la cible (0..D)
        b : catégorie du prix actuel (0 = bas, 1 = moyen, 2 = haut)
    Action a : indice dans cfg.action_levels (0 = ne pas charger, ..., 3 = puissance max).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mean_prices = price_profile(cfg.profile)[cfg.hours()]
        # Seuils des catégories de prix : quantiles des prix rencontrés pendant le branchement.
        rng = np.random.default_rng(12345)
        sample = np.concatenate([self.sample_prices(rng) for _ in range(500)])
        qs = np.linspace(0, 1, cfg.n_price_bins + 1)[1:-1]
        self.price_edges = np.quantile(sample, qs)
        self.reset(np.random.default_rng(0))

    # ---- tirages aléatoires ----
    def sample_prices(self, rng) -> np.ndarray:
        noise = rng.normal(0.0, self.cfg.price_noise, self.cfg.horizon)
        return np.clip(self.mean_prices + noise, 0.01, None)

    def sample_soc0(self, rng) -> int:
        lo, hi = self.cfg.soc_init_range
        n = self.cfg.n_levels
        return int(rng.integers(round(lo * n), round(hi * n) + 1))

    # ---- dynamique ----
    def reset(self, rng=None, soc0_level=None, prices=None):
        self.prices = np.asarray(self.sample_prices(rng) if prices is None else prices, float)
        self.soc = min(int(self.sample_soc0(rng) if soc0_level is None else soc0_level), self.cfg.n_levels)
        self.t = 0
        return self.observe()

    def price_bin(self, price: float) -> int:
        return int(np.searchsorted(self.price_edges, price))

    def deficit(self) -> int:
        return max(0, self.cfg.target_level - self.soc)

    def observe(self):
        return (self.t, self.deficit(), self.price_bin(self.prices[self.t]))

    def step(self, a: int):
        cfg = self.cfg
        levels = min(cfg.action_levels[a], self.deficit())   # la borne s'arrête à la cible
        energy = levels * cfg.kwh_per_level / cfg.efficiency  # kWh tirés du réseau = puissance (Δt = 1 h)
        price = self.prices[self.t]
        energy_cost = price * energy
        wear = cfg.wear_cost * energy ** 2                    # λ P²
        self.soc += levels                                    # SoC_{t+1} = SoC_t + η P Δt / E_cap
        self.t += 1
        done = self.t == cfg.horizon
        penalty = cfg.penalty * self.deficit() * cfg.kwh_per_level if done else 0.0
        reward = -(energy_cost + wear + penalty)
        info = dict(power=energy, price=price, energy_cost=energy_cost, wear=wear,
                    penalty=penalty, soc=self.soc / cfg.n_levels)
        return (None if done else self.observe()), reward, done, info


# %% [baselines]
class Policy:
    name = "politique"

    def begin(self, env: ChargingEnv):
        """Appelée au début de chaque épisode (après reset)."""

    def act(self, obs, env: ChargingEnv) -> int:
        raise NotImplementedError


class ImmediatePolicy(Policy):
    """Branche et charge à fond tout de suite (ce que fait une borne 'bête')."""
    name = "Charge immédiate"

    def act(self, obs, env):
        return env.cfg.n_actions - 1


class CheapHoursPolicy(Policy):
    """Règle simple : charger à fond pendant les heures les moins chères EN MOYENNE."""
    name = "Règle heures creuses"

    def begin(self, env):
        n_hours = int(np.ceil(env.deficit() / max(env.cfg.action_levels)))
        order = np.argsort(env.mean_prices, kind="stable")
        self.on = set(order[:n_hours].tolist())

    def act(self, obs, env):
        return env.cfg.n_actions - 1 if env.t in self.on else 0


class RandomPolicy(Policy):
    name = "Aléatoire"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return int(self.rng.integers(env.cfg.n_actions))


def run_episode(env, policy, soc0_level, prices):
    """Joue un épisode complet. Renvoie le coût total (€) et la trajectoire."""
    obs = env.reset(soc0_level=soc0_level, prices=prices)
    policy.begin(env)
    traj = {k: [] for k in ("hour", "price", "power", "soc", "energy_cost", "wear", "penalty")}
    soc_start = env.soc / env.cfg.n_levels
    hours = env.cfg.hours()
    total, done = 0.0, False
    while not done:
        a = policy.act(obs, env)
        hour = hours[env.t]
        obs, r, done, info = env.step(a)
        total -= r
        traj["hour"].append(hour)
        for k in ("price", "power", "soc", "energy_cost", "wear", "penalty"):
            traj[k].append(info[k])
    traj = {k: np.array(v) for k, v in traj.items()}
    traj["soc_start"] = soc_start
    return total, traj


def make_scenarios(env, n, seed):
    """Liste de n scénarios (SoC initial, prix) : la même pour toutes les politiques."""
    rng = np.random.default_rng(seed)
    return [(env.sample_soc0(rng), env.sample_prices(rng)) for _ in range(n)]


def evaluate(env, policies, scenarios):
    """Coût moyen et décomposition pour chaque politique sur les mêmes scénarios."""
    results = {}
    for pol in policies:
        rows = []
        for soc0, prices in scenarios:
            total, tr = run_episode(env, pol, soc0, prices)
            rows.append((total, tr["energy_cost"].sum(), tr["wear"].sum(), tr["penalty"].sum(),
                         tr["penalty"].sum() > 0))
        rows = np.array(rows, float)
        results[pol.name] = dict(total=rows[:, 0], energy=rows[:, 1], wear=rows[:, 2],
                                 penalty=rows[:, 3], missed=rows[:, 4])
    return results


# %% [dp]
def solve_dp(cfg: Config, prices):
    """Programmation dynamique (récurrence arrière de Bellman) quand les prix sont CONNUS.

    V[t, d] = coût minimal (en valeur négative = récompense max) depuis l'heure t avec un déficit d.
        V[T, d] = -β · d · kWh_par_niveau
        V[t, d] = max_a  r(t, d, a) + V[t+1, d - l(a, d)]
    Renvoie V (T+1, D+1) et la politique optimale pi (T, D+1).
    """
    T, D = cfg.horizon, cfg.target_level
    ds = np.arange(D + 1)
    V = np.zeros((T + 1, D + 1))
    pi = np.zeros((T, D + 1), dtype=int)
    V[T] = -cfg.penalty * ds * cfg.kwh_per_level
    for t in reversed(range(T)):
        q = np.empty((cfg.n_actions, D + 1))
        for a, lv in enumerate(cfg.action_levels):
            l = np.minimum(lv, ds)
            e = l * cfg.kwh_per_level / cfg.efficiency
            q[a] = -(prices[t] * e + cfg.wear_cost * e ** 2) + V[t + 1, ds - l]
        pi[t] = np.argmax(q, axis=0)
        V[t] = q.max(axis=0)
    return V, pi


class OraclePolicy(Policy):
    """Connaît tous les prix de la nuit à l'avance -> solution optimale (borne inférieure du coût)."""
    name = "Oracle (DP, prix connus)"

    def begin(self, env):
        self.V, self.pi = solve_dp(env.cfg, env.prices)

    def act(self, obs, env):
        return int(self.pi[env.t, env.deficit()])


# %% [qlearning]
def epsilon_schedule(ep, n_episodes, eps_start=1.0, eps_end=0.02):
    """ε décroît exponentiellement : exploration au début, exploitation à la fin."""
    return eps_end + (eps_start - eps_end) * np.exp(-5.0 * ep / n_episodes)


def q_learning(env, n_episodes=100_000, alpha=0.1, gamma=1.0, eps_start=1.0, eps_end=0.02,
               seed=0, callback=None, callback_every=1000):
    """Q-learning tabulaire (Watkins, 1989).

    Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]      (r seul si s' terminal)
    Renvoie la table Q et le coût de chaque épisode d'entraînement.
    """
    cfg = env.cfg
    rng = np.random.default_rng(seed)
    Q = np.zeros((cfg.horizon, cfg.target_level + 1, cfg.n_price_bins, cfg.n_actions))
    costs = np.empty(n_episodes)
    for ep in range(n_episodes):
        eps = epsilon_schedule(ep, n_episodes, eps_start, eps_end)
        s = env.reset(rng)
        done, G = False, 0.0
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(cfg.n_actions))          # exploration
            else:
                a = int(np.argmax(Q[s]))                      # exploitation
            s2, r, done, _ = env.step(a)
            td_target = r if done else r + gamma * Q[s2].max()
            Q[s + (a,)] += alpha * (td_target - Q[s + (a,)])  # erreur TD δ = td_target - Q(s,a)
            s, G = s2, G + r
        costs[ep] = -G
        if callback is not None and (ep + 1) % callback_every == 0:
            callback(ep + 1, n_episodes)
    return Q, costs


class QPolicy(Policy):
    """Politique gloutonne issue de la table Q : a = argmax_a Q(s, a)."""

    def __init__(self, Q, name="Agent Q-learning"):
        self.Q, self.name = Q, name

    def act(self, obs, env):
        return int(np.argmax(self.Q[obs]))
