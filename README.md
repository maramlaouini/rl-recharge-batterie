# Recharge intelligente d'un véhicule électrique par apprentissage par renforcement

Projet entièrement codé from scratch (NumPy) : environnement MDP, programmation dynamique (oracle) et Q-learning tabulaire.

| Fichier | Rôle |
|---|---|
| `RL_recharge_batterie.ipynb` | Notebook principal : maths (MDP, Bellman, Q-learning, convergence), code, résultats, questions de soutenance |
| `battery_rl.py` | Tout le code (environnement, baselines, DP, Q-learning). Le notebook en reprend les blocs à l'identique |
| `app.py` | Interface Streamlit de démonstration |

## Installation et lancement

```powershell
pip install -r requirements.txt
```

```powershell
jupyter notebook RL_recharge_batterie.ipynb
```

```powershell
streamlit run app.py
```

## Résultats (profil spot, 1 000 nuits de test)

| Politique | Coût moyen | Écart à l'optimum |
|---|---|---|
| Charge immédiate | 7,88 € | +92 % |
| Règle heures creuses | 4,37 € | +6,4 % |
| **Agent Q-learning** | **4,23 €** | **+2,8 %** |
| Oracle (DP, prix connus à l'avance) | 4,11 € | 0 % |
