# Comparative Benchmarking of Reinforcement Learning vs Classical Planning  
## Stochastic Route Optimization under Uncertainty

A research-oriented benchmarking framework comparing **Reinforcement Learning (Q-Learning)** against classical planning algorithms (**A\***, **Value Iteration (MDP)**, **Genetic Algorithm**, and **Random baseline**) for stochastic fleet routing.

The system provides reproducible experiments, statistical validation, regret analysis, and interactive visualization via a Streamlit dashboard.

---

## 1. Problem Formulation

We model stochastic route optimization as a **Markov Decision Process (MDP)**:

**State**  
S = (x, y, traffic, weather, fuel)

**Action**  
A = {cautious, normal, aggressive}

**Reward**  
R(s,a) = - [ α·travel_time + β·traffic + γ·weather + δ·fuel ]

**Terminal Condition**
- Goal reached  
- Timeout  

All algorithms optimize the same unified cost function to ensure fair comparison.

---

## 2. Algorithms Compared

| Algorithm | Category | Optimality | Notes |
|------------|----------|------------|--------|
| Q-Learning | Reinforcement Learning | Asymptotically optimal | Model-free, trained on stochastic environment |
| A* | Graph Search | Optimal (admissible heuristic) | Deterministic baseline |
| Value Iteration | Dynamic Programming | Optimal | Requires known transition model |
| Genetic Algorithm | Evolutionary | Probabilistic | Population-based search |
| Random | Baseline | None | Lower bound |

---

## 3. Experimental Design

- 100–1000 Monte Carlo simulations per algorithm per condition  
- 5 traffic conditions:
  - Low  
  - Medium  
  - High  
  - Stochastic (HMM-driven)  
  - Adversarial  
- Fixed random seeds for reproducibility  
- 95% confidence intervals  
- Independent two-sample t-tests  
- Cumulative regret relative to MDP  

**Training Protocol**
- RL is trained once on a base stochastic environment  
- Evaluation is performed with greedy policy (no exploration)  
- Optional grid randomization tests generalization  

---

## 4. System Architecture

```
Streamlit Dashboard
│
├── Benchmark Engine
│   ├── RL (Q-Learning)
│   ├── A*
│   ├── MDP (Value Iteration)
│   ├── Genetic Algorithm
│   └── Random Baseline
│
├── Stochastic Environment
│   ├── HMM Traffic Model
│   ├── Bayesian Weather Model
│   └── Unified Cost Function
│
└── Blockchain Logger (SHA-256)
```

## 5. Dashboard Features

### Duel Arena (3D)
Real-time fleet visualization using PyDeck with congestion tracking.

### Benchmark & Statistics
- Cost distribution plots  
- Mean ± standard deviation  
- 95% confidence intervals  
- Statistical significance testing  

### RL Analysis
- Learning curves (steps per episode)  
- Moving average smoothing  
- Cumulative regret vs MDP  

### AI Laboratory
- Fuzzy logic controller  
- MDP policy visualization  
- Neural network activation visualizer  

### Blockchain Ledger
- SHA-256 mission logging  
- Hash chaining  
- Immutable audit display  

---

## 6. Key Insights (Typical Observations)

- RL converges to near-optimal performance after ~500 episodes.  
- MDP shows lowest variance due to model-based planning.  
- A* performs well in static conditions but degrades under stochasticity.  
- Genetic algorithm shows higher variance but can escape local minima.  
- Random baseline establishes lower bound performance.  

Actual results vary depending on seed and grid configuration.

---

## 7. Technology Stack

- Python 3.10+
- Streamlit
- NumPy
- Pandas
- SciPy
- Plotly
- Matplotlib
- PyDeck
- SQLite
- SHA-256 (hashlib)

All algorithms are implemented from scratch. No external RL libraries are used.

---

## 8. Installation

Clone the repository:

```
git clone https://github.com/VishnuAravind-RG/dynamic-duel-simulation-with-adversary-tracking-and-live-dashboard.git
cd dynamic-duel-simulation-with-adversary-tracking-and-live-dashboard
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the application:

```
streamlit run main.py
```

Then open:

http://localhost:8501
---

## 9. Reproducibility

- Random seed control available in sidebar  
- Fixed-grid and randomized-grid evaluation modes  
- Deterministic training when seed is fixed  
- Monte Carlo simulation count configurable  

---

## 10. Limitations

- Q-table does not scale to very large state spaces  
- RL state abstraction may simplify full MDP definition  
- Genetic algorithm uses simplified chromosome encoding  
- Environment is synthetic (not real-world traffic API)  

This project focuses on algorithmic comparison, not production deployment.

---

## 11. Future Work

- Deep Q-Network (DQN)  
- Policy gradient methods (PPO, A2C)  
- Multi-agent coordination  
- Real-world traffic API integration  
- Cloud deployment (Docker/Kubernetes)  

---

## 12. Author

**Vishnu Aravind**  
Integrated M.Sc. Theoretical Computer Science  
PSG College of Technology  

Research Interests:
- Reinforcement Learning  
- Multi-Agent Systems  
- Algorithmic Decision Theory  
- AI for Logistics  

---

## License

MIT License
## Replay a duel offline

From the repository root with Python 3.10+, run the following with no external packages.

```sh
python duel_replay.py
python -m unittest test_duel_replay
```

The JSON demo uses seed 42 and a 3×3 grid with a blocked centre. The shortest-path fleet takes four moves costing 570 units. The traffic-aware fleet also takes four moves but pays 469. Each entered cell costs 100 plus its seeded delay from 0 through 100. The starting point costs zero. A disconnected map produces an error instead of a route through obstacles.

For the interactive version, install the project requirements in a compatible environment and run `streamlit run main.py`. Open Duel Arena, choose a seed, play the race or download its JSON. The dashboard uses a larger grid than the CLI example. To reproduce a saved arena file named `race.json` from the repository root, run

```sh
python -c "import json; from duel_replay import replay; r=json.load(open('race.json')); assert json.loads(json.dumps(replay(r['grid'], r['seed']))) == r; print('Replay matched')"
```

Both routes use the existing A* implementation on the same obstacle grid. The adversary knows the full cost field and can always match or improve on the shortest route. A common corridor gives a tie. This is an illustration of the value of traffic information, separate from the RL benchmark. Static map layers are built once per race. The local random stream keeps reruns independent of other tabs.

### Check a saved result and inspect its cost gap

With Python 3.10+ in the project root, use a fresh filename for the fixture.

```sh
python duel_replay.py > sample-duel.json
python duel_replay.py --verify sample-duel.json
python -m unittest test_duel_replay
```

Expect `Replay matched · ADVERSARY · cost gap 101`. Changing a saved total makes the verifier exit with code 2. In Duel Arena, expand **Review a saved duel without animation** and upload the same file. The table starts at move zero and holds each finished fleet at its final cost. The verifier reruns both planners on the supplied grid and seed. This checks consistency only. Anyone can generate a new consistent file. Imports are limited to 1 MiB and 10,000 cells.
