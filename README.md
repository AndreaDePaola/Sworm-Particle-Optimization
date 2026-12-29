# Particle Swarm Optimization (PSO) Implementation

This project provides a robust implementation of the Particle Swarm Optimization (PSO) algorithm, designed to be fully compatible with the `softpy` evolutionary computation library.

The optimizer is capable of maximizing continuous objective functions (to minimize a function, pass its negative, as in the included benchmarks) by maintaining a population of candidate solutions (particles) that move through the search space influenced by their own best known position, their neighborhood's best position, and the global swarm best.

---
## Key Features

* Representation of a single agent (ParticleCandidate) with position and velocity.
* PSO algorithm (ParticleSwarmOptimizer) with:
   * vectorized velocity/position updates (anisotropic exploration)
   * strict boundary clipping to ensure valid solutions
   * neighborhood selection for local bests
* Designed for integration with softpy (extends FloatVectorCandidate and MetaHeuristicsAlgorithm).

---

## Project Structure

```text
.
├── pso_project.py        # Main implementation (ParticleCandidate & PSO classes)
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── .gitignore            # Excluded files and folders (cache, venv, artifacts)
```

---

## Requirements

* numpy
* matplotlib
* softpy

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/AndreaDePaola/Sworm-Particle-Optimization.git
cd Sworm-Particle-Optimization
pip install -r requirements.txt
```

---

## Usage

To run the optimizer and see a benchmark on the Rastrigin function, simply execute the script:

```
python pso_project.py
```

Or import it in your own code:

```
from pso_project import ParticleSwarmOptimizer

# Initialize
optimizer = ParticleSwarmOptimizer(
    fitness_func=my_fitness_function,
    pop_size=50,
    n_neighbors=5,
    size=10,
    lower=lb, upper=ub,
    inertia=0.7, wl=0.4, wn=0.3, wg=0.3
)

# Run
best = optimizer.fit(n_iters=100)
```

---

## Tuning Tips

* `pop_size`: Typically 20–50. Larger populations explore better but are slower.
* `n_neighbors`: 3–5 for local structures (prevents premature convergence); larger values behave like a global topology.
* `inertia`: 0.7 is a standard starting point. Higher values = exploration, Lower values = exploitation.
* `Weights (wl/wn/wg)`: Must sum to 1.0. Balance these to favor personal history (wl) vs swarm knowledge (wg).

---

## License

MIT
