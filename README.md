# Particle Swarm Optimization (PSO) Implementation

This project provides a robust implementation of the Particle Swarm Optimization (PSO) algorithm, designed to be fully compatible with the `softpy` evolutionary computation library.

The optimizer is capable of minimizing/maximizing continuous objective functions by maintaining a population of candidate solutions (particles) that move through the search space influenced by their own best known position, their neighborhood's best position, and the global swarm best.

## Project Structure

```text
.
├── pso_project.py        # Main implementation (ParticleCandidate & PSO classes)
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── softpy/               # The course library (must be placed here)

