import numpy as np
from typing import Callable, Optional, List
from softpy import FloatVectorCandidate
from softpy.evolutionary.singlestate import MetaHeuristicsAlgorithm

class ParticleCandidate(FloatVectorCandidate):
    """
    PSO Particle representation.
    Handles position (candidate) and velocity updates.
    """

    def __init__(self, size: int, lower: np.ndarray, upper: np.ndarray,
                 candidate: np.ndarray, velocity: np.ndarray,
                 inertia: float = 0.7, wl: float = 0.4, wn: float = 0.3, wg: float = 0.3):
        
        super().__init__(size, candidate, None, lower=lower, upper=upper)
        
        self.size = size
        self.lower = lower.astype(float)
        self.upper = upper.astype(float)
        self.candidate = candidate.astype(float)
        self.velocity = velocity.astype(float)
        
        # PSO Weights
        self.inertia = inertia
        self.wl = wl  # cognitive (local)
        self.wn = wn  # social (neighborhood)
        self.wg = wg  # global

        if abs((wl + wn + wg) - 1.0) > 1e-9:
            raise ValueError("Weights (wl, wn, wg) must sum to 1.0")

    @classmethod
    def generate(cls, size: int, lower: np.ndarray, upper: np.ndarray, **kwargs):
        candidate = np.random.uniform(lower, upper, size).astype(float)
        
        # Initialize velocity proportional to the domain size
        velocity_range = np.abs(upper - lower)
        velocity = np.random.uniform(-velocity_range, velocity_range, size).astype(float)
        
        return cls(size, lower, upper, candidate, velocity, **kwargs)

    def mutate(self):
        """
        Updates position based on current velocity.
        """
        # Clamping velocity to avoid explosion. This must happen before the position
        # update, otherwise the unclamped velocity is the one actually applied.
        v_max = 0.5 * np.abs(self.upper - self.lower)
        self.velocity = np.clip(self.velocity, -v_max, v_max)

        self.candidate = self.candidate + self.velocity
        
        # Critical: np.clip returns a new array, so we must reassign it to self.candidate
        # to ensure the particle stays within bounds.
        self.candidate = np.clip(self.candidate, self.lower, self.upper)
        
        # We return self to maintain compatibility with softpy interfaces if needed,
        # but the operation is done in-place for efficiency.
        return self

    def recombine(self, local_best: 'ParticleCandidate', 
                  neighborhood_best: 'ParticleCandidate', 
                  global_best: 'ParticleCandidate'):
        """
        Updates velocity based on inertia and vectors to best known positions.
        """
        
        # We generate random vectors (size,) instead of scalars.
        # Each dimension must be scaled independently to allow the particle 
        # to explore the space in all directions, avoiding linear movement constraints.
        rl = np.random.uniform(0, 1, self.size)
        rn = np.random.uniform(0, 1, self.size)
        rg = np.random.uniform(0, 1, self.size)

        # Vectorized update
        self.velocity = (self.inertia * self.velocity +
                         rl * self.wl * (local_best.candidate - self.candidate) +
                         rn * self.wn * (neighborhood_best.candidate - self.candidate) +
                         rg * self.wg * (global_best.candidate - self.candidate))
        
        return self


class ParticleSwarmOptimizer(MetaHeuristicsAlgorithm):
    """
    Particle Swarm Optimization implementation.
    """

    def __init__(self, fitness_func: Callable, pop_size: int, n_neighbors: int, 
                 random_state: Optional[int] = None, **kwargs):
        
        super().__init__(fitness_func, pop_size)
        
        self.fitness_func = fitness_func
        self.pop_size = pop_size
        self.n_neighbors = n_neighbors
        self.kwargs = kwargs
        self.random_state = random_state

        if self.n_neighbors >= self.pop_size:
            raise ValueError("n_neighbors must be smaller than population size")

        # State tracking
        self.population = [] 
        self.best_positions = [] # Personal bests (Particles)
        self.best_fitnesses = [] # Personal best scores (floats)
        self.global_best = None
        self.global_best_fitness = -np.inf
        self.history = []

    def fit(self, n_iters: int, keep_history: bool = True):
        
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # Reset the state, so that a second call to fit() does not reuse the old best
        self.global_best = None
        self.global_best_fitness = -np.inf
        self.history = []

        # 1. Initialization
        self.population = [ParticleCandidate.generate(**self.kwargs) for _ in range(self.pop_size)]
        
        # Initialize personal bests as current state (copies)
        self.best_positions = [
            ParticleCandidate(p.size, p.lower, p.upper, p.candidate.copy(), p.velocity.copy(), 
                              inertia=p.inertia, wl=p.wl, wn=p.wn, wg=p.wg)
            for p in self.population
        ]
        self.best_fitnesses = np.full(self.pop_size, -np.inf)

        # 2. Main Loop
        for iteration in range(n_iters):
            
            # Evaluate fitness
            current_fitnesses = np.array([self.fitness_func(p) for p in self.population])

            # Update Personal Bests
            improved_indices = np.where(current_fitnesses > self.best_fitnesses)[0]
            for i in improved_indices:
                self.best_fitnesses[i] = current_fitnesses[i]
                # Update position of personal best
                self.best_positions[i].candidate[:] = self.population[i].candidate[:]
                self.best_positions[i].velocity[:] = self.population[i].velocity[:]

                # Update Global Best
                if current_fitnesses[i] > self.global_best_fitness:
                    self.global_best_fitness = current_fitnesses[i]
                    # Create a standalone copy for global best to avoid reference issues
                    p = self.population[i]
                    self.global_best = ParticleCandidate(
                        p.size, p.lower, p.upper, p.candidate.copy(), p.velocity.copy()
                    )

            if keep_history:
                self.history.append(self.global_best_fitness)

            # Neighborhood Selection and Updates
            for i in range(self.pop_size):
                # Pick k random neighbors
                candidates_idx = np.random.choice(
                    [x for x in range(self.pop_size) if x != i], 
                    self.n_neighbors, 
                    replace=False
                )
                
                # Find best among neighbors
                best_neighbor_idx = candidates_idx[np.argmax(self.best_fitnesses[candidates_idx])]
                neighbor_best = self.best_positions[best_neighbor_idx]

                # Update Dynamics
                self.population[i].recombine(
                    local_best=self.best_positions[i],
                    neighborhood_best=neighbor_best,
                    global_best=self.global_best
                )
                self.population[i].mutate()

        return self.global_best

# ---------------------------------------------------------
# Example Usage / Benchmarks
# ---------------------------------------------------------

def sphere(p):
    return -np.sum(p.candidate ** 2)

def rastrigin(p):
    x = p.candidate
    n = x.size
    A = 10.0
    return -(A * n + np.sum(x ** 2 - A * np.cos(2 * np.pi * x)))

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dim = 10
    pop = 50
    iters = 100
    
    # Configuration
    config = {
        'size': dim,
        'lower': np.full(dim, -5.12),
        'upper': np.full(dim, 5.12),
        'inertia': 0.7,
        'wl': 0.4, 'wn': 0.3, 'wg': 0.3
    }

    print("Running PSO on Rastrigin...")
    optimizer = ParticleSwarmOptimizer(rastrigin, pop_size=pop, n_neighbors=5, random_state=42, **config)
    best = optimizer.fit(iters, keep_history=True)
    
    print(f"Global Best Fitness: {optimizer.global_best_fitness:.5f}")
    print(f"Position norm: {np.linalg.norm(best.candidate):.5f}")

    plt.plot(optimizer.history)
    plt.title("PSO Convergence (Rastrigin)")
    plt.xlabel("Iterations")
    plt.ylabel("Fitness")
    plt.grid(True)
    plt.show()