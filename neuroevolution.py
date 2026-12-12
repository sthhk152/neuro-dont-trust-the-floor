"""Neuroevolution (Feedforward Neural Network + Genetic Algorithm) for Don't Trust The Floor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


class NeuralNetwork:
    """Simple multi-layer perceptron whose weights are evolved by a genetic algorithm."""

    def __init__(
        self,
        layer_sizes: Sequence[int] = (13, 16, 12, 3),
        rng: np.random.Generator | None = None,
    ) -> None:
        self.layer_sizes = tuple(layer_sizes)
        self.rng = rng or np.random.default_rng()
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        for in_dim, out_dim in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # Xavier/Glorot-like initialization
            scale = np.sqrt(2.0 / (in_dim + out_dim))
            self.weights.append(
                self.rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32)
            )
            self.biases.append(np.zeros(out_dim, dtype=np.float32))

    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = x @ w + b
            if i < len(self.weights) - 1:
                x = np.tanh(z)
            else:
                x = _sigmoid(z)
        return x

    def decide(self, obs: np.ndarray) -> Tuple[bool, bool, bool]:
        """Return (left, right, jump) actions."""
        out = self.forward(obs)
        left = bool(out[0] > 0.5 and out[0] >= out[1])
        right = bool(out[1] > 0.5 and out[1] > out[0])
        jump = bool(out[2] > 0.5)
        return left, right, jump

    def clone(self) -> "NeuralNetwork":
        net = NeuralNetwork(self.layer_sizes, rng=self.rng)
        net.weights = [w.copy() for w in self.weights]
        net.biases = [b.copy() for b in self.biases]
        return net

    @classmethod
    def crossover(
        cls,
        parent_a: "NeuralNetwork",
        parent_b: "NeuralNetwork",
        rng: np.random.Generator,
    ) -> "NeuralNetwork":
        child = NeuralNetwork(parent_a.layer_sizes, rng=rng)
        for i in range(len(parent_a.weights)):
            mask_w = rng.random(parent_a.weights[i].shape) < 0.5
            child.weights[i] = np.where(mask_w, parent_a.weights[i], parent_b.weights[i]).astype(np.float32)
            mask_b = rng.random(parent_a.biases[i].shape) < 0.5
            child.biases[i] = np.where(mask_b, parent_a.biases[i], parent_b.biases[i]).astype(np.float32)
        return child

    def mutate(self, rate: float = 0.12, std: float = 0.25) -> None:
        for i in range(len(self.weights)):
            mask_w = self.rng.random(self.weights[i].shape) < rate
            noise_w = self.rng.normal(0.0, std, size=self.weights[i].shape).astype(np.float32)
            self.weights[i] = np.where(mask_w, self.weights[i] + noise_w, self.weights[i])

            # Occasional large jump to escape local optima
            reset_w = self.rng.random(self.weights[i].shape) < (rate * 0.15)
            big_w = self.rng.normal(0.0, 0.9, size=self.weights[i].shape).astype(np.float32)
            self.weights[i] = np.where(reset_w, big_w, self.weights[i])

            mask_b = self.rng.random(self.biases[i].shape) < rate
            noise_b = self.rng.normal(0.0, std, size=self.biases[i].shape).astype(np.float32)
            self.biases[i] = np.where(mask_b, self.biases[i] + noise_b, self.biases[i])

    def to_dict(self) -> Dict:
        return {
            "layer_sizes": list(self.layer_sizes),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: Dict, rng: np.random.Generator | None = None) -> "NeuralNetwork":
        net = cls(tuple(data["layer_sizes"]), rng=rng)
        net.weights = [np.array(w, dtype=np.float32) for w in data["weights"]]
        net.biases = [np.array(b, dtype=np.float32) for b in data["biases"]]
        return net

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetwork":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class Population:
    """Manages a population of neural networks evolved with elitism + tournament selection."""

    def __init__(
        self,
        pop_size: int = 80,
        layer_sizes: Sequence[int] = (13, 16, 12, 3),
        elite_count: int = 6,
        tournament_k: int = 4,
        mutation_rate: float = 0.12,
        mutation_std: float = 0.25,
        seed: int | None = None,
    ) -> None:
        self.pop_size = pop_size
        self.layer_sizes = layer_sizes
        self.elite_count = min(elite_count, pop_size)
        self.tournament_k = min(tournament_k, pop_size)
        self.mutation_rate = mutation_rate
        self.mutation_std = mutation_std
        self.rng = np.random.default_rng(seed)

        self.generation = 1
        self.genomes: List[NeuralNetwork] = [
            NeuralNetwork(layer_sizes, rng=self.rng) for _ in range(pop_size)
        ]
        self.best_ever_fitness = -1e9
        self.best_ever_genome: NeuralNetwork | None = None

    def _tournament_select(self, fitnesses: Sequence[float]) -> NeuralNetwork:
        idxs = self.rng.choice(len(self.genomes), size=self.tournament_k, replace=False)
        best_idx = max(idxs, key=lambda i: fitnesses[i])
        return self.genomes[best_idx]

    def evolve(self, fitnesses: Sequence[float]) -> Dict[str, float]:
        """Create the next generation from fitness scores and return generation stats."""
        order = sorted(range(len(self.genomes)), key=lambda i: fitnesses[i], reverse=True)
        best_idx = order[0]
        best_fit = float(fitnesses[best_idx])
        avg_fit = float(np.mean(fitnesses))

        if best_fit > self.best_ever_fitness:
            self.best_ever_fitness = best_fit
            self.best_ever_genome = self.genomes[best_idx].clone()

        next_gen: List[NeuralNetwork] = []
        # Elitism: keep top genomes unchanged
        for idx in order[: self.elite_count]:
            next_gen.append(self.genomes[idx].clone())

        # Fill rest via tournament selection, crossover, and mutation
        while len(next_gen) < self.pop_size:
            p1 = self._tournament_select(fitnesses)
            p2 = self._tournament_select(fitnesses)
            child = NeuralNetwork.crossover(p1, p2, self.rng)
            child.mutate(rate=self.mutation_rate, std=self.mutation_std)
            next_gen.append(child)

        self.genomes = next_gen
        self.generation += 1
        return {
            "best": best_fit,
            "avg": avg_fit,
            "best_ever": self.best_ever_fitness,
        }
