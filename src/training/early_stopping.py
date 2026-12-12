from __future__ import annotations


class EarlyStopping:
    def __init__(
        self,
        patience: int = 20,
        mode: str = "max",
        min_delta: float = 1e-6,
    ) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta

        self.best_score = None
        self.counter = 0
        self.should_stop = False

        if mode not in {"max", "min"}:
            raise ValueError("mode must be either 'max' or 'min'")

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return self.should_stop