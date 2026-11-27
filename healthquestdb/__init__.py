"""Read and evaluate the HealthQuestDB public-health QA benchmark."""

from .dataset import load_dataset
from .evaluation import evaluate_predictions

__all__ = ["evaluate_predictions", "load_dataset"]
