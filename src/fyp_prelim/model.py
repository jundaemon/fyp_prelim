from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import NDArray
from optuna import TrialPruned
from optuna.trial import Trial
from torch import Tensor, no_grad, save
from torch.nn import Module, Sequential
from torch.nn.modules.loss import _Loss
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader

from fyp_prelim import DEVICE, SEED


def seed_training_env() -> None:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)


class Model:
    def __init__(
        self,
        modules: Sequential,
        loss_fn: _Loss,
        optimizer: Optimizer,
        eval_metric: Callable[[Tensor, Tensor], float],
        epochs: int,
        device: str = DEVICE,
    ) -> None:
        self.model = modules
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.eval_metric = eval_metric
        self.epochs = epochs
        self.device = device

    def train(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        tuning: bool = False,
        trial: Trial | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        train_length = len(train_loader.dataset)  # type: ignore
        valid_length = len(valid_loader.dataset)  # type: ignore
        train_metrics = np.empty(self.epochs)
        valid_metrics = np.empty(self.epochs)

        for i in range(self.epochs):
            # save these to find the training eval metric for each epoch
            train_predicted = torch.empty(train_length, device=self.device)
            train_expected = torch.empty(train_length, device=self.device)

            self.model.train()
            j = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)

                # removes the last dimension so that pred and loss are the same shape
                pred = self.model(X_batch).squeeze(-1)
                loss = self.loss_fn(pred, y_batch)

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                train_predicted[j : j + len(pred)] = pred.detach()
                train_expected[j : j + len(y_batch)] = y_batch.detach()
                j += len(pred)

            curr_train = self.eval_metric(train_predicted, train_expected)
            train_metrics[i] = curr_train

            # save these to find the valid eval metric for each epoch
            valid_predicted = torch.empty(valid_length, device=self.device)
            valid_expected = torch.empty(valid_length, device=self.device)

            self.model.eval()
            with no_grad():
                j = 0
                for X_batch, y_batch in valid_loader:
                    X_batch = X_batch.to(self.device, non_blocking=True)
                    y_batch = y_batch.to(self.device, non_blocking=True)

                    pred = self.model(X_batch).squeeze(-1)

                    # no .detach here because no computation graph was built under no_grad context
                    valid_predicted[j : j + len(pred)] = pred
                    valid_expected[j : j + len(y_batch)] = y_batch
                    j += len(pred)

                curr_valid = self.eval_metric(valid_predicted, valid_expected)
                valid_metrics[i] = curr_valid

                print(f"\n====epoch {i + 1}====")
                print(f"train mae: {curr_train}")
                print(f"valid mae: {curr_valid}\n")

                if tuning:
                    assert isinstance(trial, Trial)

                    trial.report(curr_valid, i)
                    if trial.should_prune():
                        raise TrialPruned()

        # don't return the entire array as trial could be pruned before all epochs elapse
        return train_metrics[: i + 1], valid_metrics[: i + 1]

    def save_model(self, path: str) -> None:
        save(self.model.state_dict(), path)

    def evaluate(self, X_test: Tensor, y_test: Tensor, batch_size: int = 128) -> float:
        preds = []
        self.model.eval()
        with no_grad():
            for i in range(0, len(X_test), batch_size):
                batch_X = X_test[i : i + batch_size].to(self.device)
                batch_pred = self.model(batch_X).squeeze(-1)
                # pass to cpu because y_test is also on cpu
                preds.append(batch_pred.cpu())
        pred = torch.cat(preds)

        return self.eval_metric(pred, y_test)


class LSTMBridge(Module):
    def forward(self, lstm_out: tuple[Tensor, tuple[Tensor, Tensor]]) -> Tensor:
        out, _ = lstm_out
        return out[:, -1, :]
