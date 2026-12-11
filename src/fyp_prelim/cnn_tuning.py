from optuna import create_study
from optuna.trial import Trial
from torch.nn import Conv1d, Flatten, Linear, MaxPool1d, MSELoss, ReLU, Sequential
from torch.optim import AdamW
from torch.utils.data import DataLoader

from fyp_prelim import DB_NAME, DEVICE
from fyp_prelim.data import Querier, hist_pipeline, mae
from fyp_prelim.model import Model, seed_training_env


def create_modules() -> Sequential:
    return Sequential(
        Conv1d(1, 6, 5),
        ReLU(),
        MaxPool1d(2, 2),
        Conv1d(6, 16, 5),
        ReLU(),
        MaxPool1d(2, 2),
        Flatten(),
        Linear(1_952, 84),
        ReLU(),
        Linear(84, 10),
        ReLU(),
        Linear(10, 1),
    )


def objective(
    trial: Trial, train_loader: DataLoader, valid_loader: DataLoader
) -> float:
    seed_training_env()
    lr = trial.suggest_float("lr", 1e-5, 0.1, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 0.01, log=True)
    epochs = trial.suggest_int("epochs", 10, 100)

    modules = create_modules()
    modules.to(DEVICE)
    model = Model(
        modules=modules,
        loss_fn=MSELoss(),
        optimizer=AdamW(modules.parameters(), lr=lr, weight_decay=weight_decay),
        eval_metric=mae,
        epochs=epochs,
    )
    _, valid_mae = model.train(
        train_loader=train_loader,
        valid_loader=valid_loader,
        tuning=True,
        trial=trial,
    )

    return valid_mae.min()


if __name__ == "__main__":
    querier = Querier(name=DB_NAME)
    X, y = querier.retrieve_histograms()
    train_loader, valid_loader, _, _ = hist_pipeline(X=X, y=y)

    study = create_study(direction="minimize")
    study.optimize(
        func=lambda trial: objective(trial, train_loader, valid_loader),
        n_trials=50,
    )

    print("\n====study results====")
    print(f"best lr = {study.best_params['lr']}")
    print(f"best weight_decay = {study.best_params['weight_decay']}")
    print(f"best epochs = {study.best_params['epochs']}")
    print(f"lowest mae = {study.best_value}\n")
    # ====study results====
    # best lr = 0.006650654231846552
    # best weight_decay = 6.59178074013922e-05
    # best epochs = 81
    # lowest mae = 0.016453059390187263
