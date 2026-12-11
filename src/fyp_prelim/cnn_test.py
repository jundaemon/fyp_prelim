from torch.nn import MSELoss
from torch.optim import AdamW

from fyp_prelim import DB_NAME, DEVICE
from fyp_prelim.cnn_tuning import create_modules
from fyp_prelim.data import Querier, hist_pipeline, mae
from fyp_prelim.graph import save_results
from fyp_prelim.model import Model, seed_training_env

if __name__ == "__main__":
    querier = Querier(name=DB_NAME)
    X, y = querier.retrieve_histograms()
    train_loader, valid_loader, X_test, y_test = hist_pipeline(X, y)

    seed_training_env()
    modules = create_modules()
    modules.to(DEVICE)
    model = Model(
        modules=modules,
        loss_fn=MSELoss(),
        optimizer=AdamW(params=modules.parameters(), lr=0.00665, weight_decay=6.59e-5),
        eval_metric=mae,
        epochs=80,
    )
    train_mae, valid_mae = model.train(
        train_loader=train_loader, valid_loader=valid_loader
    )

    save_results(train=train_mae, valid=valid_mae, metric="mae", path="graphs/cnn.png")
    print(f"\ntest mae = {model.evaluate(X_test, y_test)}\n")
    # test mae = 0.016667073592543602
    model.save_model(path="weights/cnn.pth")
