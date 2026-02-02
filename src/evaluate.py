import torch
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from preprocess import load_data
from train import FraudNet

def main():
    _, X_test, _, y_test = load_data("data/creditcard.csv")

    model = FraudNet()
    model.load_state_dict(torch.load("results/fraud_model.pth"))
    model.eval()

    X_test = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        scores = torch.sigmoid(model(X_test)).numpy().ravel()

    preds = (scores > 0.5).astype(int)

    print(classification_report(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, scores))

if __name__ == "__main__":
    main()
