import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from preprocess import load_data

class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

def main():
    X_train, X_test, y_train, y_test = load_data("data/creditcard.csv")

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)

    model = FraudNet()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/10 | Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "results/fraud_model.pth")
    print("Model trained and saved.")

if __name__ == "__main__":
    main()
