import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# -----------------------
# Load data
# -----------------------
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1).values
y = df["Class"].values

# -----------------------
# Train / test split (STRATIFIED)
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------
# Scaling (CRITICAL in finance)
# -----------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------
# Torch tensors
# -----------------------
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# -----------------------
# Fraud model (NO Sigmoid)
# -----------------------
class FraudNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)  # logits
        )

    def forward(self, x):
        return self.net(x)

model = FraudNet(X_train.shape[1])

# -----------------------
# Loss with class imbalance
# -----------------------
pos_weight = torch.tensor([len(y_train) / y_train.sum()])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -----------------------
# Training loop
# -----------------------
for epoch in range(10):
    optimizer.zero_grad()
    logits = model(X_train)
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/10 | Loss: {loss.item():.4f}")

# -----------------------
# Evaluation (LOW THRESHOLD)
# -----------------------
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(X_test)).numpy().ravel()
    preds = (probs > 0.2).astype(int)  # KEY CHANGE

print("\nClassification Report:")
print(classification_report(y_test.numpy(), preds, digits=4))

print("ROC-AUC:", roc_auc_score(y_test.numpy(), probs))
