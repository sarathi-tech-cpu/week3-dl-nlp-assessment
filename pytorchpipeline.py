import copy
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

data = load_breast_cancer()
X_train, X_val, y_train, y_val = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = CsvDataset(X_train, y_train)
val_ds = CsvDataset(X_val, y_val)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

class MLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(X_train.shape[1])
param_count = sum(p.numel() for p in model.parameters())
print(f"Params: {param_count:,}")

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def eval_accuracy(net, loader):
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            preds = (torch.sigmoid(net(xb)) >= 0.5).float()
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return correct / total

best_val_acc = 0.0
best_epoch = 0
best_weights = None
patience = 10
wait = 0

for epoch in range(1, 41):
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)

    train_loss = running_loss / len(train_ds)
    val_acc = eval_accuracy(model, val_loader)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch
        best_weights = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

    if wait >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

print(f"\nParams: {param_count:,} | Best val accuracy {best_val_acc:.2f} at epoch {best_epoch}")

save_path = "mlp_breast_cancer.pt"
torch.save(best_weights, save_path)

reloaded_model = MLP(X_train.shape[1])
reloaded_model.load_state_dict(torch.load(save_path, weights_only=True))
reloaded_acc = eval_accuracy(reloaded_model, val_loader)
print(f"Reloaded model accuracy: {reloaded_acc:.2f} ({'identical' if reloaded_acc == best_val_acc else 'differs'})")
lr_clf = LogisticRegression(max_iter=1000)
lr_clf.fit(X_train, y_train)
lr_acc = accuracy_score(y_val, lr_clf.predict(X_val))
print(f"Scikit-learn Logistic Regression accuracy: {lr_acc:.2f}")