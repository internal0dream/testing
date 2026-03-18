import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
#openpyxl

test_size = 0.15

df = pd.read_excel("Errikos_Ntynan.xlsx", sheet_name="Sheet1")



df.columns = ['date','AvgWide', 'AvgLo', 'AvgHi', 'PeakWide', 'PeakLo', 'PeakHi']
df['date'] = pd.to_datetime(df['date'])

#Smooth out the data and normalize them
df['AvgWide'] = df['AvgWide'].rolling(window=17, center=True).median()
mean1 = np.mean(df['AvgWide'][0:int(len(df)*(1-test_size))])
std1 = np.std(df['AvgWide'][0:int(len(df)*(1-test_size))])
df['AvgWide'] = (df['AvgWide'] - mean1) / std1

df['AvgLo'] = df['AvgLo'].rolling(window=17, center=True).median()
mean2 = np.mean(df['AvgLo'][0:int(len(df)*(1-test_size))])
std2 = np.std(df['AvgLo'][0:int(len(df)*(1-test_size))])
df['AvgLo'] = (df['AvgLo'] - mean2) / std2

df['AvgHi'] = df['AvgHi'].rolling(window=17, center=True).median()
mean3 = np.mean(df['AvgHi'][0:int(len(df)*(1-test_size))])
std3 = np.std(df['AvgHi'][0:int(len(df)*(1-test_size))])
df['AvgHi'] = (df['AvgHi'] - mean3) / std3

df.dropna(inplace=True)


df = df.sort_values('date').reset_index(drop=True)
df = df[0:300000]
df['delta'] = df['date'].diff()
df['group'] = (df['delta'] > pd.Timedelta(minutes=6)).cumsum()

#len of df before 150718
print("len of df before cleaning: ", len(df))
window_size = 80 #8 hours
for i in range(max(df['group'])):
    if(len(df[df['group'] == i]) < window_size):
        #drop that group
        df = df[df['group'] != i]
print("len of df after cleaning: ", len(df))

#Make the Inputs and Outputs
X = df.drop(['AvgWide','PeakWide', 'PeakLo', 'PeakHi'], axis=1)
X = X.drop('date', axis=1)
X = X.drop('group', axis=1)
X = X.drop('delta', axis=1)
Y = df['AvgWide']


X_train, X_test, Y_train, Y_test = train_test_split(
    X.values, Y.values, test_size=test_size, shuffle=False
)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset


torch.backends.cudnn.enabled = True
# Υποθέτουμε ότι τα X_train, Y_train, X_test, Y_test είναι ήδη NumPy arrays
# και ότι το X έχει shape [samples, 3] (δηλαδή 3 features)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# ----- Δημιουργία παραθύρων -----
def create_sequences(X, Y, window_size, group_ids):
    Xs, Ys, groups = [], [], []
    for i in range(len(X) - window_size):
        # Check if this window belongs to a single group
        window_groups = group_ids[i:i+window_size]
        if np.all(window_groups == window_groups[0]):
            Xs.append(X[i:i+window_size])
            Ys.append(Y[i:i+window_size])
            groups.append(window_groups[0])  # store group ID
    return np.array(Xs), np.array(Ys), np.array(groups)


batch_size = 1024


X_seq, Y_seq, _ = create_sequences(X_train, Y_train, window_size, df['group'].values)
print("len of X_seq: ", len(X_seq))

#X_seq = [add_noise(x) for x in X_seq]  # Add noise to each sequence


X_seq = torch.tensor(X_seq, dtype=torch.float32)
Y_seq = torch.tensor(Y_seq, dtype=torch.float32).unsqueeze(2)  # shape: [samples, window_size, 1]

train_dataset = TensorDataset(X_seq, Y_seq)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ----- Ορισμός LSTM μοντέλου -----
class LSTMNetwork(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMNetwork, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def add_noise(self, x, noise_level):
        if noise_level == 0:
            return x
        noise = torch.randn_like(x) * noise_level
        return x + noise
    
    def forward(self, x):
        x = x.contiguous()
        if self.training:
            x = self.add_noise(x, noise_level=0.2)  # Add noise only during training
        out, _ = self.lstm(x)
        out = self.fc(out)
        return out

model = LSTMNetwork().to(device)
criterion = nn.MSELoss()
#criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----- Εκπαίδευση -----
print("🚀 Training starting...")
for epoch in range(50):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        output = model(xb)
        if output.shape != yb.shape:
            yb = yb.view_as(output)
        loss = criterion(output, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.5f}")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score

# ----- Evaluation -----
model.eval()

# ----- Create sequences from test set -----
# Important: since df['group'] contains both train and test groups,
# we extract only the part corresponding to the test set
group_ids_test = df['group'].values[len(X_train):]  # aligned with X_test, Y_test
X_test_seq, Y_test_seq, _ = create_sequences(X_test, Y_test, window_size, group_ids_test)

X_test_seq_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
Y_test_seq_tensor = torch.tensor(Y_test_seq, dtype=torch.float32).unsqueeze(2).to(device)

# ----- Prediction -----
with torch.no_grad():
    y_pred_test = model(X_test_seq_tensor)

# Bring to CPU for evaluation
y_pred_test_np = y_pred_test.squeeze(2).cpu().numpy()
y_pred_test_np = y_pred_test_np[:,-1]

Y_test_np = Y_test_seq_tensor.squeeze(2).cpu().numpy()
Y_test_np = Y_test_np[:,-1]

# ----- Evaluation on training set (already correct) -----
from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)

y_pred_train_all = []
model.eval()
with torch.no_grad():
    for xb, _ in train_loader:
        xb = xb.to(device)
        out = model(xb)
        y_pred_train_all.append(out.cpu())

# Concatenate predictions
y_pred_train = torch.cat(y_pred_train_all, dim=0)  # shape: [num_windows, window_size, 1]
y_pred_train_np = y_pred_train.squeeze(2).numpy()

y_pred_train_np = y_pred_train_np[:,-1]


# Flatten ground truth
Y_train_np = Y_seq.squeeze(2).numpy()

Y_train_np = Y_train_np[:,-1]


Y_test_np = Y_test_np*std1 + mean1
Y_train_np = Y_train_np*std1 + mean1
y_pred_test_np = y_pred_test_np*std1 + mean1
y_pred_train_np = y_pred_train_np*std1 + mean1

# ----- Metrics -----
mse_test = mean_squared_error(Y_test_np, y_pred_test_np)
mse_train = mean_squared_error(Y_train_np, y_pred_train_np)
mae_test = mean_absolute_error(Y_test_np, y_pred_test_np)
mae_train = mean_absolute_error(Y_train_np, y_pred_train_np)
r2_test = r2_score(Y_test_np, y_pred_test_np)
r2_train = r2_score(Y_train_np, y_pred_train_np)
expl_var_test = explained_variance_score(Y_test_np, y_pred_test_np)
expl_var_train = explained_variance_score(Y_train_np, y_pred_train_np)

print(f"#📊 Test Mean Squared Error (MSE): {mse_test:.5f}")
print(f"#📊 Train Mean Squared Error (MSE): {mse_train:.5f}")
print(f"#📊 Test Mean Absolute Error (MAE): {mae_test:.5f}")
print(f"#📊 Train Mean Absolute Error (MAE): {mae_train:.5f}")
print(f"#📊 Test R² Score: {r2_test:.5f}")
print(f"#📊 Train R² Score: {r2_train:.5f}")
print(f"#📊 Test Explained Variance Score: {expl_var_test:.5f}")
print(f"#📊 Train Explained Variance Score: {expl_var_train:.5f}")

# ----- Plotting -----
plt.figure(figsize=(14, 6))

# 1. True vs Predicted
frame = 30000
frame_size = 33000

plt.subplot(2, 1, 1)
plt.plot(Y_test_np.flatten()[frame:frame+frame_size], label='True', linewidth=2)
plt.plot(y_pred_test_np.flatten()[frame:frame+frame_size], label='Predicted', linestyle='--')
plt.title("True vs Predicted Signal on Test Set")
plt.xlabel("Time Step")
plt.ylabel("Normalized Signal")
plt.legend()
plt.grid(True)


# 2. Residuals
residuals = Y_test_np.flatten()[frame:frame+frame_size] - y_pred_test_np.flatten()[frame:frame+frame_size]
plt.subplot(2, 1, 2)
plt.plot(residuals, label='Residuals', color='red')
plt.axhline(0, color='black', linestyle='--')
plt.title("Prediction Residuals")
plt.xlabel("Time Step")
plt.ylabel("Error")
plt.legend()
plt.grid(True)

plt.tight_layout()



plt.figure(figsize=(14, 6))

# 1. True vs Predicted
frame = 2000
frame_size = 5000

plt.subplot(2, 1, 1)
plt.plot(Y_train_np.flatten()[frame:frame+frame_size], label='True', linewidth=2)
plt.plot(y_pred_train_np.flatten()[frame:frame+frame_size], label='Predicted', linestyle='--')
plt.title("True vs Predicted Signal on Training Set")
plt.xlabel("Time Step")
plt.ylabel("Normalized Signal")
plt.legend()
plt.grid(True)


# 2. Residuals
residuals = Y_train_np.flatten()[frame:frame+frame_size] - y_pred_train_np.flatten()[frame:frame+frame_size]
plt.subplot(2, 1, 2)
plt.plot(residuals, label='Residuals', color='red')
plt.axhline(0, color='black', linestyle='--')
plt.title("Prediction Residuals")
plt.xlabel("Time Step")
plt.ylabel("Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()