import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt

# 修复字体警告
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 步骤1: 加载纳斯达克数据并聚合为月度
nasdaq = pd.read_csv('NASDAQ Composite Historical Data.csv')
nasdaq['Date'] = pd.to_datetime(nasdaq['Date'], format='%m/%d/%Y')
nasdaq.set_index('Date', inplace=True)
nasdaq = nasdaq[['Price']].sort_index(ascending=True)
nasdaq['Price'] = nasdaq['Price'].str.replace(',', '').astype(float) if isinstance(nasdaq['Price'].iloc[0], str) else nasdaq['Price']
nasdaq_monthly = nasdaq.resample('ME').last()  # 使用每月最后一天收盘价

# 加载外部数据（已为月度）
gdp = pd.read_csv('GDP.csv')
gdp['Date'] = pd.to_datetime(gdp['observation_date'])
gdp.set_index('Date', inplace=True)
gdp = gdp[['GDP']].resample('ME').ffill().bfill()

unrate = pd.read_csv('UNRATE.csv')
unrate['Date'] = pd.to_datetime(unrate['observation_date'])
unrate.set_index('Date', inplace=True)
unrate = unrate[['UNRATE']].resample('ME').ffill().bfill()

fedfunds = pd.read_csv('FEDFUNDS.csv')
fedfunds['Date'] = pd.to_datetime(fedfunds['observation_date'])
fedfunds.set_index('Date', inplace=True)
fedfunds = fedfunds[['FEDFUNDS']].resample('ME').ffill().bfill()

sofr = pd.read_csv('daily.csv')
sofr['Date'] = pd.to_datetime(sofr['observation_date'])
sofr.set_index('Date', inplace=True)
sofr = sofr[['SOFR']].resample('ME').mean()  # 月平均SOFR

# 修复文件名，确保文件存在
try:
    daily7 = pd.read_csv('daily_7_day.csv')  # 修改文件名以避免逗号问题
    daily7['Date'] = pd.to_datetime(daily7['observation_date'])
    daily7.set_index('Date', inplace=True)
    daily7 = daily7[['DFF', 'DFEDTARU', 'DFEDTARL', 'IORB']].resample('ME').mean()  # 月平均
except FileNotFoundError:
    print("错误：无法找到 'daily_7_day.csv' 文件，请确保文件名称正确并位于指定目录。")
    raise

# 合并数据并验证维度
combined_data = nasdaq_monthly.join([gdp, unrate, fedfunds, sofr, daily7], how='inner').ffill().bfill()
combined_data = combined_data.dropna()
print(f"合并后的数据维度: {combined_data.shape}")
print("合并后列名:", combined_data.columns.tolist())
input_dim = combined_data.shape[1]  # 动态设置input_dim

# 步骤2: 数据预处理（标准化每个特征）
scalers = [MinMaxScaler() for _ in range(input_dim)]
data_scaled = np.zeros_like(combined_data)
for i in range(input_dim):
    data_scaled[:, i] = scalers[i].fit_transform(combined_data.iloc[:, i].values.reshape(-1, 1)).flatten()

price_scaler = scalers[0]  # Price的scaler，用于逆变换

def create_sequences(data, seq_length=6):  # 调整为6个月
    sequences, labels = [], []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i + seq_length])
        labels.append(data[i + seq_length, 0])  # 预测Price
    return np.array(sequences), np.array(labels)

seq_length = 6
sequences, labels = create_sequences(data_scaled, seq_length)
print(f"序列长度: {len(sequences)}, 标签长度: {len(labels)}")

# 数据集类
class TimeSeriesDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# Attention层
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        attn_weights = torch.softmax(self.attn(lstm_output), dim=1)
        context = torch.sum(attn_weights * lstm_output, dim=1)
        return context

# 全新架构: LSTM with Attention
class LSTMAttentionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, dropout=dropout, batch_first=True)
        self.attention = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_out = self.attention(lstm_out)
        return self.fc(attn_out)

# 步骤4: 时间序列交叉验证训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
torch.backends.cudnn.benchmark = True

tscv = TimeSeriesSplit(n_splits=5)
rmse_scores = []
mae_scores = []
r2_scores = []
mape_scores = []

for train_index, test_index in tscv.split(sequences):
    train_seq, test_seq = sequences[train_index], sequences[test_index]
    train_label, test_label = labels[train_index], labels[test_index]

    train_dataset = TimeSeriesDataset(train_seq, train_label)
    test_dataset = TimeSeriesDataset(test_seq, test_label)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)  # 调整batch_size
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = LSTMAttentionModel(input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=0.01)  # 调整lr和weight_decay
    scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

    epochs = 200  # 增加epoch上限
    best_loss = float('inf')
    patience = 20
    counter = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for seq, label in train_loader:
            seq, label = seq.to(device), label.to(device)
            optimizer.zero_grad()
            output = model(seq)
            label = label.unsqueeze(1)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(train_loader)
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f'Fold {tscv.n_splits}, Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}')
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            print(f'Fold {tscv.n_splits}, Early stopping at epoch {epoch+1}')
            break

    # 评估当前折叠
    model.eval()
    test_pred = []
    test_actual = []
    with torch.no_grad():
        for seq, label in test_loader:
            seq, label = seq.to(device), label.to(device)
            pred = model(seq)
            test_pred.append(pred.cpu().numpy())
            test_actual.append(label.cpu().numpy())

    test_pred = np.concatenate(test_pred)
    test_actual = np.concatenate(test_actual)
    
    # 逆变换：垫零(input_dim-1)列
    test_pred_padded = np.hstack((test_pred, np.zeros((len(test_pred), input_dim-1))))
    test_actual_padded = np.hstack((test_actual.reshape(-1,1), np.zeros((len(test_actual), input_dim-1))))
    test_pred_inverse = price_scaler.inverse_transform(test_pred_padded)[:, 0]
    test_actual_inverse = price_scaler.inverse_transform(test_actual_padded)[:, 0]

    rmse = np.sqrt(np.mean((test_pred_inverse - test_actual_inverse)**2))
    mae = mean_absolute_error(test_actual_inverse, test_pred_inverse)
    r2 = r2_score(test_actual_inverse, test_pred_inverse)
    mape = np.mean(np.abs((test_actual_inverse - test_pred_inverse) / test_actual_inverse)) * 100 if np.all(test_actual_inverse != 0) else 0

    rmse_scores.append(rmse)
    mae_scores.append(mae)
    r2_scores.append(r2)
    mape_scores.append(mape)

# 输出平均指标
print(f'Average Root Mean Squared Error: {np.mean(rmse_scores):.2f}')
print(f'Average Mean Absolute Error: {np.mean(mae_scores):.2f}')
print(f'Average R² Score: {np.mean(r2_scores):.4f}')
print(f'Average Mean Absolute Percentage Error: {np.mean(mape_scores):.2f}%')

# 步骤5: 使用完整数据训练最终模型进行预测
final_train_dataset = TimeSeriesDataset(sequences, labels)
final_train_loader = DataLoader(final_train_dataset, batch_size=16, shuffle=True)  # 调整batch_size

final_model = LSTMAttentionModel(input_dim).to(device)
final_optimizer = torch.optim.Adam(final_model.parameters(), lr=0.0002, weight_decay=0.01)
final_scheduler = CosineAnnealingLR(final_optimizer, T_max=100, eta_min=1e-6)

epochs = 200
best_loss = float('inf')
patience = 20
counter = 0
for epoch in range(epochs):
    final_model.train()
    epoch_loss = 0
    for seq, label in final_train_loader:
        seq, label = seq.to(device), label.to(device)
        final_optimizer.zero_grad()
        output = final_model(seq)
        label = label.unsqueeze(1)
        loss = criterion(output, label)
        loss.backward()
        final_optimizer.step()
        epoch_loss += loss.item()
    epoch_loss /= len(final_train_loader)
    final_scheduler.step()
    if (epoch + 1) % 10 == 0:
        print(f'Final Model Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}')
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        counter = 0
    else:
        counter += 1
    if counter >= patience:
        print(f'Final Model Early stopping at epoch {epoch+1}')
        break

# 步骤6: 未来10个月预测（以月为单位）
last_seq = data_scaled[-seq_length:].reshape(1, seq_length, input_dim)
future_preds = []
final_model.eval()
mean_price = data_scaled[-12:, 0].mean()  # 最近1年Price均值
std_price = data_scaled[-12:, 0].std()    # 最近1年Price标准差
with torch.no_grad():
    current_seq = last_seq.copy()
    window_size = 5
    for _ in range(10):  # 预测10月
        current_seq_tensor = torch.tensor(current_seq, dtype=torch.float32).to(device)
        pred = final_model(current_seq_tensor).cpu().numpy()
        if len(future_preds) >= window_size:
            window_mean = np.mean(future_preds[-window_size:])
            pred_smoothed = 0.9 * pred[0, 0] + 0.1 * window_mean
        else:
            pred_smoothed = 0.9 * pred[0, 0] + 0.1 * mean_price
        future_preds.append(pred_smoothed)
        current_seq = np.roll(current_seq, -1, axis=1)
        current_seq[0, -1, 0] = pred_smoothed
        current_seq[0, -1, 1:input_dim] = data_scaled[-1, 1:input_dim]  # 填充外部特征

# 逆变换：使用Price的scaler
future_preds_padded = np.hstack((np.array(future_preds).reshape(-1,1), np.zeros((10, input_dim-1))))
future_preds_inverse = price_scaler.inverse_transform(future_preds_padded)[:, 0]  # 使用Price scaler

future_dates = pd.date_range(start='2025-08-31', periods=10, freq='ME')  # 以月为单位，从8月开始
print("\n未来10个月预测收盘价（月结束日）：")
for date, price in zip(future_dates, future_preds_inverse):
    print(f"{date.strftime('%Y-%m-%d')}: {price:.2f}")