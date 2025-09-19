from MLP import four_layer_perceptron
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

housing = fetch_california_housing()
X = housing.data
y = housing.target

mlp = four_layer_perceptron(X.shape[1], 128, 128, 1).to(device)

epochs = 100
optimizer = torch.optim.Adam(mlp.parameters(), lr=0.01)
criterion = torch.nn.MSELoss()

epoch_train_loss = []
epoch_test_loss = []

for epoch in range(epochs):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = epoch)
    X_train = torch.from_numpy(X_train).float().to(device)
    X_test = torch.from_numpy(X_test).float().to(device)
    y_train = torch.from_numpy(y_train).float().to(device)
    y_test = torch.from_numpy(y_test).float().to(device)

    optimizer.zero_grad()
    y_pred = mlp(X_train)
    train_loss = criterion(y_pred, y_train)
    train_loss.backward()
    optimizer.step()
    epoch_train_loss.append(train_loss.item())

    with torch.no_grad():
        y_pred = mlp(X_test)
        test_loss = criterion(y_pred, y_test)
        epoch_test_loss.append(test_loss.item())
        if (epoch+1) % 10 == 0:
            print(f'Epoch {epoch+1} TrainLoss: {train_loss.item()}, TestLoss: {test_loss.item()}')

epoch_x = list(range(epochs))
plt.plot(epoch_x, epoch_train_loss, color='#9A2E2E', alpha=0.5, label='TrainLoss')
plt.plot(epoch_x, epoch_test_loss, color='cyan', alpha=0.5, label='TestLoss')
plt.legend()
plt.title('Loss per Epoch')
plt.savefig('loss(MLP).png')
plt.show()