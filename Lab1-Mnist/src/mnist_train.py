import torch
import torch.nn as nn
import torch.utils.data as Data
import torchvision
import torchvision.transforms as transforms


EPOCH = 2
BATCH_SIZE = 50
LR = 0.001


train_data = torchvision.datasets.MNIST(
    root='./data/', 
    train=True, 
    transform=transforms.ToTensor(), 
    download=True
)

train_loader = Data.DataLoader(
    dataset=train_data, 
    batch_size=BATCH_SIZE, 
    shuffle=True
)

test_data = torchvision.datasets.MNIST(root='./data/', train=False, transform=transforms.ToTensor())
test_loader = Data.DataLoader(dataset=test_data, batch_size=BATCH_SIZE, shuffle=False)


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 5, 1, 2), # 输入(1,28,28), 输出(16,28,28)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2) # 输出(16,14,14)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 5, 1, 2), # 输出(32,14,14)
            nn.ReLU(),
            nn.MaxPool2d(2) # 输出(32,7,7)
        )

        self.out = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        output = self.out(x)
        return output

cnn = CNN()


optimizer = torch.optim.Adam(cnn.parameters(), lr=LR)
loss_func = nn.CrossEntropyLoss()


for epoch in range(EPOCH):
    for step, (bx, by) in enumerate(train_loader):
        output = cnn(bx)
        loss = loss_func(output, by)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 100 == 0:
            cnn.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for tx, ty in test_loader:
                    t_out = cnn(tx)
                    pred = torch.max(t_out, 1)[1]
                    correct += (pred == ty).sum().item()
                    total += ty.size(0)
            accuracy = correct / total
            print(f'Epoch: {epoch} | Loss: {loss.item():.4f} | Accuracy: {accuracy:.4f}')
            cnn.train()


torch.save(cnn.state_dict(), 'cnn.pth')
print("Model saved to cnn.pth")