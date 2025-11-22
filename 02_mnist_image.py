import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. 准备数据 (Data)
# --------------------------
# 转换器：把图片变成 Tensor，并归一化 (让数值在 0-1 之间或者更标准的分布)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # MNIST 的均值和标准差
])

# 下载训练集
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# DataLoader: 帮我们把数据分成一小批一小批 (Batch)，每次读 64 张图
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 2. 搭建神经网络 (Model)
# --------------------------
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        # 这是一个简单的 3 层全连接网络
        # 输入层: 28*28=784 个像素点
        # 隐藏层 1: 128 个神经元
        # 隐藏层 2: 64 个神经元
        # 输出层: 10 个神经元 (代表数字 0-9 的概率)
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU() # 激活函数

    def forward(self, x):
        # x 的形状是 [64, 1, 28, 28]，要展平成 [64, 784]
        x = x.view(-1, 784) 
        x = self.relu(self.fc1(x)) # 第一层推演 + 激活
        x = self.relu(self.fc2(x)) # 第二层推演 + 激活
        x = self.fc3(x)            # 第三层输出 (不需要激活，最后用 CrossEntropy)
        return x

model = SimpleNet()

# 3. 定义损失和优化器
# --------------------------
criterion = nn.CrossEntropyLoss() # 分类问题标准 Loss
optimizer = optim.Adam(model.parameters(), lr=0.001) # Adam 通常比 SGD 更快收敛

# 4. 训练 (Training)
# --------------------------
print("开始训练 Neural Network (可能需要几分钟)...")
for epoch in range(3): # 为了演示，只练 3 轮
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch+1}: [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.4f}')

print("训练结束！")