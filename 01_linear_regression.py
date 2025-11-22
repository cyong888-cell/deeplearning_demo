import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt # 用于画图，如果没有安装可以不画，或者 pip install matplotlib

# 1. 准备数据 (Data)
# --------------------------
# 我们手动制造一些 "假数据"，就像是真实的 y = 2x + 1
# torch.rand(100, 1) 生成100个 0到1之间的随机数
x_train = torch.rand(100, 1) 
# y = 2x + 1 + 噪音 (为了模拟真实世界的不完美数据)
y_train = 2 * x_train + 1 + 0.1 * torch.randn(100, 1)

# 2. 搭建模型 (Model)
# --------------------------
# nn.Linear(1, 1) 表示输入是1维(x)，输出也是1维(y)
# 这就是一个最简单的 y = wx + b 结构
model = nn.Linear(1, 1)

# 3. 定义损失函数 (Loss) 和 优化器 (Optimizer)
# --------------------------
# MSELoss: 均方误差 (Mean Squared Error)，计算预测值和真实值的差距
criterion = nn.MSELoss()
# SGD: 随机梯度下降。lr=0.1 是学习率，步子迈多大
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. 开始训练 (Training Loop)
# --------------------------
print("开始训练...")
for epoch in range(1000): # 训练 1000 次
    # a. 前向传播：把 x 喂给模型，算出预测的 y
    y_pred = model(x_train)
    
    # b. 计算损失：看看预测的 y 和真实的 y 差多少
    loss = criterion(y_pred, y_train)
    
    # c. 反向传播三步走 (死记硬背这三行)
    optimizer.zero_grad() # 1. 清空上一次的梯度
    loss.backward()       # 2. 自动算出梯度 (告诉参数该怎么调)
    optimizer.step()      # 3. 更新参数 (朝着减少错误的方向走一步)

    # 每 100 次打印一下进度
    if (epoch + 1) % 100 == 0:
        # item() 把 tensor 里的数字取出来
        print(f'Epoch [{epoch+1}/1000], Loss: {loss.item():.4f}')

# 5. 看看结果
# --------------------------
#以此查看训练出来的权重(w)和偏置(b)，应该接近 2 和 1
w, b = model.parameters()
print(f"\n训练完成! 真实公式: y = 2x + 1")
print(f"机器猜出的公式: y = {w.item():.2f}x + {b.item():.2f}")