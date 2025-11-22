import torch
import torch.nn as nn
import torch.optim as optim

# 1. 模拟一个小小的 NLP 数据集
# --------------------------
# 句子列表
sentences = [
    "i love this movie",    # Positive
    "this is great",        # Positive
    "fantastic result",     # Positive
    "i hate this",          # Negative
    "this is bad",          # Negative
    "terrible movie"        # Negative
]
# 标签: 1 代表 Positive, 0 代表 Negative
labels = [1, 1, 1, 0, 0, 0]

# 2. 数据预处理 (Tokenization & Indexing)
# --------------------------
# 建立一个简单的词典: 单词 -> 数字 ID
word_to_ix = {"<PAD>": 0} # 0 号留给填充位
for sent in sentences:
    for word in sent.split():
        if word not in word_to_ix:
            word_to_ix[word] = len(word_to_ix)

print(f"词典大小: {len(word_to_ix)} 个单词")
print(f"单词映射: {word_to_ix}")

# 把句子变成数字列表
data = []
for sent in sentences:
    idxs = [word_to_ix[w] for w in sent.split()]
    data.append(torch.tensor(idxs, dtype=torch.long))

target = torch.tensor(labels, dtype=torch.float)

# 3. 搭建 NLP 模型 (Model)
# --------------------------
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(TextClassifier, self).__init__()
        # Embedding 层: 把一个数字 ID 变成一个向量
        # 比如 "love" (ID 2) -> [0.1, -0.5, ...]
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # 全连接层: 简单地把向量映射到 1 个输出 (正面/负面概率)
        self.linear = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid() # 把结果压缩到 0~1 之间

    def forward(self, x):
        # x: [单词ID, 单词ID, ...]
        embeds = self.embedding(x) # 得到 [单词数, 向量维度]
        # 简单的做法：把这句话所有单词的向量取平均值，代表整句话的意思
        sentence_embed = torch.mean(embeds, dim=0) 
        out = self.linear(sentence_embed)
        return self.sigmoid(out)

model = TextClassifier(vocab_size=len(word_to_ix), embed_dim=10)

# 4. 训练
# --------------------------
criterion = nn.BCELoss() # 二分类通常用 Binary Cross Entropy
optimizer = optim.SGD(model.parameters(), lr=0.5)

print("\n开始训练 NLP 模型...")
for epoch in range(100):
    total_loss = 0
    for i, sent_tensor in enumerate(data):
        optimizer.zero_grad()
        # 预测
        pred = model(sent_tensor)
        # 算 Loss (注意 target[i] 要变成 shape [1])
        loss = criterion(pred, target[i].view(1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Total Loss: {total_loss:.4f}")

# 5. 测试一下
# --------------------------
print("\n测试新句子 'love this':")
test_sent = torch.tensor([word_to_ix["love"], word_to_ix["this"]], dtype=torch.long)
with torch.no_grad():
    score = model(test_sent).item()
    print(f"正面概率: {score:.4f} ({'Positive' if score > 0.5 else 'Negative'})")