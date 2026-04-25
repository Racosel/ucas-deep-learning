import os
# 缓解系统底层的 CUDA 内存碎片化现象
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from einops import rearrange
from einops.layers.torch import Rearrange
from tqdm import tqdm

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# ==========================================
# 1. 核心网络组件定义 (包含 FlashAttention 优化)
# ==========================================

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.dropout_p = dropout 

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        # 核心算子替换：调用底层融合的 scaled_dot_product_attention
        # 该算子避免了显式实例化庞大的注意力矩阵，极大提升计算效率并压缩显存
        out = F.scaled_dot_product_attention(
            q, k, v, 
            dropout_p=self.dropout_p if self.training else 0.0
        )

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))
            
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        x += self.pos_embedding
        x = self.dropout(x)

        x = self.transformer(x)
        x = x.mean(dim=1) 
        
        x = self.to_latent(x)
        return self.mlp_head(x)

# ==========================================
# 2. 数据流与主控逻辑 (高吞吐量配置)
# ==========================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_acc = 0  

    trans_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    trans_valid = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 性能调优参数区
    batch_size = 64          # 物理批次大小，若显存充足可进一步上调至 128
    accumulation_steps = 4   # 梯度累加步数，64 * 4 = 256 (等效 Batch Size)
    num_workers = 4          # 数据预处理线程数
    prefetch_factor = 2      # 提前提取批次数，消除 GPU 数据饥饿等待时间

    trainset = torchvision.datasets.CIFAR10(root='./cifar10', train=True, download=True, transform=trans_train)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, 
        persistent_workers=True, prefetch_factor=prefetch_factor
    )

    testset = torchvision.datasets.CIFAR10(root='./cifar10', train=False, download=True, transform=trans_valid)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size * 2, shuffle=False, 
        num_workers=num_workers, pin_memory=True, 
        persistent_workers=True, prefetch_factor=prefetch_factor
    )

    net = ViT(
        image_size=224, patch_size=16, num_classes=10,
        dim=256, depth=6, heads=8, mlp_dim=512,
        dropout=0.1, emb_dropout=0.1
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler()
    
    def train(epoch):
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        
        optimizer.zero_grad()
        
        # mininterval 控制刷新频率，降低主线程 CPU 开销
        loop = tqdm(enumerate(trainloader), total=len(trainloader), leave=False, mininterval=2.0)
        for batch_idx, (inputs, targets) in loop:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast():
                outputs = net(inputs)
                loss = criterion(outputs, targets)
                loss = loss / accumulation_steps

            scaler.scale(loss).backward()

            if ((batch_idx + 1) % accumulation_steps == 0) or (batch_idx + 1 == len(trainloader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * accumulation_steps
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            loop.set_description(f"Epoch {epoch} Train - Loss: {train_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.3f}%")

    def test(epoch):
        nonlocal best_acc
        net.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            loop = tqdm(enumerate(testloader), total=len(testloader), leave=False, mininterval=2.0)
            for batch_idx, (inputs, targets) in loop:
                inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = net(inputs)
                    loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                loop.set_description(f"Epoch {epoch} Valid - Loss: {test_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.3f}%")

        acc = 100. * correct / total
        
        if acc > best_acc:
            state = {
                'net': net.state_dict(),
                'acc': acc,
                'epoch': epoch,
            }
            os.makedirs('checkpoint', exist_ok=True)
            torch.save(state, './checkpoint/vit-ckpt.t7')
            best_acc = acc
            
        print(f"Epoch {epoch} Summary - Val Loss: {test_loss/len(testloader):.4f} | Val Acc: {acc:.2f}% | Best Acc: {best_acc:.2f}%")

    start_epoch = 0
    epochs = 50
    for epoch in range(start_epoch, start_epoch + epochs):
        train(epoch)
        test(epoch)

# 确保在特定操作系统下多进程队列的正常初始化
if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    main()