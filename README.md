# SRFM-Net Baseline

独立的双时相二值变化检测基线，默认模型名为 abs_upernet，参数量为 13,711,170。网络结构与原项目的 abs_upernet 分支一致。

## 模型

两幅 RGB 影像分别经过同一个 ResNet-18 编码器。对四个尺度的对应特征逐元素取绝对差，再由标准 UPerNet 预测变化图。编码器通道为 64、128、256、512，对应步长为 4、8、16、32。解码器采用金字塔池化和特征金字塔，融合宽度为 128，输出经双线性插值恢复到输入尺寸。

模型和解码器集中在 models/baseline.py。该文件可以单独使用，仅依赖 PyTorch 和 torchvision。模型返回仅含一个张量的列表，形状为 [B, 2, H, W]，类别 0 表示未变化，类别 1 表示变化。

~~~python
import torch
from models.baseline import AbsoluteDifferenceNet

model = AbsoluteDifferenceNet(pretrained=False).eval()
a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
with torch.no_grad():
    logits = model(a, b)[0]
    prediction = logits.argmax(dim=1)
~~~

## 运行

在 PyCharm 中打开 SRFM-Net-Baseline，工作目录设置为该目录，本机解释器可选 D:\Anaconda\envs\cd1\python.exe。环境依赖见 requirements.txt。直接运行 main_zl.py 将开始默认训练。常用参数在 main_zl.py 中，调度、种子、续训和导出等选项在 options.py 中。

默认使用 GPU 0、CDD、256×256 输入、batch 8、4 个加载进程、200 轮训练。使用 ImageNet 预训练 ResNet-18、单输出交叉熵损失、SGD、初始学习率 0.01、动量 0.9、统一权重衰减 0.0005 和线性学习率衰减。每轮按验证集 mF1 选择最佳权重，最后自动测试。首次使用预训练骨干时需要本地权重缓存或网络连接。

以下 PowerShell 命令在项目根目录下运行。

~~~powershell
$python = 'D:\Anaconda\envs\cd1\python.exe'
& $python .\main_zl.py --data_name CDD --project_name SRFM-Net-Baseline-CDD
~~~

从上次完整保存的轮次继续训练，需沿用同一实验配置。

~~~powershell
& $python .\main_zl.py --data_name CDD --project_name SRFM-Net-Baseline-CDD --resume
~~~

单独评估最佳权重并保存二值掩码。

~~~powershell
& $python .\eval_zl.py --data_name CDD --project_name SRFM-Net-Baseline-CDD --save_predictions
~~~

仅运行 CPU 自检。自检使用临时小样本，无需本地数据集和预训练权重。

~~~powershell
& $python -m unittest discover -s tests -v
~~~

## 数据和结果

- data_config.py 沿用本地 CDD、LEVIR、LEVIR+、WHU、SYSU、DSIFN 的路径。可使用 --data_root 指定包含 A、B、label、list 的数据集目录，list 下为 train.txt、val.txt、test.txt。
- 标签默认按照原有规则整除 255。原始值为 0 和 1 的标签使用 --label_mode 1。训练时每张活跃显卡至少需要两个样本，输入边长为不小于 64 的 32 倍数。
- checkpoints/<实验名>/ 存放配置、日志、曲线、best_ckpt.pt、last_ckpt.pt 和测试结果。vis/<实验名>/ 保存预览图。--save_predictions 默认将二值掩码写入 predictions/<实验名>/。
- 可以读取原版 abs_upernet 分支的同结构权重。完整模型与本基线的权重结构不同，请分别训练，并为不同实验设置独立的 --project_name。
