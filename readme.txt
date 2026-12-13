## 目录结构

flash-attention/
├─ readme.txt
│
├─ configs/                      # 配置文件
│  ├─ gpu_profiles/              # GPU 硬件参数配置文件
│  ├─ workloads/                 # 负载形状配置文件
│  └─ rules/                     # 策略规则配置文件
│     └─ async_pipeline/         # 创新点2 规则配置文件
│        ├─ search_space/        # 候选参数范围配置文件
│        ├─ heuristics/          # 启发式规则参数配置文件
│        └─ cost_model/          # 代价模型参数配置文件
│
├─ reports/                      # 阶段报告文件
│
├─ scripts/                      # 脚本文件
│
└─ src/                          # 源码文件
   ├─ common/                    # 公共基础代码文件
   └─ async_pipeline/            # 创新点2 流水调度实现文件
      ├─ selectors/              # 选择器实现文件
      ├─ heuristics/             # 启发式规则实现文件
      ├─ autotune/               # 自动调优实现文件
      └─ cost_model/             # 代价模型实现文件
