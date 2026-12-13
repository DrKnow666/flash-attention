## 目录结构

flash-attention/
├─ .gitignore
├─ readme.txt
│
├─ configs/
│  ├─ gpu_profiles/
│  ├─ workloads/
│  └─ rules/
│     └─ async_pipeline/
│        ├─ search_space/
│        ├─ heuristics/
│        └─ cost_model/
│
├─ docs/
│  └─ reports/
│     └─ async_pipeline/
│
├─ scripts/
│
└─ src/
   ├─ common/
   └─ async_pipeline/
      ├─ selectors/
      ├─ heuristics/
      ├─ autotune/
      └─ cost_model/
