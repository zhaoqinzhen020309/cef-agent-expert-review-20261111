# 已取得的公开 CVRP 算法

下载日期：2026-11-17。原始算法文件未修改。具体提交版本、文件哈希及来源见 `manifest.json`。

| 方法 | 已下载内容 | 当前验证与接入要求 |
|---|---|---|
| EoH | EoH-S 作者复现的 3 组、每组 10 个 CVRP 构造规则 | 30 个规则均在同一份 12 客户合成题上产出合法路线；可复用已有 EoH-S 官方构造器 |
| ReEvo（复现） | EoH-S 作者复现的 3 组、每组 10 个规则 | 30 个规则小题检查通过；部分原始函数产生 NumPy 幂运算警告，原样保留，不掩盖或修改 |
| FunSearch（复现） | EoH-S 作者复现的 3 组、每组 10 个规则 | 30 个规则小题检查通过；这是 CVRP 移植版本，不是原始 FunSearch 论文公布的 CVRP 结果 |
| ATLAS | 原作者公开的完整 CVRP Python 求解器及 JSON 描述 | 小题路线与容量检查通过；输入为仓库坐标、客户坐标、需求、容量；返回客户下标为 0 起始，项目包装需转换为 1 起始 |
| ReEvo（原作者 ACO） | `aco.py` 与包含已生成 `heuristics_reevo` 的 `test.ipynb` | 已获取实际规则和宿主 ACO；尚未接入本项目评测。Notebook 示例固定容量 50，接入需传入每题真实容量 |
| VRPAgent | 原作者公开的 10 个优化后 C++ 算子 | 已下载供参考；这些算子依赖 `AgentDesigned.h`、`Utils.h` 和宿主搜索程序，不能当作独立完整求解器直接编译运行 |

## 使用边界

- 本次只获取算法与做小题检查，没有运行完整 135 题，也没有调用付费模型。
- EoH、ReEvo、FunSearch 的来源应注明“EoH-S 作者复现”，不能写成对应原论文作者的原始产物。
- 每个 `*_top10.py` 原文合并了 10 个同名函数，还含独立的花括号描述行；不能直接整文件 import。已有评测采用去除描述行、分别编译各函数的方式加载，不修改函数体。
- ATLAS 原文件固定 `random.seed(42)`，内部时间为 `min(max(15.0, 0.12*n), 120.0)`，并非支持外部任意指定时限和种子的接口。后续比较必须披露原生设置或清楚标记统一预算的适配版本。
- ATLAS 发布的独立算法仅使用 Python 标准库，不需要启动其 Linux/WSL 搜索框架。
- 构造规则应与固定构造器一起评估；ATLAS 应作为完整求解器评估。两类生成范围不同，不据此直接推断设计框架孰优。
- `smoke_check.json` 只证明这一份小题上的合法性，不证明整套 CVRPLIB 无错误或算法性能。

## 原始来源

- EoH-S: https://github.com/FeiLiu36/EoH-S/tree/main/heuristics/heuristics
- ATLAS: https://github.com/Danial-Yazdani/ATLAS/tree/main/SAMPLE_SYNTHESIZED_ALGORITHMS/CVRP
- ReEvo: https://github.com/ai4co/reevo/tree/main/problems/cvrp_aco
- VRPAgent: https://github.com/ai4co/vrpagent/tree/main/generated_heuristics/cvrp/optimized_heuristics

所有原始轨迹、现有 CEF 代码与实验配置均未改动。
