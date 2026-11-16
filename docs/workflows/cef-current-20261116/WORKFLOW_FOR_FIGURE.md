# 可用于论文插图的文字工作流

## 图要回答的问题

当前实现如何利用真实执行证据，交替调整训练挑战与完整算法，并在动态训练题变化之后选出一个最终算法？

## 建议主图结构

采用白底、三条横向分区。a 为数据研究；b 为完整算法研究；c 为搜索结束后的共同选优与独立测试。蓝色标记 Agent 决策，青绿色标记执行/评价，浅紫色标记数据及源码档案，赭色标记最终冻结。正文建议全英文，框内保留角色和产物，具体参数放图注。实线箭头表示执行或数据流；虚线表示实测反馈及下一轮延续。

- a：Current solver + adopted challenge → Data research (Agent if comparison pair exists; otherwise retain) → Execute + compare → Frozen round data。
- b：Planner → Edit package (Editor or validated prepared edits) → Complete PAB → Same-data evaluation → Round incumbent。
- c：Historical programs + adopted challenges → Shared-sample selection → One frozen solver → Held-out TSPLIB29。
- b 的实测反馈回到 Planner；本轮胜者与反馈回到下一轮数据研究。
- 本轮数据绑定算法研究；历史程序及已采用挑战分别进入终局共同选优。

## 绘图时必须保留的科学语义

1. “当前程序”是某轮同条件评价下的研究起点，不能改写为跨轮历史冠军。
2. 数据选择中的成对比较对象是**两个完整程序**，不是修改意图 A 与 B。
3. Editor 的 A/B 是两个修改意图，正式执行的只有完整 PAB；不要画 PA/PB 消融支路。
4. 冻结训练集在一轮内固定，允许跨轮变化；不同轮次均分不直接排序。
5. 终局档案包含所有历史合格程序，不仅每轮胜者。
6. 挑战总体只包括实际采用的题，按矩阵去重；不是所有生成过或探测过的题。
7. 共同选优仍是训练历史上的比较，TSPLIB 才是图中的外部测试。
8. 最终导出一个算法，统一求解 29 个测试实例。
9. 不把工具调用次数画成固定值；不把已有策略加载画成每轮 RSI 自改。
10. 参考等待/阻塞/失败是显式记录状态，不是编造分数后继续。

## English figure caption

**Implemented workflow for evidence-grounded alternating data and algorithm research.** (a) Starting from an explicitly supplied complete solver and supplemental generators, the Data Agent proposes or retains generator rules using persisted evidence and executable tools. Proposed challenges are prepared and measured before adoption. With an eligible historical comparison program, the active data policy ranks measured paired responses of complete programs; when no distinct comparison program is available, the current configuration retains the existing supplement without a new Data Agent task. The adopted supplemental set is combined with the original 64 instances and frozen for the round. (b) The algorithm Planner selects evidence-based actions and an Editor task or a validated prepared edit package implements two modification intents as a complete PAB program. Only complete PAB candidates receive formal training evaluations. Measurements, failures and source identities are persisted; the round incumbent and measured feedback feed the next round. (c) At search completion, historically valid complete programs are deduplicated by source, and adopted supplemental challenges are deduplicated by matrix. All eligible programs are compared on the original set and one shared sample of up to 64 historical challenges with equal group weights. One solver is frozen and evaluated on all 29 held-out TSPLIB instances under the project's original-distance evaluation convention. The diagram describes implementation and does not establish a performance advantage or independent effects of the two modification intents.

## 供后续绘图使用的提示词

Create an academic methods figure from the source-grounded textual workflow above. Preserve the three panels, roles, arrow directions, and all conditions documented above. Keep white background, restrained blue/teal/purple/ochre accents, consistent stroke weights, no decorative robots, no invented performance numbers. Separate per-round adaptive research from terminal shared-sample ranking. Show measured feedback loops only toward the actual research actors. Use source receipts to resolve ambiguity; do not add unimplemented modules.
