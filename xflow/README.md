# xFlow

第 2 集（xT）里用的控球价值模型。VAEP 一类的做法：每个动作的价值 = 做完之后"我们接下来 10 个动作的射门 xG"
减去"对手接下来 10 个动作的射门 xG"，比做之前涨了多少。

The possession-value model from episode 2. VAEP-style: an action is worth how much it raises
(xG of our shots in the next 10 actions) − (xG of the opponents' shots in the next 10 actions).

## 模型

- 数据：StatsBomb 公开数据，转成 SPADL（socceraction）。
- 特征（166 个）：这个动作和前两个动作的类型、位置、结果、时间；有 360 数据的比赛再加防守站位
  （球前面有几个防守球员、附近几个、射门三角里几个、门将离球门多远、可见区域），
  动作时一份，动作结束时（下一个动作的画面）一份。
- 两套梯度提升树（`HistGradientBoostingRegressor`，200 棵，学习率 0.08，每片叶子至少 400 个动作），
  分别预测本方和对手接下来 10 个动作的 xG；按比赛分三份交叉拟合，给哪场打分就不用哪场训练。
- 射门：价值里加上射门质量 PSxG − xG（射偏记 PSxG 0，被封堵不加不减），门将记 PSxG − 进球。
  点球：罚的人记 点球 PSxG − 0.739（比赛中点球的实际罚进率），点球大战不算。
- 传球的功劳分给接球人一部分：0.25 × 传球成功率 × 价值。接球人 3 秒内射门时，传球拿到一直到这脚射门 xG 的全部上涨。

## 文件

| 文件 | 做什么 |
|---|---|
| `../xg/fetch_ep02.py` | 下载 StatsBomb 比赛（事件 + 360） |
| `../xg/actions.py` | 每个动作的 360 防守站位特征 → `data/actions.parquet` |
| `to_spadl.py` | StatsBomb → SPADL |
| `vaep_xg.py` | 特征、标签、训练（`python xflow/vaep_xg.py fit`） |
| `vaep_split.py` | 传球成功率模型，传球人 / 接球人分功劳 |
| `vaep_assist.py` | 接球后马上射门的传球 |
| `vaep_psxg_sb.py` | StatsBomb 上的 PSxG 版本（射门质量、门将、点球） |
| `vaep_apply.py` | 用训练好的模型给 Opta（WhoScored）比赛打分；`VIDEO=` 可以传入按画面补的站位 |
| `video_ctx_1643107.json` | 拜仁 6:1 不莱梅那个进球：按画面读的站位，和视频里手算的分配 |
| `weishihao_value.py` | 没有事件数据的片段：按画面手录动作，算每一步的丢球概率 |

PSxG 模型在 `../xg/psxg.py`。依赖：`socceraction`、`scikit-learn`、`pandas`。数据文件不在仓库里。
