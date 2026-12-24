# 知邻校园社群推荐与内容审核平台

在教师提供的工程和合成数据上完成分类、聚类、社交推荐、审核与性能实验。支持 Windows 离线演示。网页、字体和静态资源均在本地加载。课堂身份靠编号模拟，服务仅绑定到本机，请勿用于真实个人信息。

## 最快启动

拿到含 runtime 与 models 的 Windows x64 离线包后，先完整解压到可写目录，再双击 Start.cmd。默认使用 CPU 上的 Qwen2.5-0.5B-Instruct Q4_K_M 与触发词规则，浏览器打开 http://127.0.0.1:8000/ 。运行 `Start.cmd --mock` 可使用规则版。关闭终端或按 Ctrl+C 停止服务。换端口可用 `Start.cmd --port 8010`。双击 Check.cmd 可在临时目录复现实验并核对指标。

只从 Git 下载源码时，推荐 Python 3.12。第一次安装依赖需要网络或预先下载好的 wheel。进入仓库根目录执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_demo.py
```

在 macOS 或 Linux 上把解释器路径替换成 `.venv/bin/python`。普通安装可直接离线运行规则版。原任务书的 `python app/main.py` 同样保留，默认使用 mock，按环境变量切换后端。入口 `run_demo.py` 则限定在 gguf 与 mock 两种本机后端。

## 真实模型与本地准备

为了不把大文件和二进制依赖提交到源码库，权重和 Python 运行时仅在独立离线包提供。单独准备模型时，在已激活的 Python 3.12 环境执行以下命令。Windows x64 示例使用固定版本的 CPU wheel。其他平台按硬件安装对应的 llama-cpp-python 0.3.19。

```powershell
python -m pip install -r requirements.txt
python -m pip install "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp312-cp312-win_amd64.whl#sha256=1843b30d90e35296dbd9bd0b2b753b42f0fafa6aec6d2b1c0fff352f801bc89b"
python scripts/get_model.py
python scripts/qwen_smoke.py
python run_demo.py
```

权重取自 [Qwen 官方模型仓库](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67)。下载脚本校验文件，并将 LICENSE 存放到 models。模型以四个中文标签首词元的相对分数判类，置信度未校准。规则命中且分类不一致时保留 model_label、model_confidence 和 rule_override，并优先使用风险触发词。推理异常另记 fallback。离线模式不发送消息到外部服务。

通过 OpenAI 兼容协议调用已有服务时，先设置 LLM_BACKEND、LLM_BASE_URL、LLM_MODEL 和按需设置 LLM_API_KEY，再执行 `python app/main.py`。local 预设为 127.0.0.1 的 8001 端口，ollama 预设 11434。另预置 dashscope、deepseek 和 zhipu。仅在明确允许外发待审内容时启用云端。连接超时默认 5 秒，最多尝试 3 次。勿提交密钥或运行期 SQLite。

## 四页演示

1. 用 u0301 登录，在推荐流展开“核验推荐依据”。对照 data/interactions.csv 查看已读内容和候选的共现人数。
2. 在发布页选择社团活动，输入“周五下午三点，图书馆一楼有读书会，欢迎带一本喜欢的书来交流。”。
3. 再提交“想了解本周图书馆自习安排的同学，请加微信领取资料。”。在审核记录中核验 text[17:20] 与 evidence。Qwen 版会同时标记是否经过规则修正。
4. 切换到 u0261，核对第一条为过审新帖，风险内容未出现。阅读近邻与社交分解的原始分数。u0001 已读完固定目录，可能只看到新帖。默认数据库 campus.sqlite 可持久化。将 CAMPUS_DB 设置为 :memory: 后启动可临时演示。

## 复现与证据

使用仓库根目录作为工作目录。离线包可将命令中的 python 换成 `.\runtime\python.exe`。先运行 `python scripts/verify.py`。它在临时目录重新生成数据和实验输出，并从 720 次请求的原始计时独立重算 P95。下表的单项命令会更新相应结果，仓库保留提交时快照。

| 内容 | 命令 | 随机种子或固定输入 | 结果 |
| --- | --- | --- | --- |
| 教师工程 | python scripts/baseline.py --all | 分类 7，推荐与聚类 42，推荐 40 轮 | baseline/reports/，随包原输出在 reference/ |
| 数据与标注 | python scripts/gen_data.py --seed 20260101 然后 python ml/train.py --data | 20260101 | data/*.csv、reports/data.json |
| 分类网格 | python ml/train.py --supervised | 外层 7，内层 11、23、37 | reports/supervised.json、lr_search.json、lr.svg |
| 聚类网格 | python ml/train.py --cluster | 11、23、37、42、59 | reports/cluster.json、cluster.svg |
| 推荐消融 | python ml/train.py --recommend | 初始化 42，切分 42、11、23、37、59 | reports/recommend.json、cold.json |
| 规则审核 | python ml/train.py --llm | 固定 texts.csv 前 200 行 | reports/llm.json、audit_samples.json |
| 本地模型 | python scripts/eval_qwen.py | 模型 42，同一前 200 行，按原文去重推理再按行评估 | reports/qwen.json、qwen_detail.json |
| 展示用审核 | python scripts/qwen_smoke.py | 42，脚本中的固定句子 | reports/qwen_samples.json |
| 推荐解释 | python scripts/check_reasons.py | 固定全量目录，模型 42，逐项复核 320 人 | reports/reasons.json |
| HTTP 延迟 | python scripts/benchmark.py | 42，每组 10 轮预热和 120 轮计时 | reports/timings.csv、benchmark.json |
| 回归测试 | python -m unittest discover -s tests -v | 固定用例 | reports/tests.txt |

`python ml/train.py --all` 统一运行数据检查、分类、聚类、推荐与规则审核。真实模型和测速单独执行。对照路径用旧版逐人全量计算，统一过滤与解释逻辑后再测量。加速比例随电脑负载而变化。Windows 记录使用 Python 3.12.14 和 NumPy 2.3.5。旧版 SGD、浮点并列排序在不同平台可能有差异。

## 代码走查

- 标签一致性使用生成时的参考意图。reference.csv 只供统计。scripts/gen_data.py 修正了晚间和周末混用的问题。
- ml/train.py 的 leave_out 与 recommend 负责统一切分和对照。ml/recommend.py 的 sign_only 只改梯度方向。全矩阵修正版再同步更新用户与物品向量。
- ml/llm_client.py 的 checked 核对类型、范围、子串和同类触发词。ml/local_qwen.py 加载本地模型。页面按 Unicode 码点核对证据。
- app/service.py 在发布过审后使缓存失效，并保留最近 20 条过审新帖供选择。api/recommend/batch 对重复用户去重后恢复原顺序。
- [可编辑实验报告](docs/report.html) 依赖同仓库的 SVG 图。在本地浏览器打开，末页可直接填写两人实际分工和贡献比例，选择 A4、无边距、关闭页眉页脚、打印背景，另存 PDF。编辑不会自动写回 HTML。
- starter 标签保留教师初始版本，experiment、platform 和 delivery 分支对应实验、服务与交付。提交者 Codex 表示自动化工作，不构成两人协作证明。成员应使用各自账号完成真实开发、验证与审查，并据实统计贡献。
