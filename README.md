# 松间校园社群推荐与内容审核

人工智能课程综合项目。单人组 **Caixiaoie**，负责数据、算法、应用、核验和答辩材料，组内占比 100%。使用 Codex 辅助实现和整理。本版保留教师工程作实验对照，按单人组要求在多个分支开发。原有文件在清理提交中移除，历史可追溯。

[实验报告 PDF](docs/report.pdf) · [答辩 PPTX](docs/defense.pptx) · [3 分 12 秒字幕演示](docs/demo.mp4) · [实现走查](docs/audit.md) · [接口约定](docs/interface.md)

![松间校园社群登录界面](docs/screens/welcome.png)

## 快速启动

**Windows 离线包**包含 Python、NumPy、CPU 推断库与本地 Qwen 权重。解压后运行 **Start.cmd**，浏览器自动打开。首次发布需加载模型。使用 `Start.cmd mock` 可切换为纯规则模式。**Check.cmd** 跑单元测试与证据核验，**Reproduce.cmd** 从合成数据开始复跑并更新 reports。启动服务期间请保持窗口开启，用 Ctrl+C 关闭。端口 8000 已被占用时，启动器自动使用空闲端口。

**GitHub 源码版**不含解释器和权重。建议使用 Python 3.12、NumPy 2.3.5。仅初次准备依赖需下载，也可提前准备对应 wheel。默认 mock，无需 GPU 或 API Key。

```shell
python -m pip install -r requirements.txt
python scripts/gen_data.py
python app/main.py
```

打开 [本机演示](http://127.0.0.1:8000/)。切换兼容接口见 [后端说明](docs/interface.md)。源码版要运行 GGUF，需安装 requirements-gguf.txt 中的推断库，设置 GGUF_MODEL 为模型文件绝对路径，LLM_BACKEND 为 gguf，模型指纹见 [model.txt](reports/model.txt)。仓库保留脱机实测记录，无权重时仍可核对。

## 三分钟走查

1. 用 u0101 登录，展开第一条理由。核验历史物品编号、余弦相似度与加权得分。
2. 在发布页依次使用营销推广、个人隐私、校园分享三个例子。在审核记录中展开 JSON，比对高亮片段和原文区间。
3. 切换为 u0309，刚才的过审内容应出现在推荐流，个人记录为空。切换为 u0320 可检查零历史用户。u0001 在空新帖池时可验证无候选状态。
4. 使用 Check.cmd 或下方测试命令，核验 320 个账号的 3,079 条推荐及两套记录。演示身份不提供真实鉴权，临时帖子与记录只驻留在进程内存中，请勿提交真实个人信息。

## 复现索引

在仓库根目录执行。Windows 离线包可将命令中的 python 换成 `runtime\python.exe`。运行会覆盖相应结果文件，性能因机器与负载而变化。报告保留交付时的测量。

|命令|范围与随机性|产物|
|---|---|---|
|python scripts/gen_data.py|教师合成逻辑，种子 20260101|data/*.csv|
|python ml/train.py --all|含独立复跑教师基线及下方分类、聚类、推荐和 mock|reports/original/*.json、quality.json 及各项结果|
|python scripts/baseline.py|原始脚本，固定 mock|reports/original，与 baseline/reports 隔离|
|python ml/train.py --supervised|种子 7，18 组|lr_grid.json、supervised.json、[收敛图](reports/loss.svg)|
|python ml/train.py --cluster|种子 7、19、42、73、101，30 组|cluster_grid.json、cluster.json、[收敛图](reports/sse.svg)|
|python ml/train.py --recommend|种子 42 及 5 组补充留出|recommend.json、cold.json、robustness.json|
|python ml/train.py --llm|D2 前 200 条，确定性规则|mock.json、mock_examples.json|
|python -m ml.audit_eval gguf|种子 42，本机 CPU，需 GGUF_MODEL|gguf.json、gguf_examples.json|
|python -m scripts.benchmark|种子 42，120 组，每组 8 人|latency.csv、benchmark.json|
|python -m unittest discover -s tests -v|梯度、边界、HTTP、缓存、降级|终端输出|
|python -m scripts.verify|全量推荐证据及逐条文本复核|checks.json|

## 如何读结论

- 指定留出下，SocialMF 冷启动 P@10 从 0.010 增至 0.050。增加 5 个留出种子后，分层方案的冷启动均值为 0.038，低于 ItemKNN 的 0.041。样本很小，不能断言始终优于物品协同过滤。
- 本地 Qwen 六示例初判准确率为 60.5%，规则复核后为 84.0%。独立规则为 92.0%。证据 200/200 可定位只证明引文存在，不代表分类全对。
- 本机同一组 8 人的端到端 P95 为全量逐次 14.2786 ms、批量无缓存 1.4669 ms、批量热缓存 0.6616 ms。并发、模型加载与发布不在此计时内。
- 对照来自本仓库首个提交 4819e35。原始工程与任务书在部分参考值上有差异，详见[参考值对照](docs/reference.md)。使用教师合成数据，没有替换为外部数据集。

## 分支和历史

lab/data-contract、lab/model-selection、lab/social-factor、lab/evidence、feature/campus、delivery/defense 分别保留数据、选参、推荐、审核、应用和交付阶段。统计本次单人非合并提交可运行 `git log --no-merges --oneline --author=Caixiaoie 5ae0ce7..main`。
