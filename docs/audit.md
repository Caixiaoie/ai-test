# 基线走查

原版来源为本仓库 4819e35。所有基线路径均相对 baseline/。不改动原版代码，以便在相同输入下比较。

|位置|原版行为与问题|修改和检验|
|---|---|---|
|scripts/gen_data.py · main|周末标志按小时判定，实际是晚间|按星期计算周末，原判定保留为晚间。ml.quality 全表核对|
|gen_interactions|目标 6400 有尝试上限，事后标记 5% 并未替换点击|按实际 5290 条和 264 个标志报告，不把标记直接作为错点真值|
|gen_texts|组 B 更换文本模板，保留标签，无法当作独立双标|保留 intent 供标签一致性检查，不送进特征|
|ml/data.py · build_text_matrix|注释提二元特征，实现只统计单字次数|ml/features.py 使用单字和连续双字的出现位|
|ml/train.py · run_supervised|全体文本建字典并直接按测试成绩排序，同句可跨集合|按相同原文分组，验证后合并训练和验证再拟合。test_no_leak|
|ml/supervised.py · LogisticRegression.fit|权重误差是和，截距用均值，正则相对数据项尺度改变|两者都按样本数缩放，偏置不正则。test_gradient|
|ml/cluster.py · kmeans / choose_k|初始标签全零会误判首轮稳定，同一设置重复拟合|初始值改为负一，每次拟合同时记录标签和 SSE。test_cluster|
|ml/recommend.py · MF 与 SocialMF|注释是全矩阵损失却仅迭代正例，Q 使用已更新的 P，正则被重复施加|ml/factors.py 在同一点计算两个梯度，按完整矩阵更新。alpha 为零时退化为 MF|
|SocialMF.fit|把加权差加到向量使邻居远离。对称有向和还需计双向贡献|保留原版、仅反号、全矩阵及无图对照。test_laplacian 和 reports/recommend.json|
|ml/llm_client.py · extract_evidence|固定截取前缀，覆盖模型给出的证据。正常时为空|优先匹配实际风险词，保留经校验的原文区间。test_retry|
|LLMClient.moderate / chat|解析失败默认正常，网络降级和真实调用难区分。mock 显示了模型名|校验类型和原文，重试后公开降级，保留原判。test_fallback|
|app/main.py · recommend|候选条件大于零反向挑选已读内容，理由只有类别文案|过滤历史和作者，重新核对每个依据。python -m scripts.verify|
|app/main.py · publish|仅设置发布标志，未进入候选集合|发布成功入池并失效缓存。test_closed_loop|
|app/main.py · audit|原版记录不区分演示账号，缓存无过期时间|限定账号与条数，补充 TTL 和容量测试。test_ttl_and_limit|

单测使用 python -m unittest discover -s tests -v。风险证据可回溯只证明引文存在，不能单独证明类别或模型推理正确。
