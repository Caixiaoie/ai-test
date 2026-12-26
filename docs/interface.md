# 松间接口约定

仅绑定 127.0.0.1。登录是课堂演示身份选择器，无密码和会话校验，不能用于真实社区。请勿用真实个人信息测试。默认使用离线规则，显式设置远端后端会把所提交的消息发到相应服务。所有响应为 UTF-8，POST 使用 application/json。参数错误返回 400 和 error，路径错误 404，服务异常 500。

|方法|路径|输入|返回|
|---|---|---|---|
|POST|/api/login|{"user_id":"u0101"}|用户属性、交互数 count、当前 backend|
|GET|/api/recommend?user_id=u0101&k=10|k 为 1 至 20 的整数|推荐数组，每条含 item_id、owner_id、title、category、score、reason、proof|
|POST|/api/recommend/batch|{"user_ids":["u0101","u0309"],"k":10}|1 至 64 个账号，按输入顺序返回数组，重复账号只算一次|
|POST|/api/publish|{"user_id":"u0101","text":"食堂二楼新窗口体验不错，分享给大家"}|记录 id、正文、published、audit|
|GET|/api/audit?user_id=u0101|演示账号|本次服务运行期间该账号最近 50 条，最新在前|
|GET|/api/stats|无|合成表规模、后端|

审核对象中 label 为 normal、ad、privacy 或 abuse。原文以返回的 text 为准，去除首尾空白后按 Unicode 码点从 0 计数，evidence 等于 text[start:end]。initial 为初判，source 给出判定来源，attempts 为模型调用次数，errors 只保留错误类型。规则 confidence 固定 0.6，仅标记规则强度，未做概率校准。GGUF 只生成类别，模型置信度为 null。正常内容显示原文摘录。

推荐 proof 中 item_score 与 factor_score 是已加权分，source 对应交互记录，cosine 为与该记录的物品相似度，dot 为用户与物品向量内积。过审新帖按时间最多插入两条，score 为 null，proof.audit_id 关联审核记录。原数据的通用标题在 UI 中通过 catalog.json 映射为演示标题，原始字段与排序不变。

每个进程在内存中维护 200 条公开新帖、1000 条审核记录和 512 项 60 秒 LRU 缓存。键为账号和 k。通过审核后清空缓存，重启清除运行数据。模型训练固定，不用新帖再训练。作者不可见自己的推荐新帖。演示登录不提供访问控制。

## 后端切换

LLM_BACKEND 支持 mock、gguf、local、ollama、dashscope、deepseek、zhipu。兼容接口读取 LLM_BASE_URL、LLM_MODEL、LLM_API_KEY，地址以 /v1 等兼容根路径结尾，代码追加 /chat/completions。密钥只放进进程环境。local 默认为本机 8001 端口，ollama 为 11434。离线 GGUF 指定 GGUF_MODEL，运行库见 requirements-gguf.txt。任何一次输出的格式、类别、区间或引用不合格均重试，最多三次，失败就走显式 fallback。
