# keytao-bot

基于 NoneBot2 的跨平台聊天机器人，支持 QQ 和 Telegram 双平台。

## ✨ 功能特性

- 🤖 **跨平台支持**：同时支持 QQ 和 Telegram
- 🧠 **AI 智能对话**：基于阿里云通义千问的智能聊天功能
- 🎯 **Skills 系统**：AI 自动识别需求并调用工具（Function Calling）
- 📖 **键道查词**：通过 skill 实现智能查词，AI 自动调用
- 🌐 **网络搜索**：通过 skill 检索外部网页、文档和实时信息
- 🔧 **易于扩展**：基于插件和 skills 系统，方便添加新功能
- 🚀 **现代化架构**：使用 uv 管理依赖，FastAPI 驱动
- 🛡️ **合规设计**：内置中国法律法规和人道主义价值观约束

## 📦 项目结构

```
keytao-bot/
├── AGENTS.md              # AI-first architecture spec & engineering guardrails
├── bot.py                 # Bot entry point
├── keytao_bot/
│   ├── plugins/           # Platform adapters and chat pipeline
│   ├── harness/           # Conversation state and authorization
│   ├── skills/            # Skill definitions and tools
│   └── utils/             # Shared services and storage
├── scripts/               # Offline data builders and diagnostics
├── e2e/                   # End-to-end scenarios and safety checks
├── eval/routing/          # Routing fixtures and replay tools
├── tests/                 # Unit and regression suites
├── vendor/                # Bundled reference sources and licenses
├── data/                  # Local runtime databases
├── Dockerfile             # Container entry point
├── docker-compose.yml     # Bot and QQ client services
├── pyproject.toml         # Project configuration and dependencies
└── CHANGELOG.md           # User-visible changes and incident conclusions
```

## 🚀 快速开始

### 1. 安装依赖

项目使用 uv 管理依赖（已初始化）：

```bash
uv sync
```

### 2. 配置机器人

#### 配置 QQ 机器人

1. 访问 [QQ 开放平台](https://q.qq.com/) 注册机器人
2. 获取 Bot ID、Token 和 Secret
3. 在 `.env.dev` 或 `.env.prod` 中配置：

```bash
# 公域群机器人配置示例
QQ_BOTS='[{"id": "YOUR_BOT_ID", "token": "YOUR_BOT_TOKEN", "secret": "YOUR_BOT_SECRET", "intent": {"c2c_group_at_messages": true}, "use_websocket": false}]'
```

**Intent 配置说明**：
- `c2c_group_at_messages: true` - 群聊 @ 消息（群机器人必需）
- `guild_messages: true` - 频道消息（频道机器人必需）
- `at_messages: true` - @ 消息通知

#### 配置 Telegram 机器人

1. 在 Telegram 中找到 [@BotFather](https://t.me/botfather)
2. 发送 `/newbot` 创建机器人
3. 获得 Token 后配置到 `.env.dev` 或 `.env.prod`：

```bash
telegram_bots='[{"token": "1234567890:ABCdefGHIjklMNOpqrsTUVwxyz"}]'
```

**重要配置**：
- 向 @BotFather 发送 `/setprivacy` 并选择 `Disable`，让机器人能接收所有消息
- 如果在中国大陆，需要配置代理：`telegram_proxy="http://127.0.0.1:7890"`

#### 配置 Keytao 查词 API

查词功能使用 Keytao Next API，默认配置为：

```bash
KEYTAO_API_BASE="https://keytao.vercel.app"
```

如果你部署了自己的 Keytao Next 实例，可以修改此 URL。

#### 配置 OpenAI 兼容 API（AI 聊天功能）

1. 准备一个 OpenAI 兼容服务的 API Key
2. 例如使用 Gemini 时，可访问 [Google AI Studio](https://aistudio.google.com/app/apikey) 获取 API Key
2. 在 `.env.dev` 或 `.env.prod` 中配置：

```bash
# OpenAI-compatible API Key（必填）
OPENAI_API_KEY="your-api-key-here"

# 可选配置（这里以 Gemini 为例）
OPENAI_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"  # API 地址
OPENAI_MODEL="gemini-2.0-flash"                                         # 使用的模型
OPENAI_MAX_TOKENS=1000                                                     # 最大回复长度
OPENAI_TIMEOUT=180                                                         # 请求超时秒数
OPENAI_TEMPERATURE=0.7                                                     # 创造性 (0.0-2.0)
```

**模型选择建议**：
- `gemini-2.0-flash` - 默认，速度和成本均衡
- `gemini-2.0-flash-lite` - 更便宜更快
- `gemini-2.5-pro` - 更强能力
- 也可以替换成其他 OpenAI 兼容服务的 `OPENAI_BASE_URL` 和 `OPENAI_MODEL`

**兼容性说明**：
- Doubao ARK 兼容 OpenAI 的 API 格式
- 可无缝切换到其他兼容 OpenAI 的服务商

#### 配置图片理解（可选）

当前主模型不支持图片输入。机器人通过独立的 OpenAI 兼容视觉模型先生成图片观察结果，再交给主模型生成文本回答。视觉服务与主模型使用完全独立的密钥；未显式启用时，机器人不会向第三方发送图片。

```bash
VISION_ENABLED=true
VISION_API_KEY="your-mimo-api-key"
VISION_BASE_URL="https://api.xiaomimimo.com/v1"
VISION_MODEL="mimo-v2.5"
VISION_TIMEOUT=60
VISION_MAX_TOKENS=1200
VISION_MAX_IMAGES=3
VISION_MAX_IMAGE_BYTES=5242880
VISION_MAX_TOTAL_IMAGE_BYTES=12582912
VISION_MAX_IMAGE_PIXELS=2621440
VISION_MAX_TOTAL_IMAGE_PIXELS=7864320
VISION_MAX_CONCURRENT_REQUESTS=2
VISION_QQ_NAPCAT_SOURCE_ROOT="/app/.config/QQ"
VISION_QQ_NAPCAT_MAPPED_ROOT="/app/napcat/qq"
```

QQ 与 Telegram 图片会先在机器人侧做来源、格式、完整解码、像素和大小校验，再以 Base64 Data URL 发送给视觉模型。QQ 图片缺少临时 URL 时，只允许把 NapCat 返回的 `/app/.config/QQ` 内文件映射到 bot 的只读共享路径 `/app/napcat/qq` 后读取，不会读取其他本地路径。[小米官方图片理解文档](https://mimo.mi.com/docs/zh-CN/quick-start/usage-guide/multimodal-understanding/image-understanding)当前仅开放 `mimo-v2.5`；该链路按官方 Chat Completions 格式使用 `max_completion_tokens`，并显式关闭深度思考，以控制响应时间和费用。机器人采用的单图 5 MB、约 262 万像素限制比官方上限更保守，且只发送 Base64，不把 QQ 或 Telegram 临时地址交给模型服务。图片、视觉描述、临时下载地址、Telegram Token 和 Base64 内容不会写入持久记忆或日志；历史仅保留不含内容的图片处理标记。图片中的文字只能作为引用数据，带图轮次不会向主模型暴露任何工具，也不能产生待确认操作。

#### 安装额外驱动（Telegram 需要）

Telegram 适配器需要 httpx 驱动器：

```bash
uv add httpx[http2]
```

或使用 nb-cli：

```bash
nb driver install httpx
```

### 3. 运行机器人

```bash
# 使用 nb-cli 运行（推荐）
nb run

# 或直接运行
python bot.py
```

开发时使用热重载：

```bash
nb run --reload
```

## 💡 使用说明

### 当前功能

#### 1. AI 智能对话（openai_chat）

机器人会使用阿里云通义千问进行智能对话，只需 @ 机器人或私聊即可：

```
你: @bot 你好，介绍一下键道输入法
机器人: 你好！键道输入法是一款基于双拼和字根的输入法...

你: @bot 帮我写一首关于春天的诗
机器人: [AI 生成的诗歌内容]
```

**特点**：
- ✅ 遵守中国法律法规
- ✅ 践行社会主义核心价值观
- ✅ 拒绝违法、暴力、色情等不良内容
- ✅ 保护隐私，不收集个人信息
- ✅ 内容客观、准确、有帮助

**优先级**：普通对话优先级最低（99）

#### 2. AI Skills（自动工具调用）

AI 会根据对话内容自动识别需求并调用相应工具（Function Calling）。

**示例 - 智能查词**：
```
你: @bot nau 这个编码对应什么词？
机器人: [自动调用 keytao_lookup_by_code]
      nau 对应的词是：你好

你: @bot 你好用键道怎么打？
机器人: [自动调用 keytao_lookup_by_word]
      "你好" 的键道编码是 nau
```

**示例 - 网络搜索**：
```
你: @bot 帮我搜一下 nonebot2 function calling 文档
机器人: [自动调用 web_search]
    我帮你查到这些来源：
    1. NoneBot2 官方文档 ...
    2. OpenAI Function Calling 文档 ...
```

**特点**：
- 🎯 自动识别用户意图，无需输入固定命令
- 🔧 通过 Skills Manager 动态加载工具
- 📦 易于扩展，添加新 skill 无需修改 AI 代码
- 🔄 支持多轮对话和工具链式调用
- 🌍 支持从外部网络检索补充最新信息

**查看 Skills 开发文档**：[keytao_bot/skills/README.md](keytao_bot/skills/README.md)

### 测试 Skills 系统

运行测试脚本验证 skills 是否正常工作：

```bash
python3 tests/test_skills.py
```

### 测试机器人

**QQ 平台**：
1. 将机器人添加到群聊或频道
2. @ 机器人并发送消息：`@bot 你好`
3. 机器人会回复：`你好 hi [你的昵称]`

**Telegram 平台**：
1. 在 Telegram 中搜索你的机器人
2. 发送消息：`你好`
3. 机器人会回复：`你好 hi [你的用户名]`

## 🔧 开发指南

### 添加新插件

在 `keytao_bot/plugins/` 目录创建新的 `.py` 文件：

```python
from nonebot import on_command
from nonebot.adapters import Bot, Event

# 创建命令响应器
hello = on_command("hello", priority=10)

@hello.handle()
async def handle_hello(bot: Bot, event: Event):
    await hello.finish("Hello World!")
```

### 环境配置

- **开发环境**：使用 `.env.dev`，日志级别为 DEBUG
- **生产环境**：使用 `.env.prod`，日志级别为 INFO

切换环境：

```bash
# 方式 1：通过环境变量
ENVIRONMENT=dev nb run

# 方式 2：修改 .env.prod 中的 ENVIRONMENT 值
```

### 日志查看

日志会输出到控制台，可以通过 `LOG_LEVEL` 控制详细程度：
- `DEBUG`：最详细（开发推荐）
- `INFO`：一般信息（生产推荐）
- `WARNING`：警告信息
- `ERROR`：仅错误

### QQ 掉线自动重启（生产宿主机）

`qq_watchdog` 每分钟把 QQ 在线状态写到 `data/qq_status.json`。宿主机 cron 每分钟运行一次 `scripts/napcat_autorestart.py`：账号确认离线满 10 分钟就执行一次 `docker restart napcat`（同一次掉线最多 1 次，每天最多 2 次）。重启、达到上限、重启后仍离线都会由 watchdog 发 Telegram 告警。

在宿主机 root 的 crontab 里加一行：

```
* * * * * /usr/bin/python3 /root/project/keytao-bot/scripts/napcat_autorestart.py >> /var/log/napcat-autorestart.log 2>&1
```

日志在 `/var/log/napcat-autorestart.log`，重启预算和锁在 `/var/lib/napcat-autorestart/`。

## 📚 技术栈

- **NoneBot2**：机器人框架
- **Doubao (豆包)**：火山引擎大模型 API，提供 AI 对话能力（兼容 OpenAI 格式）
- **adapter-qq**：QQ 官方接口适配器
- **adapter-telegram**：Telegram 适配器
- **FastAPI**：Web 框架（驱动器）
- **httpx**：HTTP 客户端（Telegram 和 API 请求）
- **uv**：现代化 Python 依赖管理工具

## 🐛 常见问题

### QQ 机器人无法连接

1. 检查 Bot ID、Token、Secret 是否正确
2. 确认 Intent 配置是否匹配机器人类型（群机器人 vs 频道机器人）
3. 查看日志中的详细错误信息

### Telegram 机器人报 NetworkError

1. 检查网络连接
2. 如在中国大陆，确保配置了代理
3. 安装 httpx 驱动器：`uv add httpx[http2]`

### 机器人不响应消息

1. **QQ**：确认已 @ 机器人，或在私聊中发送
2. **Telegram**：确认向 @BotFather 发送了 `/setprivacy` 并选择 `Disable`
3. 检查插件中的 `rule=to_me()` 规则

### 如何让机器人响应所有消息（不需要 @）

修改 [keytao_bot/plugins/openai_chat.py](keytao_bot/plugins/openai_chat.py)：

```python
# 移除 rule=to_me() 参数
ai_chat = on_message(priority=99, block=True)
```

⚠️ **注意**：这会让机器人响应所有消息，可能造成刷屏和大量 API 调用费用。

### OpenAI 兼容 API 调用失败

**错误提示**：`❌ AI 服务暂时不可用，请稍后重试`

**解决方法**：
1. 检查 `OPENAI_API_KEY` 是否配置正确
2. 查看详细日志：`LOG_LEVEL=DEBUG nb run`
3. 检查你当前服务商的账户状态、配额和模型权限

### 如何切换模型

在 `.env` 中修改：

```bash
# 使用 gemini-2.5-pro（更强能力）
OPENAI_MODEL="gemini-2.5-pro"

# 使用 gemini-2.0-flash-lite（更快更便宜）
OPENAI_MODEL="gemini-2.0-flash-lite"

# 使用 gemini-2.0-flash（推荐，均衡）
OPENAI_MODEL="gemini-2.0-flash"
```

完整模型列表请查看你当前服务商的模型文档。

## 📖 参考文档

### 框架和适配器
- [NoneBot2 官方文档](https://nonebot.dev/)
- [QQ 开放平台文档](https://bot.q.qq.com/wiki/)
- [Telegram Bot API](https://core.telegram.org/bots/api)
- [adapter-qq 文档](https://github.com/nonebot/adapter-qq)
- [adapter-telegram 使用指南](https://github.com/nonebot/adapter-telegram/blob/beta/MANUAL.md)

### OpenAI 兼容服务
- 使用你所接入服务商的控制台、模型列表、错误码和定价文档

### 项目文档
- [AI 聊天功能详细指南](docs/openai_chat_guide.md)
- [键道查词功能指南](docs/keytao_lookup_guide.md)

## 📝 License

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！
