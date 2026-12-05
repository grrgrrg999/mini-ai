# mini-ai

[![Tests](https://github.com/grrgrrg999/mini-ai/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/grrgrrg999/mini-ai/actions/workflows/tests.yml)

A tiny command-line AI assistant powered by OpenRouter free models.
Ask questions, hold a multi-turn conversation, translate between Chinese and
English, and summarize text — all from your terminal, with no paid API key.

## What it does

| Command | What it does |
|---|---|
| `ask "question"` | Ask the AI anything |
| `chat` | Multi-turn conversation — the history is kept until you exit |
| `translate "text"` | Translate Chinese ↔ English (auto-detects direction) |
| `summarize` | Summarize text passed as an argument or piped in via stdin |

Only Python's standard library is used — no third-party packages to install.

## Setup

1. Get a free API key at https://openrouter.ai/keys (no card needed).
2. Set it as an environment variable:

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

3. Run it:

```bash
python3 mini_ai.py ask "What is the capital of France?"
python3 mini_ai.py chat
python3 mini_ai.py translate "你好，世界"
python3 mini_ai.py translate "Hello, world" --to zh
echo "Long text here..." | python3 mini_ai.py summarize
```

The key is read from the environment only. It is never written to a file
and never appears in this code.

## Multi-turn chat

```bash
python3 mini_ai.py chat
```

```
you> My name is Sam.
ai> Nice to meet you, Sam.
you> What is my name?
ai> Your name is Sam.
```

The AI sees the whole conversation so far, so follow-up questions work the way
they do in a chat app.

| Type | Effect |
|---|---|
| `/reset` | Forget the conversation so far and keep chatting |
| `/exit` or `/quit` | Leave the chat |
| `/help` | Show these commands |

The history lives in memory for that session only — nothing is written to
disk. Ctrl+D or Ctrl+C also ends the session, and lines can be piped in:
`printf 'hi\n/exit\n' | python3 mini_ai.py chat`.

Long conversations are trimmed automatically. Before each turn the history is
measured (roughly 4 English characters or 1 Chinese character per token) and,
when it passes the budget — 24k tokens by default — the oldest exchanges are
dropped with a short note, while the system prompt and the newest turn are
always kept. Raise the budget for a 128k-context model with
`--max-history-tokens` or in the config file.

If a model's real context window turns out to be smaller than the budget, that
turn is retried with only the current exchange and the smaller limit is
remembered for the rest of the session, so later turns are trimmed up front
instead of being rejected again. If a single message is too long by itself you
get a clear error instead of a session where every turn fails. `/reset` starts
over from an empty history.

## Config file

Put the settings you use every day in a JSON file instead of repeating flags:

```json
{
  "model": "google/gemma-4-31b-it:free",
  "max_tokens": 512,
  "max_history_tokens": 60000
}
```

All three keys are optional and mean exactly what the flags of the same name
mean. `max_history_tokens` is the chat history budget: the default 24000 fits a
32k-context model, so raise it (for example to 60000) on a 128k model to keep
more of the conversation.
The file is read from `--config PATH` when given, otherwise from
`$XDG_CONFIG_HOME/mini-ai/config.json` (default `~/.config/mini-ai/config.json`).
Flags beat the file, which beats the built-in defaults, so a one-off `--model`
still overrides what the file says:

```bash
python3 mini_ai.py --model baidu/ernie-5.5-flash-preview:free ask "hi"
python3 mini_ai.py --config ./mini-ai.json ask "hi"
```

The API key is deliberately not a config option: it is read from
`OPENROUTER_API_KEY` only, so a config file never holds a secret.

Print the settings in effect without calling the API:

```bash
python3 mini_ai.py --show-config
```

```
config file: /home/you/.config/mini-ai/config.json (loaded)
model: google/gemma-4-31b-it:free
max_tokens: 512
```

A malformed file is reported with its path and the reason instead of being
silently ignored; unknown keys are ignored with a warning.

## Options

```bash
python3 mini_ai.py --model google/gemma-4-31b-it:free ask "Explain black holes"
python3 mini_ai.py --max-tokens 300 summarize "Long text..."
```

Global options come before the command.

- `--model` — any OpenRouter model id. Default is the free
  `nvidia/nemotron-3-ultra-550b-a55b:free` unless the config file says
  otherwise. Other free models that work:
  `baidu/ernie-5.5-flash-preview:free`, `google/gemma-4-31b-it:free`,
  `recursive/flint-v1.1:free`. Free models can be rate-limited at busy
  times — if you see a 429 error, wait a bit or switch models.
- `--max-tokens` — max reply length (default: 1024).
- `--max-history-tokens` — chat history budget before the oldest turns are
  dropped (default: 24000, or the `max_history_tokens` config key).
- `--config` — config file to read instead of the default location.
- `--show-config` — print the resolved settings and exit.

## Tests

The chat history rules (trimming, config/flag precedence, small-window
recovery) are covered by `unittest` tests. They run against a local stub server,
so they need no API key and no network:

```bash
python3 -m unittest
```

## Requirements

- Python 3.10+
- An OpenRouter API key (free tier is enough)

## License

MIT — see [LICENSE](LICENSE).

---

## 中文说明

一个超小的命令行 AI 助手，用 OpenRouter 的免费模型。

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."   # 在 https://openrouter.ai/keys 免费领
python3 mini_ai.py ask "法国的首都是哪里？"
python3 mini_ai.py chat                          # 多轮对话
python3 mini_ai.py translate "Hello, world"      # 英译中
python3 mini_ai.py translate "你好，世界"         # 中译英
echo "一段很长的文字..." | python3 mini_ai.py summarize   # 总结
```

只需要 Python 3.10 以上，不用装任何第三方包。密钥只从环境变量读，
不会写进代码和文件里。

### 多轮对话

运行 `python3 mini_ai.py chat` 后进入交互模式，助手会记住这次对话的上下文，
可以直接追问。聊天中输入：

- `/reset` 清空之前的对话，重新开始
- `/exit` 或 `/quit` 退出
- `/help` 查看这些命令

对话只保存在内存里，退出后不会写进磁盘。

聊得久了历史会自动裁剪：每轮发送前估算历史长度（大约 4 个英文/数字字符或
1 个汉字算 1 个 token），超过预算（默认 2.4 万 token）就从最旧的一轮开始
丢弃，并提示一句；系统提示词和最新一轮始终保留。128k 上下文的模型可以用
`--max-history-tokens` 或配置文件把这个预算调大。

如果某个模型的实际窗口比预算更小，会只保留当前这一轮重试一次，并记住这个
更小的上限，后续每轮提前裁剪，不会再度被拒。单条消息本身就超长时会明确报错，
而不是之后每轮都失败。`/reset` 可以清空历史重新开始。

### 配置文件

把常用的设置写进 JSON 文件，不用每次敲参数：

```json
{
  "model": "google/gemma-4-31b-it:free",
  "max_tokens": 512,
  "max_history_tokens": 60000
}
```

三个键都是可选的，含义和同名命令行参数完全一样。`max_history_tokens` 是
多轮对话的历史预算，默认 2.4 万 token（够 32k 上下文的模型用），128k 的模型
可以调到 6 万左右。默认读取
`$XDG_CONFIG_HOME/mini-ai/config.json`（即 `~/.config/mini-ai/config.json`），
也可以用 `--config PATH` 指定别的路径。优先级：命令行参数 > 配置文件 > 内置默认值。
API 密钥不是配置项，只从 `OPENROUTER_API_KEY` 读取，所以配置文件里不会有密钥。

查看当前生效的设置（不联网、不需要密钥）：

```bash
python3 mini_ai.py --show-config
```

### 测试

历史裁剪、配置优先级、小窗口重试等逻辑都有 unittest 覆盖，用本地 stub 服务
代替真实接口，不需要密钥也不需要联网：

```bash
python3 -m unittest
```
