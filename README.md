# mini-ai

A tiny command-line AI assistant powered by OpenRouter free models.
Ask questions, translate between Chinese and English, and summarize text —
all from your terminal, with no paid API key.

## What it does

| Command | What it does |
|---|---|
| `ask "question"` | Ask the AI anything |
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
python3 mini_ai.py translate "你好，世界"
python3 mini_ai.py translate "Hello, world" --to zh
echo "Long text here..." | python3 mini_ai.py summarize
```

The key is read from the environment only. It is never written to a file
and never appears in this code.

## Options

```bash
python3 mini_ai.py --model google/gemma-4-31b-it:free ask "Explain black holes"
python3 mini_ai.py --max-tokens 300 summarize "Long text..."
```

- `--model` — any OpenRouter model id. Default is the free
  `nvidia/nemotron-3-ultra-550b-a55b:free`. Other free models that work:
  `baidu/ernie-5.5-flash-preview:free`, `google/gemma-4-31b-it:free`,
  `recursive/flint-v1.1:free`. Free models can be rate-limited at busy
  times — if you see a 429 error, wait a bit or switch models.
- `--max-tokens` — max reply length (default: 1024).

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
python3 mini_ai.py translate "Hello, world"      # 英译中
python3 mini_ai.py translate "你好，世界"         # 中译英
echo "一段很长的文字..." | python3 mini_ai.py summarize   # 总结
```

只需要 Python 3.10 以上，不用装任何第三方包。密钥只从环境变量读，
不会写进代码和文件里。
