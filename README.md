# omgw — 离线模型网关

> Offline-first, OpenAI-compatible gateway for local LLMs.
> 一个零依赖的本地网关：把 llama.cpp / Ollama / GGUF 文件统一成 **OpenAI 兼容 API**，让任何客户端或智能体在不联网的情况下也能「选模型、发请求、拿流式输出」。

```
  你的客户端（智能体 / CLI / App）        omgw 网关                 本地模型
 ┌───────────────────────────┐      ┌──────────────────┐     ┌──────────────────┐
 │  OpenAI SDK  →  /v1/...    │─────▶│ 模型路由 / 别名回退 │────▶│ llama-server     │
 │  curl / 任何兼容客户端      │◀─────│ SSE 透传 / 指标    │◀────│ Ollama (:11434)  │
 └───────────────────────────┘      └──────────────────┘     │ GGUF (按需拉起)   │
                                                            └──────────────────┘
```

## 功能

- **OpenAI 兼容接口**：`GET /v1/models`、`POST /v1/chat/completions`（非流式 + SSE 流式）
- **三种后端，可混用**
  - `openai` — 任何已经运行的 OpenAI 兼容服务（llama-server、LM Studio、vLLM…）
  - `ollama` — 本地 Ollama（走其 OpenAI 兼容 `/v1` 端点）
  - `managed` — 只写一个 `.gguf` 路径，网关在首个请求时**自动拉起 `llama-server`**，空闲超时自动卸载
- **别名回退**：`[aliases] auto = ["模型A", "模型B"]`，按顺序尝试，第一个能响应的胜出
- **离线优先**：默认只允许回环地址（`127.0.0.1` / `localhost` / `::1`）的后端，远程地址需显式 `allow_remote_backends = true`
- **GGUF 扫描**：`omgw scan` 只读文件头（几 KB I/O）就列出架构、上下文长度、量化类型
- **可观测**：`GET /stats` 给出请求数、各模型计数、托管进程状态（pid / port / 启动次数 / 最近错误）
- **零第三方依赖**：只用 Python 3.11+ 标准库

## 安装

```bash
# 从源码安装（可编辑模式）
pip install -e .

# 或直接运行，不安装
python -m omgw --help
```

## 快速开始（不需要真实模型）

```bash
# 终端 1：起一个假的本地模型服务
python examples/demo_upstream.py --port 8080

# 终端 2：起网关
python -m omgw serve -c examples/gateway.toml

# 终端 3：像访问 OpenAI 一样访问它
curl -s http://127.0.0.1:8787/v1/models

curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo-local","messages":[{"role":"user","content":"你好"}]}'

# 流式
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo-local","stream":true,"messages":[{"role":"user","content":"你好"}]}'
```

任何 OpenAI SDK 只需改 `base_url`：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="demo-local",
    messages=[{"role": "user", "content": "你好"}],
)
print(resp.choices[0].message.content)
```

## 配置

完整示例见 [`examples/gateway.toml`](examples/gateway.toml)。核心结构：

```toml
[gateway]
host = "127.0.0.1"
port = 8787
# api_key = "change-me"        # 可选：开启后所有请求需 Authorization: Bearer <key>
offline = true                 # 只允许回环地址后端
# allow_remote_backends = false

[[model]]
id = "qwen2.5-1.5b"            # 客户端请求里 model 字段写这个
type = "managed"
gguf = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
llama_server = "llama-server"  # PATH 里的名字或绝对路径
ctx_size = 4096
n_gpu_layers = 99
threads = 4
idle_seconds = 600             # 空闲多久后卸载
start_timeout = 180

[[model]]
id = "ollama/qwen3:8b"
type = "ollama"
base_url = "http://127.0.0.1:11434"
upstream = "qwen3:8b"          # 转发给上游时改写的模型名

[aliases]
auto = ["qwen2.5-1.5b", "ollama/qwen3:8b"]
```

`managed` 模型被拉起时等价于：

```bash
llama-server -m <gguf> --host 127.0.0.1 --port <空闲端口> [-c ctx] [-ngl N] [-t N] <extra_args...>
```

就绪判断：轮询 `/health` 返回 200（老版本没有 `/health` 时退回 `/v1/models` 返回 200）。超时或进程提前退出会返回 503/504 和具体原因。

## 命令

| 命令 | 作用 |
| --- | --- |
| `omgw serve -c gateway.toml [--host H] [--port P]` | 启动网关 |
| `omgw scan [目录] [--json]` | 扫描 `.gguf`，只读文件头输出架构/上下文/量化 |
| `omgw doctor -c gateway.toml` | 校验配置，并探测每个后端是否可达 |
| `omgw --version` | 版本 |

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 存活检查（不需要鉴权） |
| GET | `/v1/models` | 模型列表（含别名，`state` 显示 `idle`/`running`/`remote`） |
| POST | `/v1/chat/completions` | 对话补全；`stream: true` 时返回 SSE |
| GET | `/stats` | 指标 + 托管进程状态 |

响应头 `X-OMGW-Model` 标明实际服务本次请求的模型 id。流式响应的每个 `data:` 块里的 `model` 字段会被改写为你请求的模型 id；其余字段原样透传。

错误格式与 OpenAI 一致：

```json
{"error": {"message": "model not found: 'nope'", "type": "gateway_error", "code": 404}}
```

常见状态码：`400` 请求体不是 JSON / 缺 `model`，`401` 鉴权失败，`404` 模型未知，`413` 请求体过大，`502` 上游不可达或返回非 JSON，`503`/`504` 托管 `llama-server` 启动失败或超时。

## 设计要点

- **模型名双向改写**：请求里是网关的模型 id，发往上游前换成 `upstream`（或 id 本身），回给客户端前再改回来
- **别名顺序回退**：连接失败、5xx、408/429 才换下一个候选；4xx（除 408/429）说明请求本身有问题，不换
- **SSE 透传**：逐行读取上游 `data:` 行，只改写 `model` 字段，`[DONE]` 与事件行原样转发
- **托管进程**：线程锁保证同一模型只拉起一个进程；空闲回收由后台线程每 5 秒检查一次（`reap_idle`）
- **离线 gating**：配置解析阶段就拒绝非回环后端地址，避免误连外网

## 目录结构

```
omgw/
  __main__.py     python -m omgw 入口
  cli.py          serve / scan / doctor
  config.py       配置解析与校验（TOML、JSON）
  gguf.py         GGUF 头 + 元数据解析（只读，用于 scan）
  gateway.py      路由、别名回退、上游转发、托管进程
  server.py       HTTP 层（OpenAI 兼容 + SSE）
tests/            unittest 测试（28 项）
examples/         gateway.toml、demo_upstream.py
```

## 开发与测试

只用标准库的 `unittest`：

```bash
python -m unittest discover -s tests -v
```

测试覆盖：GGUF 头解析（标量/字符串/数组/损坏文件）、配置校验与别名解析、HTTP 转发（模型改写、SSE、别名回退、鉴权、错误码）、托管进程生命周期（拉起 → 复用 → 空闲回收 → 重启）。

## 限制与路线图

- 目前只实现了 `chat/completions`；`/v1/completions`、`/v1/embeddings`、`/v1/responses` 未实现
- 别名只在**首个候选失败时**回退，不做基于延迟/负载的调度
- 托管进程的 `--host` 默认 `127.0.0.1`；跨机器访问需要自行改绑并做好鉴权
- 尚未实现请求日志落盘、Prometheus 指标格式、多用户配额

## 许可证

[MIT](LICENSE)
