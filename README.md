# omgw — 离线模型网关

> Offline-first, OpenAI-compatible gateway for local LLMs.
> 一个零依赖的本地网关：把 llama.cpp / Ollama / GGUF 文件统一成 **OpenAI 兼容 API**，并带上生产级网关该有的东西 —— 多端点池、重试与熔断、Prometheus 指标、访问日志、热重载、过载保护和压测工具。

```
  你的客户端（智能体 / CLI / App）        omgw 网关                      本地模型
 ┌───────────────────────────┐      ┌────────────────────────┐     ┌──────────────────┐
 │  OpenAI SDK  →  /v1/...    │─────▶│ 模型路由 / 别名回退      │────▶│ llama-server     │
 │  curl / 任何兼容客户端      │◀─────│ 端点池 / 重试 / 熔断     │◀────│ Ollama (:11434)  │
 └───────────────────────────┘      │ SSE 透传 / 指标 / 日志   │     │ GGUF (按需拉起)   │
                                    └────────────────────────┘     └──────────────────┘
```

## 功能（v0.2）

**协议层**
- **OpenAI 兼容接口**：`GET /v1/models`、`POST /v1/chat/completions`（非流式 + SSE 流式）、`POST /v1/completions`、`POST /v1/embeddings`
- **三种后端，可混用**
  - `openai` — 任何已经运行的 OpenAI 兼容服务（llama-server、LM Studio、vLLM…）
  - `ollama` — 本地 Ollama（走其 OpenAI 兼容 `/v1` 端点）
  - `managed` — 只写一个 `.gguf` 路径，网关在首个请求时**自动拉起 `llama-server`**，空闲超时自动卸载
- **别名回退**：`[aliases] auto = ["模型A", "模型B"]`，按顺序尝试，第一个能响应的胜出
- **离线优先**：默认只允许回环地址（`127.0.0.1` / `localhost` / `::1`）的后端，远程地址需显式 `allow_remote_backends = true`

**韧性**
- **多端点池**：`base_urls = [...]` 为同一个模型挂多个副本，请求按**轮询**分发
- **自动重试**：连接失败 / 408 / 429 / 5xx 时在同端点重试 `retry_attempts` 次（线性退避 `retry_backoff`），再换下一个端点；4xx 不重试、不计入熔断
- **熔断**：端点连续失败 `circuit_failures` 次后进入熔断（`circuit_cooldown` 秒内跳过它）；冷却结束自动半开探测，成功即恢复；所有端点都熔断时 **fail-open**，仍会尝试而不是直接 503
- **过载保护**：在途请求超过 `max_inflight` 时立即返回 `503` + `Retry-After: 1`，保护本机模型不被压垮
- **热重载**：`POST /admin/reload` 重读配置文件（模型、别名、端点池），不中断监听端口

**可观测**
- `GET /stats`：请求数、错误数、重试数、token 用量、各模型计数、托管进程状态、每个端点的成功/失败/熔断状态
- `GET /metrics`：**Prometheus 文本格式**（counters / gauges / histograms）
- **访问日志**：`access_log = "…/access.jsonl"`，每请求一行 JSON（request_id、模型、状态码、耗时、响应字节数、上游端点结果）
- **请求 ID**：响应头 `X-Request-Id`（客户端传了就回显，否则生成 32 位十六进制），访问日志同字段
- `managed` 模型的 pid / port / 启动次数 / 最近错误

**工具链**
- `omgw serve | scan | doctor | chat | bench`
- `bench`：并发压测（`-n` 总请求，`--concurrency` 并发，`--stream`），输出吞吐、成功率、p50/p90/p95/p99、token 吞吐，`--json` 可机读
- **零第三方依赖**：只用 Python 3.11+ 标准库；附带 `Dockerfile`

## 安装

```bash
# 从源码安装（可编辑模式）
pip install -e .

# 或直接运行，不安装
python -m omgw --help
```

## 快速开始（不需要真实模型）

```bash
# 终端 1：起一个假的本地模型服务（支持 chat/completions/embeddings）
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

# 用内置 CLI 聊天 / 压测
python -m omgw chat -c examples/gateway.toml -m auto "用一句话介绍你自己"
python -m omgw bench -c examples/gateway.toml -m auto -n 200 --concurrency 16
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
upstream_timeout = 600

# --- v0.2 韧性/可观测开关（都是可选的，下面是默认值）---
retry_attempts = 2             # 单端点失败后的重试次数（0 = 不重试）
retry_backoff = 0.2            # 重试退避基数（秒，线性：attempt * retry_backoff）
circuit_failures = 3           # 连续失败多少次后熔断该端点
circuit_cooldown = 15.0        # 熔断冷却秒数，到期后半开探测
max_inflight = 128             # 在途请求上限，超过返回 503 + Retry-After（0 = 不限）
# access_log = "/var/log/omgw-access.jsonl"   # 每请求一行 JSON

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
base_urls = ["http://127.0.0.1:11434", "http://127.0.0.1:11435"]   # 多端点池（也接受单个 base_url）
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
| `omgw serve -c gateway.toml [--host H] [--port P]` | 启动网关（SIGINT/SIGTERM 优雅退出，回收托管进程） |
| `omgw scan [目录] [--json]` | 扫描 `.gguf`，只读文件头输出架构/上下文/量化 |
| `omgw doctor -c gateway.toml` | 校验配置，并探测每个后端的每个端点是否可达 |
| `omgw chat -c gateway.toml -m auto "你好" [--stream] [--system …]` | 一次性对话客户端（也可 `--url` 直连） |
| `omgw bench -c gateway.toml -m auto -n 200 --concurrency 16 [--stream] [--json]` | 并发压测：吞吐、成功率、延迟分位、token 吞吐 |
| `omgw --version` | 版本 |

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 存活检查（不需要鉴权）：版本、模型数、uptime、inflight |
| GET | `/v1/models` | 模型列表（含别名，`state` 显示 `idle`/`running`/`remote`） |
| POST | `/v1/chat/completions` | 对话补全；`stream: true` 时返回 SSE |
| POST | `/v1/completions` | 旧版文本补全（同样支持流式） |
| POST | `/v1/embeddings` | 向量接口（透传） |
| GET | `/stats` | 计数、token 用量、托管进程、端点池状态 |
| GET | `/metrics` | Prometheus 文本（0.0.4） |
| POST | `/admin/reload` | 热重载配置；可选 body `{"path": "..."}` 指定配置文件 |

响应头 `X-OMGW-Model` 标明实际服务本次请求的模型 id，`X-Request-Id` 回显/生成请求 ID。流式响应的每个 `data:` 块里的 `model` 字段会被改写为你请求的模型 id；其余字段原样透传。

错误格式与 OpenAI 一致：

```json
{"error": {"message": "model not found: 'nope'", "type": "gateway_error", "code": 404}}
```

常见状态码：`400` 请求体不是 JSON / 缺 `model` / 重载失败，`401` 鉴权失败，`404` 模型未知，`413` 请求体过大，`500`/`502` 上游错误或不可达（上游的 4xx/5xx JSON 会原样透传），`503` 过载（带 `Retry-After`）或托管 `llama-server` 启动失败，`504` 托管启动超时。

## 可观测性

`GET /metrics` 输出：

| 指标 | 类型 | 标签 | 含义 |
| --- | --- | --- | --- |
| `omgw_build_info` | counter | `version` | 构建信息（恒为 1） |
| `omgw_requests_total` | counter | `model`, `route` | 进入代理的请求数（chat / completions / embeddings） |
| `omgw_request_errors_total` | counter | `model`, `route`, `code` | 状态码 ≥ 400 的请求 |
| `omgw_request_duration_seconds` | histogram | `model`, `route` | 端到端耗时（含流式完整时长） |
| `omgw_tokens_total` | counter | `model`, `kind` | 上游回报的 token 用量（prompt / completion） |
| `omgw_retries_total` | counter | `model` | 重试次数 |
| `omgw_inflight_requests` | gauge | — | 当前在途请求数 |
| `omgw_uptime_seconds` | gauge | — | 运行时长 |
| `omgw_endpoint_circuit_open` | gauge | `model`, `url` | 某端点是否处于熔断中（1 = 熔断） |

访问日志每行一条 JSON：

```json
{"ts":1797593907.301,"request_id":"56e04ae7f64a4b2a9062eb2e38b80538","method":"POST","path":"/v1/chat/completions","route":"chat","model":"auto","resolved":"demo-local","stream":false,"status":200,"duration_ms":42.3,"bytes_out":281,"client":"127.0.0.1","error":null}
```

## 压测

`omgw bench` 自带客户端（每个并发 worker 复用 keep-alive 连接）。下面是开发沙箱里的实测——上游是 `examples/demo_upstream.py`（纯 Python 假模型），用于回归基线，不代表真实 llama.cpp 的速度：

```text
$ python -m omgw bench -c gateway.toml -m auto -n 500 --concurrency 16
omgw bench  model=auto  url=http://127.0.0.1:18787
  requests    500  concurrency=16  stream=False
  ok          500 / 500  (100.0%)
  failed      0
  wall        1.578 s
  throughput  316.9 req/s
  latency     p50=42.0ms  p90=43.0ms  p95=43.3ms  p99=46.9ms  max=1036.0ms  mean=49.6ms
  tokens      12890 prompt / 21390 completion  (21726.2 tok/s)

$ python -m omgw bench -c gateway.toml -m demo-local -n 64 --concurrency 8 --stream
  ok          64 / 64  (100.0%)
  wall        1.038 s
  throughput  61.6 req/s
  latency     p50=127.9ms  p90=134.0ms  p95=137.2ms  p99=141.2ms  max=141.2ms  mean=128.9ms
```

流式的延迟由上游的逐块节奏决定（demo 上游每 8 个字符 sleep 20ms）。

## 设计要点

- **模型名双向改写**：请求里是网关的模型 id，发往上游前换成 `upstream`（或 id 本身），回给客户端前再改回来
- **端点池**：`EndpointPool` 用游标做轮询；每个 `Endpoint` 记 failures / opened_at / successes；`order()` 优先返回健康端点，全部熔断时 fail-open
- **重试语义**：连接级失败 → 立刻换下一个端点；408/429/5xx → 同端点线性退避重试，用尽后换下一个端点；其它 4xx → 立刻透传给客户端，不重试不罚分
- **别名顺序回退**：与 v0.1 一致——连接失败、5xx、408/429 才换下一个候选
- **SSE 透传**：逐行读取上游 `data:` 行，只改写 `model` 字段，`[DONE]` 与事件行原样转发；`Connection: close` 结束
- **托管进程**：线程锁保证同一模型只拉起一个进程；空闲回收由后台线程每 5 秒检查一次（`reap_idle`）；`reload()` 会停掉消失/换了 gguf 的模型进程
- **离线 gating**：配置解析阶段就拒绝非回环后端地址，`base_urls` 里每一条都要过校验
- **单一锁次序**：`Gateway._lock` → `Metrics._lock`，避免死锁；访问日志用独立文件锁

## 目录结构

```
omgw/
  __main__.py     python -m omgw 入口
  cli.py          serve / scan / doctor / chat / bench
  config.py       配置解析与校验（TOML、JSON）
  gguf.py         GGUF 头 + 元数据解析（只读，用于 scan）
  gateway.py      路由、端点池、重试/熔断、上游转发、托管进程、热重载
  metrics.py      Prometheus 文本格式的计数器 / 仪表 / 直方图
  server.py       HTTP 层（OpenAI 兼容 + SSE + 请求ID + 访问日志 + /metrics）
tests/            unittest 测试（42 项）
examples/         gateway.toml、demo_upstream.py
Dockerfile        零依赖镜像
```

## 开发与测试

只用标准库的 `unittest`：

```bash
python -m unittest discover -s tests -v
```

测试覆盖（42 项）：
- GGUF 头解析（标量/字符串/数组/损坏文件）、配置校验与别名解析
- HTTP 转发（模型改写、SSE、别名回退、鉴权、错误码）
- 托管进程生命周期（拉起 → 复用 → 空闲回收 → 重启）
- **v0.2 新增**：多端点轮询、死端点 failover、5xx 重试与计数、4xx 不重试、熔断打开→冷却→半开、全熔断 fail-open、Prometheus 指标内容、`/metrics` 鉴权、`/v1/completions` + `/v1/embeddings` + token 计量、热重载（成功/坏配置回滚）、访问日志 + 请求 ID、过载 503、流式统计

CI（`.github/workflows/ci.yml`）：Python 3.11 / 3.12 / 3.13 矩阵跑全量测试 + CLI smoke + 端到端 smoke（起 demo 上游与网关，跑 `chat` 与 `bench`）。

## Docker

```bash
docker build -t omgw .
docker run --rm -p 8787:8787 -v "$PWD:/cfg" omgw serve -c /cfg/gateway.toml --host 0.0.0.0
```

镜像基于 `python:3.12-slim`，入口即 `python -m omgw`。容器内访问宿主机上的模型服务请用 `host.docker.internal` 或 `--network host`，并在配置里设置 `allow_remote_backends = true`（`offline = true` 只放行回环地址）。

## 限制与路线图

- 没有 `/v1/responses`（OpenAI 新接口）与多模态输入
- 路由是**轮询**，不做基于延迟/负载的自适应调度；别名回退仍只在首个候选失败时发生
- 熔断状态在进程内，不做跨实例共享；`reload` 会保留同一 URL 端点的熔断状态
- 访问日志不做自动轮转（请用 logrotate），指标不内建 Prometheus 拉取端
- 尚未实现多用户配额 / 速率限制（目前是全局 `max_inflight`）
- 托管进程的 `--host` 默认 `127.0.0.1`；跨机器访问需要自行改绑并做好鉴权

## 版本

- **v0.2.1** — fix-forward：过载 503 提前拒绝时返回 `Connection: close`（避免 keep-alive 连接错位）；指标/访问日志测试改为轮询等待，消除竞态；`omgw --version` 与 tag 对齐
- **v0.2.0** — 多端点池、重试/熔断、Prometheus `/metrics`、访问日志、`X-Request-Id`、`/admin/reload` 热重载、`max_inflight` 过载保护、`/v1/completions` + `/v1/embeddings`、`chat` / `bench` 客户端、Dockerfile
- **v0.1.0** — 首个版本：chat completions（JSON + SSE）、模型别名回退、三种后端、managed 进程、GGUF scan

## 许可证

[MIT](LICENSE)
