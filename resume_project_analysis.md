# LangChain ReAct Agent 项目分析与简历包装

> 分析依据：当前工作区实际代码，而非只依据 README。  
> 项目定位：面向扫地机器人的智能客服与个性化使用报告 Agent。

## 1. 项目名称建议

### 推荐名称

**智扫通——基于 LangGraph 与 RAG 的智能客服 Agent**

### 其他可选名称

- 基于 ReAct Agent 的扫地机器人智能客服系统
- 基于 LangChain + FAISS 的智能客服与报告生成平台
- 融合本地知识库与工具调用的智能问答 Agent

---

## 2. 项目简介

### 简历精简版

基于 LangChain、LangGraph 和 RAG 构建扫地机器人智能客服系统，通过 ReAct 推理循环自主识别用户意图并调用知识库检索、天气查询、用户数据查询等工具，支持产品知识问答、故障处理建议和个性化使用报告生成；使用 DeepSeek 作为对话模型、Ollama BGE-M3 生成本地向量，并通过 FAISS 实现知识库持久化检索，前端采用 Streamlit 提供流式对话体验。

### 面试展开版

该项目将大语言模型从“直接生成答案”升级为“能够规划并调用工具的 Agent”。用户输入问题后，LangGraph 状态图驱动模型判断是否需要调用工具；如果需要，则进入 ToolNode 执行 RAG 检索或业务数据查询，并将 Observation 回填给模型继续推理，直到生成最终答案。系统同时实现了 TXT/PDF 文档加载、文本切分、本地 Embedding、FAISS 向量检索、MD5 增量去重、YAML 配置和日志管理等工程模块。

---

## 3. 项目技术栈

| 分类 | 实际使用技术 | 作用 |
|---|---|---|
| 开发语言 | Python 3.10 | Agent、RAG、工具和前端开发 |
| Agent 框架 | LangChain、LangGraph | 模型封装、工具绑定、状态图编排 |
| Agent 模式 | ReAct / Tool Calling | 实现“推理—行动—观察”循环 |
| 对话模型 | DeepSeek Chat、`ChatOpenAI` 兼容接口 | 意图理解、工具选择和答案生成 |
| Embedding | Ollama、BGE-M3 | 本地生成文档和查询向量 |
| 向量检索 | FAISS | 向量索引、Top-K 相似度检索和本地持久化 |
| 文档处理 | PyPDF、TextLoader | 加载 PDF、TXT 知识文档 |
| 文本切分 | RecursiveCharacterTextSplitter | 按配置进行递归分块和重叠切分 |
| 前端 | Streamlit | 聊天界面、会话消息展示和逐字输出 |
| 配置管理 | YAML、python-dotenv | 管理模型、知识库、Prompt 和业务数据路径 |
| 日志 | Python logging | 控制台及按日期文件日志 |

> 注意：README 中仍有 “Chroma + DashScope” 的旧描述，但当前核心代码实际使用的是 **FAISS + DeepSeek + Ollama BGE-M3**。简历和面试应以实际代码为准。

---

## 4. 总体实现逻辑图

```mermaid
flowchart TD
    U[用户输入问题] --> UI[Streamlit 对话界面]
    UI --> SS[Session State 获取 ReactAgent]
    SS --> MSG[组装 SystemMessage + HumanMessage]
    MSG --> G[LangGraph StateGraph]

    G --> A[Agent 节点<br/>DeepSeek Chat + Tools]
    A --> D{模型是否生成 tool_calls}
    D -- 否 --> R[生成最终回答]
    R --> O[Streamlit 逐字展示并保存消息]

    D -- 是 --> T[ToolNode 执行工具]
    T --> T1[RAG 知识库检索]
    T --> T2[天气与位置查询]
    T --> T3[用户 ID / 月份查询]
    T --> T4[外部使用记录查询]
    T --> T5[报告场景上下文标记]

    T1 --> OBS[ToolMessage / Observation]
    T2 --> OBS
    T3 --> OBS
    T4 --> OBS
    T5 --> OBS
    OBS --> A
```

### 核心循环

```text
用户问题
   ↓
LLM 分析并决定下一步
   ↓
是否需要工具？
   ├─ 否 → 输出最终答案
   └─ 是 → 调用工具 → 获取结果 → 结果加入消息状态 → 再次调用 LLM
```

LangGraph 中的具体节点和边：

```text
START → agent
agent ──存在 tool_calls──→ tools
tools ───────────────────→ agent
agent ──不存在 tool_calls──→ END
```

对应代码：`agent/react_agent.py` 中的 `ReactAgent._build_graph()`。

---

## 5. RAG 知识库构建逻辑图

```mermaid
flowchart LR
    DOC[data 目录中的 TXT / PDF] --> FILTER[按允许后缀过滤]
    FILTER --> MD5[计算文件 MD5]
    MD5 --> DUP{MD5 是否已记录}
    DUP -- 是 --> SKIP[跳过重复文档]
    DUP -- 否 --> LOAD[TextLoader / PyPDFLoader]
    LOAD --> SPLIT[递归文本切分<br/>chunk_size=500<br/>overlap=50]
    SPLIT --> EMB[Ollama BGE-M3 Embedding]
    EMB --> INDEX[写入 FAISS 索引]
    INDEX --> SAVE[持久化到 chroma_db 目录]
    SAVE --> RECORD[记录 MD5]
```

### 在线检索流程

```mermaid
sequenceDiagram
    participant L as LLM Agent
    participant T as rag_retrieve Tool
    participant R as RagRetrievalService
    participant F as FAISS Retriever
    participant E as BGE-M3 Embedding

    L->>T: rag_retrieve(query)
    T->>R: rag_retrieve(query)
    R->>F: retriever.invoke(query)
    F->>E: 生成查询向量
    E-->>F: Query Embedding
    F-->>R: Top-5 Document
    R-->>T: 拼接参考资料原文
    T-->>L: Observation
    L-->>L: 基于资料生成最终回答
```

---

## 6. 核心模块实现

### 6.1 Streamlit 交互层

文件：`app.py`

- 使用 `st.session_state` 缓存 Agent 实例和界面历史消息。
- 通过 `st.chat_input`、`st.chat_message` 构建聊天界面。
- 将 Agent 最终响应拆分为字符流，通过 `write_stream` 逐字展示。
- 回答结束后写入 Session State，并触发页面刷新。

### 6.2 ReAct Agent 编排层

文件：`agent/react_agent.py`

- 使用 `TypedDict` 定义消息状态 `AgentState`。
- 通过 `Annotated[list, operator.add]` 累积图执行过程中的消息。
- 将七类工具绑定到 DeepSeek 对话模型。
- 使用 `StateGraph` 显式构建 `agent → tools → agent` 循环。
- 根据 AIMessage 是否包含 `tool_calls` 决定继续调用工具或结束。

### 6.3 工具层

文件：`agent/tools/agent_tools.py`

当前绑定工具包括：

1. `rag_retrieve`：检索扫地机器人知识库。
2. `get_weather`：获取指定城市天气。
3. `get_user_location`：获取用户所在城市。
4. `get_user_id`：获取当前用户 ID。
5. `get_current_month`：获取当前月份。
6. `fetch_external_data`：按用户和月份读取设备使用记录。
7. `fill_context_for_report`：标记报告生成场景。

其中外部数据采用按需加载与进程内缓存：首次调用时读取 CSV，并转换为 `用户 ID → 月份 → 使用指标` 的嵌套字典，后续查询直接访问缓存。

### 6.4 RAG 服务层

文件：`rag/rag_service.py`、`rag/vector_store.py`

- 文档加载：支持 TXT 和 PDF。
- 文本切分：递归切分，默认块大小 500、重叠 50。
- 向量化：通过本地 Ollama 调用 BGE-M3。
- 向量库：FAISS 本地持久化。
- 检索：默认返回最相关的 5 个文档块。
- 增量更新：使用文件 MD5 跳过已处理文档。

### 6.5 模型工厂

文件：`model/factory.py`

- 使用抽象工厂接口统一创建 Chat Model 与 Embedding Model。
- Chat Model 使用 DeepSeek OpenAI 兼容接口。
- Embedding 使用本地 Ollama 服务，降低敏感文档上传第三方服务的风险。
- 模型名称通过 YAML 配置管理。

### 6.6 Prompt、配置与日志

- `config/*.yml`：集中管理模型名称、知识库路径、切分参数、Top-K 和 Prompt 路径。
- `prompts/*.txt`：分离普通客服、RAG 总结和报告生成 Prompt。
- `utils/prompt_loader.py`：统一加载 Prompt。
- `utils/logger_handler.py`：同时输出控制台日志和按日期落盘日志。
- `utils/path_tool.py`：统一解析项目绝对路径，减少运行目录差异。

---

## 7. 技术亮点

### 7.1 使用 LangGraph 显式控制 Agent 执行过程

相比直接使用单次 LLM 调用，项目将 Agent 拆成模型节点与工具节点，并通过条件边控制循环。执行路径清晰，后续容易增加人工审核、失败重试、状态持久化或更多业务节点。

### 7.2 RAG 与业务工具统一纳入 Tool Calling

知识库检索不是固定前置步骤，而是作为工具交给模型按意图自主选择；同一个 Agent 既能回答产品知识，也能组合用户、月份和设备记录生成个性化内容。

### 7.3 本地 Embedding 与向量索引

采用 Ollama BGE-M3 和 FAISS，使知识文档向量化及检索可以在本地完成，减少外部 Embedding API 成本，并适合企业内部文档场景。

### 7.4 增量知识库构建

对源文件计算 MD5，只处理新增或内容发生变化的文档，避免每次启动都重复切分和向量化全部语料。

### 7.5 模块化和配置驱动

Agent、工具、RAG、模型、Prompt、配置和日志职责分离；模型名称、检索数量、文本块大小等参数可通过 YAML 调整，无需修改主流程代码。

### 7.6 前端会话体验

使用 Streamlit Session State 保存页面历史消息，并将最终答案转为字符流输出，改善用户等待期间的交互体验。

---

## 8. 简历中的个人职责

以下内容应根据你的真实参与情况选择，不能把未参与的工作写成个人成果。

### 核心开发口径

- 负责智能客服 Agent 整体架构设计，基于 LangGraph 构建 `Agent—Tool—Agent` 状态图，实现模型自主决策、工具调用和多步推理闭环。
- 搭建 RAG 知识库链路，完成 TXT/PDF 文档加载、递归文本切分、BGE-M3 向量化、FAISS 持久化及 Top-K 相似度检索。
- 设计知识库、天气、用户信息和设备使用记录等工具，并通过 LangChain Tool Calling 接入 Agent，实现知识问答与业务数据查询的统一编排。
- 接入 DeepSeek 对话模型和 Ollama 本地 Embedding 服务，通过模型工厂与 YAML 配置解耦模型实现和业务逻辑。
- 实现基于 MD5 的文档增量入库机制，避免重复向量化，提高知识库更新效率。
- 使用 Streamlit 开发聊天页面，实现 Agent 实例缓存、历史消息展示和回答逐字输出。
- 建设 Prompt、配置、路径与日志等基础模块，提升项目可维护性和问题定位效率。

### 如果是独立项目，可使用

- 独立完成需求分析、技术选型、Agent/RAG 核心开发、知识库构建、工具设计和 Streamlit 页面实现。

### 如果是团队项目，可使用

- 作为核心开发成员负责 Agent 编排与 RAG 模块，并参与模型接入、业务工具封装和前端联调。

---

## 9. 可直接放入简历的项目描述

### 版本 A：推荐版

**智扫通——基于 LangGraph 与 RAG 的智能客服 Agent**  
`Python / LangChain / LangGraph / DeepSeek / Ollama / BGE-M3 / FAISS / Streamlit`

- 面向扫地机器人产品咨询、故障排查和个性化报告场景，设计基于 ReAct 的智能客服 Agent，通过 LangGraph 构建模型与工具之间的循环状态图。
- 构建 TXT/PDF 知识库处理链路，使用递归文本切分、Ollama BGE-M3 Embedding 和 FAISS Top-K 检索，为模型回答提供外部知识依据。
- 封装 RAG、天气、用户信息和设备使用记录等 7 类工具，由模型根据用户意图自主选择并完成多步调用。
- 实现 FAISS 本地持久化、文件 MD5 增量去重、YAML 配置管理及文件日志，提升知识库更新效率和系统可维护性。
- 基于 Streamlit 实现聊天界面、会话消息展示和回答逐字输出。

### 版本 B：一页简历压缩版

**基于 LangGraph + RAG 的扫地机器人智能客服**

- 基于 DeepSeek 和 LangGraph 实现 ReAct Agent，通过条件状态图完成意图判断、工具调用、结果回填和答案生成。
- 使用 Ollama BGE-M3 + FAISS 搭建本地 RAG，支持 TXT/PDF 加载、递归切分、Top-K 检索、索引持久化和 MD5 增量更新。
- 封装知识检索、天气、用户及设备数据等工具，支持产品问答、故障建议与个性化报告场景；使用 Streamlit 实现对话交互。

### 版本 C：偏 AI 应用开发岗位

- 基于 LangGraph 设计可循环的 Tool Calling Agent，将 LLM 推理、RAG 检索和业务工具查询整合为统一执行链路。
- 基于 BGE-M3 和 FAISS 构建本地知识检索服务，通过 Prompt 约束模型优先使用检索资料回答产品问题，降低无依据生成风险。
- 采用模型工厂、YAML 配置和模块化目录解耦模型、向量库、工具与 UI，支持后续替换模型或扩展业务工具。

---

## 10. 60 秒面试介绍

这个项目是一个面向扫地机器人的智能客服 Agent，主要解决普通大模型不了解企业产品知识、也无法查询业务数据的问题。系统使用 DeepSeek 作为对话模型，LangGraph 负责 Agent 编排；模型收到问题后会自主判断是否调用 RAG、天气或用户设备数据工具，工具结果作为 Observation 回填，再由模型生成最终答案。RAG 部分使用 Ollama 部署 BGE-M3 Embedding，通过 FAISS 完成本地向量检索，同时支持 TXT/PDF 文档、递归切分、索引持久化和 MD5 增量更新。前端用 Streamlit 实现聊天交互和逐字输出，整体按 Agent、RAG、Model、Tools、Prompt 和 Utils 分层，便于扩展新的模型和业务工具。

---

## 11. 面试可能追问

### 为什么选择 LangGraph？

LangGraph 可以把 Agent 的执行过程表示为显式状态图。项目中模型节点负责决策，工具节点负责执行，通过条件边判断继续调用工具还是结束。相比完全黑盒的 Agent Executor，更容易调试和扩展。

### 为什么同时使用 DeepSeek 和 Ollama？

DeepSeek 负责复杂语言理解、工具选择和答案生成；Ollama BGE-M3 只负责本地 Embedding。这样兼顾生成能力、向量化成本和知识文档隐私。

### 如何避免知识库重复入库？

计算每个源文件的 MD5，将已处理哈希写入记录文件。再次初始化时先检查哈希，已存在则跳过；未存在时才执行加载、切分、向量化和索引保存。

### Agent 如何决定调用工具？

工具名称、参数 Schema 和描述通过 `bind_tools` 提供给模型；System Prompt 同时规定不同问题对应的工具。模型生成 `tool_calls` 后，LangGraph 将状态路由到 ToolNode。

### RAG 如何降低幻觉？

产品知识问题被 Prompt 要求先调用 `rag_retrieve`，模型根据检索出的原始资料总结回答。更完善的生产方案还应加入相似度阈值、引用来源、无答案拒答和离线评测集。

### 如何扩展一个新工具？

使用 `@tool` 定义函数及清晰描述，将工具加入 `ReactAgent` 的工具列表并绑定给模型；如需专门执行策略，再在 Prompt 或 LangGraph 中增加对应规则和节点。

---

## 12. 当前代码的事实校准与改进点

这些内容不建议直接写进简历缺点部分，但面试时必须清楚，避免过度表述。

1. **当前实际向量库是 FAISS，不是 Chroma。** 配置文件名和持久化目录仍叫 `chroma`，README 也保留旧描述。
2. **当前实际模型是 DeepSeek + Ollama BGE-M3，不是 DashScope。**
3. **动态 Prompt 中间件尚未接入主 Agent。** `middleware.py` 实现了工具监控和报告 Prompt 切换，但 `ReactAgent` 当前没有注册这些 Middleware；主链路一直使用 `main_prompt.txt`。
4. **`rag_summarize.txt` 当前未被主链路使用。** RAG 工具直接返回检索原文，由主 Agent 统一总结。
5. **界面的“流式输出”是最终答案按字符拆分展示。** 模型调用本身使用 `invoke`，不是 Token 级原生流式生成。
6. **界面保存了历史消息，但 Agent 每次只接收当前问题。** 因此当前没有真正将多轮历史作为模型上下文。
7. **天气、位置、用户 ID 和当前月份属于模拟数据。** 还没有接入真实 API、登录态或系统时间。
8. **当前没有可验证的效果指标。** 不应在简历中虚构准确率、响应速度或效率提升百分比。
9. **项目 Git 分支当前没有提交历史。** 无法从提交记录判断具体个人贡献，应按真实经历调整职责表述。

---

## 13. 建议补充的数据指标

如果希望简历更有说服力，可以后续真实测试并补充：

- 建立 50～100 条产品问答评测集，统计答案正确率、召回率和无依据回答率。
- 对比无 RAG、不同 `chunk_size`、不同 Top-K 下的回答效果。
- 测试首次建库与增量更新耗时，量化 MD5 去重收益。
- 记录平均响应时间、工具调用成功率和报告生成成功率。
- 对比 DeepSeek 不同模型或不同 Embedding 模型的效果与成本。

只有完成实际测试后，才建议在简历中写入具体百分比或性能数据。
