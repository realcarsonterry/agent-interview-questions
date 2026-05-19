# AI Agent 工程师面试题与答案

**[English](README.md) | [中文](README_zh.md)**

一套全面的 AI Agent 工程师岗位技术面试题及详细答案，涵盖生产级系统设计、架构和实现。

## 📋 概述

本仓库包含构建生产级 AI Agent 系统的关键主题深度问答，包括：

- **流式架构**：实时 LLM 输出传输机制
- **Agent 执行环路**：自主 Agent 工作流的生产实现
- **大规模 RAG 系统**：百万级文档检索，延迟 <200ms
- **高并发 LLM 服务**：100+ QPS 智能调度
- **安全防护**：Prompt 注入攻击防御策略

## 📚 问题列表

### 1. [前端实现大模型流式输出：SSE vs WebSocket](./zh/01-sse-vs-websocket.md)
**[English](./en/01-sse-vs-websocket.md) | [中文](./zh/01-sse-vs-websocket.md)**

**主题**：前端实现大模型流式输出

**要点**：
- SSE 与 WebSocket 选型逻辑
- 各自优缺点、适用场景
- 高并发考量
- 跨端兼容性

---

### 2. [Agent 执行环路生产落地](./zh/02-agent-execution-loop.md)
**[English](./en/02-agent-execution-loop.md) | [中文](./zh/02-agent-execution-loop.md)**

**主题**：Plan→Act→Observe→Reflect 环路的生产实现

**要点**：
- 各环节生产实现
- 异常处理（Act 失败、Observe 无结果）
- 重试机制与降级策略
- 监控与可观测性

---

### 3. [百万级文档 RAG 系统](./zh/03-million-scale-rag.md)
**[English](./en/03-million-scale-rag.md) | [中文](./zh/03-million-scale-rag.md)**

**主题**：设计检索延迟 <200ms 的 RAG 系统

**要点**：
- 索引设计与优化（HNSW、IVF）
- 分片策略
- 多级缓存架构
- Milvus/Chroma 实际部署

---

### 4. [高并发 LLM 接口设计](./zh/04-high-concurrency-llm-api.md)
**[English](./en/04-high-concurrency-llm-api.md) | [中文](./zh/04-high-concurrency-llm-api.md)**

**主题**：处理 100+ QPS 的 LLM 推理

**要点**：
- 请求排队与优先级调度
- 削峰与流量整形
- 动态批量推理（Continuous Batching）
- vLLM/TGI 实战实现

---

## 🎯 目标读者

- **AI/ML 工程师**：准备 Agent 系统面试
- **后端工程师**：转型 AI 基础设施岗位
- **系统架构师**：设计生产级 LLM 应用
- **技术面试官**：寻找全面的面试题库

## 💡 使用方法

每个问题文件包含：
1. **完整问题**：原始面试问题
2. **详细答案**：生产级实现细节
3. **代码示例**：实用的 Python 实现
4. **架构图**：系统设计示意图（ASCII 艺术）
5. **性能指标**：真实世界的基准测试和对比
6. **最佳实践**：生产部署经验总结

## 🤝 贡献

欢迎：
- 通过 Pull Request 提交额外的面试问题
- 对现有答案提出改进建议
- 分享您的生产经验和见解
- 报告错误或过时信息

## 📄 许可证

MIT License - 欢迎将这些材料用于面试准备和学习。

## ⚠️ 免责声明

这些答案代表常见的生产实践和架构模式。实际实现可能因具体需求、约束和组织环境而异。请始终根据您的具体用例调整解决方案。

---

**最后更新**：2026年5月

**维护者**：Terry Carson YM
