# Agent 执行环路的异常处理与生产落地

[English](../en/02-agent-execution-loop.md) | [中文](../zh/02-agent-execution-loop.md)

## 问题

**Agent 执行环路（Plan → Act → Observe → Reflect）在生产环境中如何处理异常？请设计一个健壮的错误处理机制。**

---

## 完整回答

### 一、整体架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                      Agent 执行环路                          │
│                                                              │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐ │
│  │  Plan    │──▶│   Act    │──▶│ Observe  │──▶│ Reflect  │ │
│  │  规划    │   │  执行    │   │  观察    │   │  反思    │ │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘ │
│       │              │              │              │         │
│       ▼              ▼              ▼              ▼         │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐ │
│  │错误处理  │   │错误处理  │   │错误处理  │   │错误处理  │ │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘ │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │           全局错误管理与恢复机制                      │   │
│  │  - 错误分类与优先级                                  │   │
│  │  - 重试策略与退避算法                                │   │
│  │  - 降级与 Fallback                                   │   │
│  │  - 监控与告警                                        │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

### 二、各阶段的异常处理

#### 1. Plan 阶段：规划生成的异常处理

**常见异常：**
- LLM 超时或服务不可用
- 生成的计划格式错误（JSON 解析失败）
- 计划逻辑不合理（循环依赖、无法执行的步骤）
- Token 超限

**处理策略：**

```python
class PlanStage:
    def __init__(self, llm_client, max_retries=3, timeout=30):
        self.llm_client = llm_client
        self.max_retries = max_retries
        self.timeout = timeout
        self.fallback_plans = []  # 预定义的 fallback 计划
    
    async def generate_plan(self, task: str, context: dict) -> Plan:
        """生成执行计划，带重试和降级"""
        for attempt in range(self.max_retries):
            try:
                # 1. 调用 LLM 生成计划
                raw_plan = await asyncio.wait_for(
                    self.llm_client.generate(
                        prompt=self._build_prompt(task, context),
                        temperature=0.7 - attempt * 0.2  # 逐步降温
                    ),
                    timeout=self.timeout
                )
                
                # 2. 解析和验证计划
                plan = self._parse_plan(raw_plan)
                self._validate_plan(plan)
                
                return plan
                
            except asyncio.TimeoutError:
                logger.warning(f"Plan generation timeout (attempt {attempt + 1})")
                if attempt == self.max_retries - 1:
                    return self._get_fallback_plan(task)
                await asyncio.sleep(2 ** attempt)  # 指数退避
                
            except JSONDecodeError as e:
                logger.error(f"Plan parsing failed: {e}")
                # 尝试修复 JSON 或使用更严格的提示词
                if attempt < self.max_retries - 1:
                    context["parsing_error"] = str(e)
                    continue
                return self._get_fallback_plan(task)
                
            except PlanValidationError as e:
                logger.error(f"Invalid plan: {e}")
                # 将验证错误反馈给 LLM
                context["validation_error"] = str(e)
                if attempt == self.max_retries - 1:
                    return self._get_fallback_plan(task)
    
    def _validate_plan(self, plan: Plan):
        """验证计划的合理性"""
        # 检查循环依赖
        if self._has_circular_dependency(plan):
            raise PlanValidationError("Circular dependency detected")
        
        # 检查步骤数量
        if len(plan.steps) > 20:
            raise PlanValidationError("Too many steps (max 20)")
        
        # 检查工具可用性
        for step in plan.steps:
            if step.tool not in self.available_tools:
                raise PlanValidationError(f"Tool {step.tool} not available")
    
    def _get_fallback_plan(self, task: str) -> Plan:
        """返回预定义的 fallback 计划"""
        # 根据任务类型返回简化的计划
        if "search" in task.lower():
            return Plan(steps=[
                Step(tool="search", params={"query": task}),
                Step(tool="summarize", params={})
            ])
        return Plan(steps=[Step(tool="ask_human", params={"question": task})])
```

**关键点：**
- **重试 + 降温**：每次重试降低 temperature，提高输出稳定性
- **指数退避**：避免频繁重试导致服务过载
- **Fallback 计划**：预定义简化版计划，确保系统不会完全卡死
- **错误反馈**：将解析/验证错误反馈给 LLM，帮助其自我修正

---

#### 2. Act 阶段：动作执行的异常处理

**常见异常：**
- 工具执行超时
- 工具不存在或参数错误
- 权限不足（API 限流、认证失败）
- 网络错误

**处理策略：**

```python
class ActStage:
    def __init__(self, tool_registry, timeout=60):
        self.tool_registry = tool_registry
        self.timeout = timeout
        self.circuit_breaker = CircuitBreaker()  # 熔断器
    
    async def execute_action(self, step: Step) -> ActionResult:
        """执行单个动作，带超时和降级"""
        tool_name = step.tool
        
        # 1. 检查熔断器状态
        if self.circuit_breaker.is_open(tool_name):
            logger.warning(f"Circuit breaker open for {tool_name}")
            return self._get_degraded_result(step)
        
        try:
            # 2. 获取工具
            tool = self.tool_registry.get(tool_name)
            if tool is None:
                raise ToolNotFoundError(f"Tool {tool_name} not found")
            
            # 3. 验证参数
            validated_params = tool.validate_params(step.params)
            
            # 4. 执行工具（带超时）
            result = await asyncio.wait_for(
                tool.execute(**validated_params),
                timeout=self.timeout
            )
            
            # 5. 记录成功
            self.circuit_breaker.record_success(tool_name)
            return ActionResult(success=True, data=result)
            
        except asyncio.TimeoutError:
            logger.error(f"Tool {tool_name} execution timeout")
            self.circuit_breaker.record_failure(tool_name)
            return ActionResult(
                success=False,
                error="timeout",
                fallback_data=self._get_cached_result(step)
            )
            
        except ToolNotFoundError as e:
            logger.error(str(e))
            # 尝试找到替代工具
            alternative = self._find_alternative_tool(tool_name)
            if alternative:
                logger.info(f"Using alternative tool: {alternative}")
                step.tool = alternative
                return await self.execute_action(step)
            return ActionResult(success=False, error="tool_not_found")
            
        except PermissionError as e:
            logger.error(f"Permission denied for {tool_name}: {e}")
            # 权限错误通常不可恢复，直接跳过
            return ActionResult(
                success=False,
                error="permission_denied",
                should_skip=True
            )
            
        except NetworkError as e:
            logger.error(f"Network error: {e}")
            # 网络错误可以重试
            return ActionResult(
                success=False,
                error="network_error",
                should_retry=True
            )
    
    def _get_degraded_result(self, step: Step) -> ActionResult:
        """降级处理：返回缓存或默认结果"""
        cached = self._get_cached_result(step)
        if cached:
            return ActionResult(
                success=True,
                data=cached,
                is_degraded=True
            )
        return ActionResult(success=False, error="circuit_breaker_open")
    
    def _find_alternative_tool(self, tool_name: str) -> Optional[str]:
        """查找替代工具"""
        alternatives = {
            "web_search": ["duckduckgo_search", "bing_search"],
            "code_interpreter": ["python_repl", "jupyter_kernel"]
        }
        for alt in alternatives.get(tool_name, []):
            if self.tool_registry.get(alt):
                return alt
        return None
```

**关键点：**
- **熔断器**：防止故障工具拖垮整个系统
- **工具替代**：自动切换到备用工具
- **降级处理**：使用缓存或默认值
- **错误分类**：区分可重试错误（网络）和不可重试错误（权限）

---

#### 3. Observe 阶段：观察提取的异常处理

**常见异常：**
- 工具返回结果为空
- 结果格式不符合预期
- 结果过大（超出 context 限制）

**处理策略：**

```python
class ObserveStage:
    def __init__(self, max_result_size=10000):
        self.max_result_size = max_result_size
    
    def extract_observation(self, action_result: ActionResult) -> Observation:
        """从动作结果中提取观察"""
        try:
            # 1. 检查结果是否成功
            if not action_result.success:
                return self._handle_failed_action(action_result)
            
            # 2. 检查结果是否为空
            if not action_result.data:
                logger.warning("Action returned empty result")
                return Observation(
                    content="No data returned",
                    is_empty=True,
                    confidence=0.0
                )
            
            # 3. 检查结果大小
            result_str = str(action_result.data)
            if len(result_str) > self.max_result_size:
                logger.warning(f"Result too large: {len(result_str)} chars")
                # 截断或摘要
                summarized = self._summarize_large_result(action_result.data)
                return Observation(
                    content=summarized,
                    is_truncated=True,
                    original_size=len(result_str)
                )
            
            # 4. 提取关键信息
            observation = self._extract_key_info(action_result.data)
            return observation
            
        except Exception as e:
            logger.error(f"Observation extraction failed: {e}")
            return Observation(
                content=f"Error extracting observation: {str(e)}",
                is_error=True
            )
    
    def _handle_failed_action(self, action_result: ActionResult) -> Observation:
        """处理失败的动作"""
        error_type = action_result.error
        
        if error_type == "timeout":
            return Observation(
                content="Action timed out, using cached data",
                data=action_result.fallback_data,
                confidence=0.5
            )
        elif error_type == "permission_denied":
            return Observation(
                content="Permission denied, skipping this step",
                should_skip=True
            )
        else:
            return Observation(
                content=f"Action failed: {error_type}",
                is_error=True
            )
    
    def _summarize_large_result(self, data: Any) -> str:
        """摘要过大的结果"""
        # 使用 LLM 或启发式方法摘要
        if isinstance(data, list):
            return f"List with {len(data)} items. First 3: {data[:3]}"
        elif isinstance(data, dict):
            keys = list(data.keys())[:5]
            return f"Dict with keys: {keys}..."
        else:
            return str(data)[:1000] + "... (truncated)"
```

**关键点：**
- **空结果处理**：标记为空，但不中断流程
- **大结果摘要**：防止超出 context 限制
- **置信度评分**：降级数据标记低置信度

---

#### 4. Reflect 阶段：反思与决策

**常见异常：**
- 无法判断任务是否完成
- 陷入循环（重复相同的动作）
- 偏离原始目标

**处理策略：**

```python
class ReflectStage:
    def __init__(self, max_iterations=10):
        self.max_iterations = max_iterations
        self.action_history = []
    
    def reflect(self, observation: Observation, original_task: str) -> Decision:
        """反思并决定下一步"""
        # 1. 检查迭代次数
        if len(self.action_history) >= self.max_iterations:
            logger.warning("Max iterations reached")
            return Decision(
                action="terminate",
                reason="Max iterations exceeded",
                success=False
            )
        
        # 2. 检查循环
        if self._is_looping():
            logger.warning("Loop detected")
            return Decision(
                action="ask_human",
                reason="Stuck in a loop, need human intervention"
            )
        
        # 3. 检查目标偏离
        if self._is_off_track(observation, original_task):
            logger.warning("Off track detected")
            return Decision(
                action="replan",
                reason="Current approach is off track"
            )
        
        # 4. 正常决策
        if observation.is_error:
            return self._handle_error_observation(observation)
        elif observation.should_skip:
            return Decision(action="skip_and_continue")
        elif self._is_task_complete(observation, original_task):
            return Decision(action="terminate", success=True)
        else:
            return Decision(action="continue")
    
    def _is_looping(self) -> bool:
        """检测是否陷入循环"""
        if len(self.action_history) < 3:
            return False
        
        # 检查最近 3 个动作是否重复
        recent = self.action_history[-3:]
        if len(set(recent)) == 1:
            return True
        
        # 检查是否在两个动作之间来回切换
        if len(self.action_history) >= 4:
            if (self.action_history[-1] == self.action_history[-3] and
                self.action_history[-2] == self.action_history[-4]):
                return True
        
        return False
    
    def _handle_error_observation(self, observation: Observation) -> Decision:
        """处理错误观察的启发式决策"""
        # 根据错误类型决定策略
        if "timeout" in observation.content.lower():
            return Decision(action="retry", max_retries=2)
        elif "not found" in observation.content.lower():
            return Decision(action="replan")
        else:
            return Decision(action="ask_human")
```

**关键点：**
- **循环检测**：防止 Agent 卡死
- **目标对齐**：定期检查是否偏离原始任务
- **启发式 Fallback**：根据错误类型自动决策

---

### 三、全局错误管理机制

#### 1. 错误分类

```python
class ErrorCategory(Enum):
    TRANSIENT = "transient"      # 临时错误（网络抖动）
    RECOVERABLE = "recoverable"  # 可恢复错误（超时、限流）
    FATAL = "fatal"              # 致命错误（权限、配置）

class ErrorHandler:
    def classify_error(self, error: Exception) -> ErrorCategory:
        """分类错误"""
        if isinstance(error, (NetworkError, TimeoutError)):
            return ErrorCategory.TRANSIENT
        elif isinstance(error, (RateLimitError, ResourceExhaustedError)):
            return ErrorCategory.RECOVERABLE
        elif isinstance(error, (PermissionError, ConfigurationError)):
            return ErrorCategory.FATAL
        else:
            return ErrorCategory.RECOVERABLE
    
    def get_recovery_strategy(self, category: ErrorCategory) -> str:
        """获取恢复策略"""
        strategies = {
            ErrorCategory.TRANSIENT: "retry_with_backoff",
            ErrorCategory.RECOVERABLE: "fallback_or_degrade",
            ErrorCategory.FATAL: "terminate_and_alert"
        }
        return strategies[category]
```

#### 2. 熔断器实现

```python
class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failures = defaultdict(int)
        self.last_failure_time = {}
        self.state = defaultdict(lambda: "closed")  # closed, open, half_open
    
    def is_open(self, tool_name: str) -> bool:
        """检查熔断器是否打开"""
        if self.state[tool_name] == "open":
            # 检查是否可以进入半开状态
            if time.time() - self.last_failure_time[tool_name] > self.timeout:
                self.state[tool_name] = "half_open"
                return False
            return True
        return False
    
    def record_failure(self, tool_name: str):
        """记录失败"""
        self.failures[tool_name] += 1
        self.last_failure_time[tool_name] = time.time()
        
        if self.failures[tool_name] >= self.failure_threshold:
            self.state[tool_name] = "open"
            logger.warning(f"Circuit breaker opened for {tool_name}")
    
    def record_success(self, tool_name: str):
        """记录成功"""
        if self.state[tool_name] == "half_open":
            self.state[tool_name] = "closed"
            self.failures[tool_name] = 0
            logger.info(f"Circuit breaker closed for {tool_name}")
```

#### 3. 监控与告警

```python
class AgentMonitor:
    def __init__(self):
        self.metrics = {
            "total_iterations": 0,
            "failed_plans": 0,
            "failed_actions": 0,
            "timeouts": 0,
            "circuit_breaker_trips": 0
        }
    
    def record_event(self, event_type: str, metadata: dict = None):
        """记录事件"""
        self.metrics[event_type] = self.metrics.get(event_type, 0) + 1
        
        # 发送到监控系统（Prometheus, DataDog 等）
        self._send_to_monitoring(event_type, metadata)
        
        # 检查告警阈值
        self._check_alerts()
    
    def _check_alerts(self):
        """检查告警条件"""
        # 失败率过高
        if self.metrics["failed_actions"] / max(self.metrics["total_iterations"], 1) > 0.5:
            self._send_alert("High failure rate detected")
        
        # 熔断器频繁触发
        if self.metrics["circuit_breaker_trips"] > 10:
            self._send_alert("Circuit breaker tripping frequently")
```

---

### 四、实践经验总结

#### 1. Plan 阶段最佳实践
- **降温策略**：重试时逐步降低 temperature（0.7 → 0.5 → 0.3）
- **结构化输出**：使用 JSON Schema 约束 LLM 输出格式
- **计划验证**：检查循环依赖、步骤数量、工具可用性

#### 2. Act 阶段最佳实践
- **超时设置**：根据工具类型设置不同超时（搜索 30s，代码执行 60s）
- **熔断器**：5 次失败后打开，60 秒后尝试半开
- **工具替代**：维护工具的等价替代列表

#### 3. Observe 阶段最佳实践
- **结果摘要**：超过 10KB 的结果自动摘要
- **置信度评分**：降级数据标记 0.5，正常数据 1.0
- **空结果处理**：不中断流程，但降低置信度

#### 4. Reflect 阶段最佳实践
- **循环检测**：检查最近 3-4 个动作是否重复
- **最大迭代**：设置 10-15 次迭代上限
- **人工介入**：复杂情况下主动请求人工帮助

---

### 五、完整示例代码

```python
class RobustAgent:
    def __init__(self):
        self.plan_stage = PlanStage(llm_client, max_retries=3)
        self.act_stage = ActStage(tool_registry, timeout=60)
        self.observe_stage = ObserveStage(max_result_size=10000)
        self.reflect_stage = ReflectStage(max_iterations=10)
        self.monitor = AgentMonitor()
    
    async def run(self, task: str) -> AgentResult:
        """运行 Agent 主循环"""
        context = {"task": task}
        
        try:
            # 1. Plan
            plan = await self.plan_stage.generate_plan(task, context)
            if plan is None:
                return AgentResult(success=False, error="Planning failed")
            
            # 2. 执行循环
            for step in plan.steps:
                self.monitor.record_event("total_iterations")
                
                # Act
                action_result = await self.act_stage.execute_action(step)
                if not action_result.success:
                    self.monitor.record_event("failed_actions")
                
                # Observe
                observation = self.observe_stage.extract_observation(action_result)
                
                # Reflect
                decision = self.reflect_stage.reflect(observation, task)
                
                if decision.action == "terminate":
                    return AgentResult(
                        success=decision.success,
                        data=observation.content
                    )
                elif decision.action == "replan":
                    plan = await self.plan_stage.generate_plan(task, context)
                elif decision.action == "ask_human":
                    return AgentResult(
                        success=False,
                        error="Human intervention required",
                        data=observation.content
                    )
            
            return AgentResult(success=True, data="Task completed")
            
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            self.monitor.record_event("fatal_error", {"error": str(e)})
            return AgentResult(success=False, error=str(e))
```

---

## 总结

一个健壮的 Agent 执行环路需要：

1. **分层错误处理**：每个阶段独立处理异常
2. **错误分类**：区分临时、可恢复、致命错误
3. **降级策略**：Fallback 计划、缓存、工具替代
4. **熔断保护**：防止故障扩散
5. **循环检测**：避免 Agent 卡死
6. **监控告警**：实时发现问题

**核心原则**：**优雅降级，永不崩溃**。即使所有工具都失败，Agent 也应该能够返回有意义的结果或请求人工帮助。
