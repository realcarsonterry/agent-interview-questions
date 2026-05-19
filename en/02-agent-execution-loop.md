# Question 2: Agent Execution Loop in Production

**[English](../en/02-agent-execution-loop.md) | [中文](../zh/02-agent-execution-loop.md)**

## Question

**How do you implement the Agent execution loop (Plan→Act→Observe→Reflect) in production environments? How do you design exception handling for each stage (such as Act failures, Observe returning no results)?**

---

## Answer

This is a core question about Agent system architecture. Let me explain the complete production implementation solution.

## **Agent Execution Loop Architecture**

```python
class AgentExecutor:
    def __init__(self, max_iterations=10, timeout=300):
        self.max_iterations = max_iterations
        self.timeout = timeout
        self.state = AgentState()
        
    async def run(self, task: str) -> AgentResult:
        """Main execution loop"""
        start_time = time.time()
        
        for iteration in range(self.max_iterations):
            # Timeout check
            if time.time() - start_time > self.timeout:
                return self._handle_timeout(iteration)
            
            try:
                # 1. Plan stage
                plan = await self._plan_with_retry(task, self.state)
                
                # 2. Act stage
                action_result = await self._act_with_fallback(plan)
                
                # 3. Observe stage
                observation = await self._observe_with_validation(action_result)
                
                # 4. Reflect stage
                reflection = await self._reflect(observation, self.state)
                
                # Update state
                self.state.update(plan, action_result, observation, reflection)
                
                # Check if complete
                if reflection.is_complete:
                    return AgentResult.success(self.state)
                    
            except CriticalError as e:
                # Unrecoverable error, terminate immediately
                return AgentResult.failure(e, self.state)
            except RecoverableError as e:
                # Recoverable error, log and continue
                self.state.add_error(e)
                continue
        
        # Reached max iterations
        return self._handle_max_iterations()
```

## **Stage 1: Plan Stage Exception Handling**

```python
async def _plan_with_retry(self, task: str, state: AgentState) -> Plan:
    """Plan stage: Planning generation with retry"""
    
    retry_config = {
        'max_attempts': 3,
        'backoff': 'exponential',  # 1s, 2s, 4s
        'fallback_strategy': 'simplify'
    }
    
    for attempt in range(retry_config['max_attempts']):
        try:
            # Build prompt with historical context
            prompt = self._build_plan_prompt(task, state, attempt)
            
            # Call LLM to generate plan
            plan_text = await self.llm.generate(
                prompt, 
                temperature=0.7 - attempt * 0.2  # Lower temperature on retry
            )
            
            # Validate plan legality
            plan = self._parse_and_validate_plan(plan_text)
            
            # Check if plan is stuck in a loop
            if self._is_plan_loop(plan, state.history):
                raise PlanLoopError("Detected repeated plan")
            
            return plan
            
        except LLMTimeoutError:
            # LLM timeout, retry with shorter prompt
            if attempt < retry_config['max_attempts'] - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            else:
                # Last attempt failed, use fallback plan
                return self._get_fallback_plan(task, state)
                
        except PlanParseError as e:
            # Plan parsing failed, request LLM to regenerate
            state.add_feedback(f"Plan format error: {e}, please use JSON format")
            continue
            
        except PlanLoopError:
            # Stuck in loop, force strategy change
            state.add_constraint("Must try a different approach")
            continue
    
    # All retries failed, downgrade to simple plan
    return Plan.simple_fallback(task)
```

**Plan Stage Exception Types:**
- **LLM Timeout/Rate Limiting**: Exponential backoff retry, eventually downgrade to template plan
- **Plan Parsing Failure**: Provide error feedback, request regeneration
- **Plan Loop**: Detect history, force strategy change
- **Infeasible Plan**: Static analysis of tool availability, intercept early

## **Stage 2: Act Stage Exception Handling**

```python
async def _act_with_fallback(self, plan: Plan) -> ActionResult:
    """Act stage: Action execution with fallback"""
    
    action = plan.next_action
    
    # Pre-action safety check
    if not self._is_action_safe(action):
        raise CriticalError(f"Dangerous action intercepted: {action}")
    
    try:
        # Execute action (with timeout)
        result = await asyncio.wait_for(
            self._execute_action(action),
            timeout=action.timeout or 30
        )
        
        # Validate execution result
        if not result.is_valid():
            raise ActionValidationError(result.error)
        
        return result
        
    except asyncio.TimeoutError:
        # Action timeout handling
        return self._handle_action_timeout(action)
        
    except ToolNotFoundError as e:
        # Tool doesn't exist, try alternative tool
        alternative = self._find_alternative_tool(action.tool)
        if alternative:
            return await self._execute_action(
                action.with_tool(alternative)
            )
        else:
            # No alternative tool, return failure but continue
            return ActionResult.failure(
                error=f"Tool unavailable: {e}",
                recoverable=True
            )
            
    except PermissionError as e:
        # Insufficient permissions, log and skip
        self.state.add_blocked_action(action)
        return ActionResult.skipped(reason=str(e))
        
    except NetworkError as e:
        # Network error, retry 3 times
        for retry in range(3):
            await asyncio.sleep(2 ** retry)
            try:
                return await self._execute_action(action)
            except NetworkError:
                continue
        # Retry failed, mark as temporary failure
        return ActionResult.temporary_failure(e)
        
    except Exception as e:
        # Unexpected error, log detailed information
        logger.error(f"Act failed: {action}", exc_info=True)
        
        # Determine if recoverable
        if self._is_recoverable_error(e):
            return ActionResult.failure(error=str(e), recoverable=True)
        else:
            raise CriticalError(f"Unrecoverable execution error: {e}")
```

**Act Stage Exception Strategy:**

| Exception Type | Handling Strategy | Continue? |
|----------------|-------------------|-----------|
| **Tool Timeout** | Terminate execution, return partial results | ✅ Continue |
| **Tool Not Found** | Find alternative tool, skip if none | ✅ Continue |
| **Permission Denied** | Log blocked_actions, skip | ✅ Continue |
| **Network Error** | Retry 3 times, mark temporary failure if failed | ✅ Continue |
| **Parameter Error** | Attempt auto-correction, re-Plan if unable | ✅ Continue |
| **System Crash** | Terminate immediately, save state | ❌ Terminate |

## **Stage 3: Observe Stage Exception Handling**

```python
async def _observe_with_validation(self, action_result: ActionResult) -> Observation:
    """Observe stage: Observation extraction with validation"""
    
    try:
        # Case 1: Act completely failed
        if action_result.is_failure():
            return Observation.from_failure(
                error=action_result.error,
                suggestion="Try other methods or simplify task"
            )
        
        # Case 2: Act succeeded but no output
        if action_result.is_empty():
            return self._handle_empty_result(action_result)
        
        # Case 3: Output too large, needs summarization
        if len(action_result.output) > self.max_observation_size:
            return await self._summarize_observation(action_result)
        
        # Case 4: Output format anomaly
        observation = self._parse_observation(action_result.output)
        if not observation.is_valid():
            # Attempt to repair format
            observation = await self._repair_observation(action_result)
        
        # Extract key information
        observation.extract_key_facts()
        
        return observation
        
    except ObservationParseError as e:
        # Cannot parse observation result, return raw output
        logger.warning(f"Observation parsing failed: {e}")
        return Observation.raw(action_result.output)

def _handle_empty_result(self, action_result: ActionResult) -> Observation:
    """Handle empty result cases"""
    
    action = action_result.action
    
    # Analyze why there's no result
    if action.type == "search":
        return Observation(
            content="Search returned no results",
            suggestion="Try broader search terms or different search tool",
            confidence=0.8
        )
    elif action.type == "read_file":
        return Observation(
            content="File is empty or doesn't exist",
            suggestion="Check file path or look for related files",
            confidence=0.9
        )
    else:
        return Observation(
            content=f"{action.type} executed successfully but no output",
            suggestion="May need to check execution parameters or try other methods",
            confidence=0.5
        )

async def _summarize_observation(self, action_result: ActionResult) -> Observation:
    """Summarize oversized observation results"""
    
    # Use LLM summarization (small model, fast)
    summary = await self.llm.generate(
        f"Summarize key information from the following content (within 200 words):\n{action_result.output[:5000]}",
        model="claude-haiku",  # Use fast model
        max_tokens=300
    )
    
    return Observation(
        content=summary,
        raw_output=action_result.output,  # Keep original output
        is_summarized=True
    )
```

**Observe Stage Exception Strategy:**
- **No Results**: Analyze reason, provide suggestive observation
- **Results Too Large**: LLM summarization + retain original data
- **Format Error**: Attempt auto-repair, return raw text if failed
- **Irrelevant Results**: Mark low confidence, Reflect stage will re-plan

## **Stage 4: Reflect Stage Exception Handling**

```python
async def _reflect(self, observation: Observation, state: AgentState) -> Reflection:
    """Reflect stage: Reflection and decision-making"""
    
    try:
        # Build reflection prompt
        reflection_prompt = f"""
Task: {state.original_task}
Steps executed: {len(state.history)}
Latest observation: {observation.content}
Historical errors: {state.errors}

Please analyze:
1. How is the current progress? (0-100%)
2. Do we need to change strategy?
3. What should be the next step?
4. Is the task completed?
"""
        
        reflection_text = await self.llm.generate(reflection_prompt)
        reflection = self._parse_reflection(reflection_text)
        
        # Anomaly detection
        if reflection.progress < state.last_progress - 10:
            # Progress regression, may be stuck
            reflection.add_warning("Progress regressed, consider changing strategy")
        
        if len(state.errors) > 5:
            # Too many errors, suggest simplifying task
            reflection.suggest_simplification()
        
        if state.iteration > self.max_iterations * 0.8:
            # Approaching max iterations, accelerate decision
            reflection.force_decision()
        
        return reflection
        
    except Exception as e:
        # Reflect failed, use heuristic decision
        logger.error(f"Reflect failed: {e}")
        return self._heuristic_reflection(observation, state)

def _heuristic_reflection(self, observation: Observation, state: AgentState) -> Reflection:
    """Heuristic reflection (fallback when Reflect fails)"""
    
    # Simple rule-based judgment
    if "success" in observation.content or "complete" in observation.content:
        return Reflection(is_complete=True, confidence=0.7)
    
    if len(state.errors) > 3:
        return Reflection(
            is_complete=False,
            next_strategy="simplify",
            reason="Too many errors, suggest simplifying task"
        )
    
    return Reflection(
        is_complete=False,
        next_strategy="continue",
        reason="Continue current strategy"
    )
```

## **Global Exception Handling Mechanism**

```python
class AgentErrorRecovery:
    """Agent error recovery system"""
    
    @staticmethod
    def classify_error(error: Exception) -> ErrorType:
        """Error classification"""
        if isinstance(error, (LLMTimeoutError, NetworkError)):
            return ErrorType.TRANSIENT  # Transient error, can retry
        elif isinstance(error, (ToolNotFoundError, PermissionError)):
            return ErrorType.RECOVERABLE  # Recoverable, need strategy change
        elif isinstance(error, (SystemError, MemoryError)):
            return ErrorType.CRITICAL  # Critical error, must terminate
        else:
            return ErrorType.UNKNOWN
    
    @staticmethod
    def get_recovery_strategy(error_type: ErrorType, context: AgentState) -> Strategy:
        """Get recovery strategy"""
        if error_type == ErrorType.TRANSIENT:
            return Strategy.RETRY_WITH_BACKOFF
        elif error_type == ErrorType.RECOVERABLE:
            if context.iteration < 3:
                return Strategy.REPLAN
            else:
                return Strategy.SIMPLIFY_TASK
        elif error_type == ErrorType.CRITICAL:
            return Strategy.TERMINATE_AND_SAVE
        else:
            return Strategy.SKIP_AND_CONTINUE
```

## **Production Environment Monitoring**

```python
class AgentMonitoring:
    """Agent execution monitoring"""
    
    def __init__(self):
        self.metrics = MetricsCollector()
    
    def track_execution(self, agent_run: AgentRun):
        """Track execution metrics"""
        
        # Performance metrics
        self.metrics.record("agent.duration", agent_run.duration)
        self.metrics.record("agent.iterations", agent_run.iterations)
        self.metrics.record("agent.llm_calls", agent_run.llm_calls)
        
        # Success rate metrics
        self.metrics.record("agent.success_rate", agent_run.is_success)
        self.metrics.record("agent.plan_success_rate", 
                          agent_run.successful_plans / agent_run.total_plans)
        
        # Exception metrics
        self.metrics.record("agent.error_count", len(agent_run.errors))
        for error in agent_run.errors:
            self.metrics.increment(f"agent.error.{error.type}")
        
        # Alert rules
        if agent_run.iterations > 15:
            self.alert("Agent iteration count too high", severity="warning")
        
        if agent_run.error_rate > 0.5:
            self.alert("Agent error rate too high", severity="critical")
```

## **Real Production Experience**

When I implemented a code review Agent, I encountered these typical problems:

**Problem 1: Frequent Act stage timeouts**
- **Cause**: Repository too large when executing `git diff`
- **Solution**: Added file size pre-check, automatically switch to incremental diff for files >10MB

**Problem 2: Observe stage returning empty results**
- **Cause**: Search keywords too specific
- **Solution**: Detect 3 consecutive empty results in Reflect stage, automatically trigger "broaden search criteria" strategy

**Problem 3: Stuck in Plan loop**
- **Cause**: LLM repeatedly generating same plan
- **Solution**: Maintain Plan fingerprint (hash), when duplicate detected, force add constraint "cannot use previous methods"

## **Best Practices Summary**

1. **Fail Fast, Recover Smart**: Quickly identify unrecoverable errors, intelligently retry recoverable ones
2. **Graceful Degradation**: When optimal strategy fails, have fallback plans
3. **State Persistence**: Save state at each stage for debugging and recovery
4. **Comprehensive Logging**: Record all decisions and errors for post-mortem analysis
5. **Timeout Protection**: Set reasonable timeouts for each stage to prevent infinite loops
6. **Human-in-the-Loop**: For high-risk operations, require human approval

## **Conclusion**

Production Agent systems require:
- **Robust exception handling** at every stage
- **Intelligent retry and fallback** mechanisms
- **Comprehensive monitoring and alerting**
- **Clear error classification** and recovery strategies

The key is to design for failure - assume every stage can fail and have a plan for when it does.
