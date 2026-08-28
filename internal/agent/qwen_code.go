package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/alibaba/skill-up/internal/credential"
	"github.com/alibaba/skill-up/internal/observability"
	"github.com/alibaba/skill-up/internal/runtime"
	"github.com/alibaba/skill-up/pkg/transcript"
)

// QwenCodeAgent implements Agent for the Qwen Code CLI (@qwen-code/qwen-code).
//
// Qwen Code is an open-source terminal coding agent optimized for Qwen models
// (https://github.com/QwenLM/qwen-code). It is a Gemini CLI fork and talks to
// any OpenAI-compatible endpoint via the OPENAI_API_KEY / OPENAI_BASE_URL /
// OPENAI_MODEL environment variables, so its credential plumbing mirrors codex.
type QwenCodeAgent struct {
	CLIAgent
}

const (
	qwenCodeEngineName = "qwen_code"
	qwenCodePackage    = "@qwen-code/qwen-code"
	// qwenCodeBinary is the executable name installed by the npm package.
	qwenCodeBinary = "qwen"
	// Session-line type discriminators in qwen's chat JSONL.
	qwenTypeUser      = "user"
	qwenTypeAssistant = "assistant"
	qwenBlockText     = "text"
	qwenBlockThinking = "thinking"
	qwenBlockToolUse  = "tool_use"
	qwenBlockToolRes  = "tool_result"
)

// qwenCodeExecPathProbeCmd resolves both $HOME/.local/bin (where `npm install
// -g` puts the qwen binary via the bootstrap's npm_config_prefix) and
// $HOME/.nvm/current/bin (where the node interpreter lives — qwen's
// `#!/usr/bin/env node` shebang needs to find node at exec time).
const qwenCodeExecPathProbeCmd = `printf '%s' "$HOME/.local/bin:$HOME/.nvm/current/bin:$PATH"`

// NewQwenCodeAgent creates a new QwenCodeAgent.
func NewQwenCodeAgent(cfg Config) *QwenCodeAgent {
	if cfg.Name == "" {
		cfg.Name = qwenCodeEngineName
	}
	if cfg.CheckCmd == "" {
		cfg.CheckCmd = "command -v qwen"
	}
	if cfg.SkillPath == "" {
		cfg.SkillPath = ".qwen/skills"
	}

	return &QwenCodeAgent{
		CLIAgent: CLIAgent{BaseAgent: NewBaseAgent(cfg)},
	}
}

// Install installs Qwen Code when it is not already available in the runtime.
//
//nolint:dupl // each agent Install shares the same probe→merge→exec lifecycle; the deltas (probe const, default install cmd) are pulled out, leaving the orchestration intentionally similar.
func (a *QwenCodeAgent) Install(ctx context.Context, rt Runtime) error {
	a.probeAndMergePATH(ctx, rt, qwenCodeExecPathProbeCmd)

	opts := ExecOptions{Cwd: "/"}
	opts = a.mergeExecOptionsEnv(ctx, opts, nil, nil)

	installCmd := a.Cfg.InstallCmd
	if installCmd == "" {
		installCmd = defaultQwenCodeInstallCmd()
	}

	execResult, err := rt.Exec(ctx, installCmd, opts)
	if err != nil {
		return fmt.Errorf("install failed: %w", err)
	}
	if execResult.ExitCode != 0 {
		return fmt.Errorf("install failed: %w: %s", ErrAgentInstallFailed, execResult.Stderr)
	}
	return nil
}

// InstallMCP installs MCP servers with the Qwen Code CLI. Qwen Code inherits
// Gemini CLI's `qwen mcp add` command, which shares the claude-compatible
// surface (`--scope`, `-e`, `--transport http`, `--header`).
func (a *QwenCodeAgent) InstallMCP(ctx context.Context, rt Runtime, mcpCfg runtime.MCPConfig) error {
	if len(mcpCfg.Servers) == 0 {
		return nil
	}
	if err := ensureNodeRuntime(ctx, rt, qwenCodeBinary, ExecOptions{}); err != nil {
		return err
	}
	return installMCPServers(ctx, rt, mcpCfg, buildQwenCodeMCPInstallCmd)
}

func buildQwenCodeMCPInstallCmd(server runtime.MCPServerConfig) (string, error) {
	return buildClaudeCompatibleMCPInstallCmd(qwenCodeBinary, qwenCodeEngineName, server)
}

func defaultQwenCodeInstallCmd() string {
	lines := []string{
		"set -e",
		"if command -v qwen >/dev/null 2>&1; then exit 0; fi",
	}
	lines = append(lines, nodeBootstrapLines(agentNodeDefaultVersion)...)
	lines = append(lines, "npm install -g "+shellQuote(qwenCodePackage))
	return strings.Join(lines, "\n")
}

// CheckCredentials reports the OpenAI-compatible env configuration used by
// Qwen Code. A missing key is informational only — Qwen Code can also rely on
// local login state under ~/.qwen/ (e.g. Qwen OAuth).
func (a *QwenCodeAgent) CheckCredentials(ctx context.Context) error {
	a.logCredentialStatus(
		ctx,
		credential.EnvOpenAIAPIKey,
		credential.EnvOpenAIBaseURL,
		"OPENAI_API_KEY not set, qwen_code will rely on existing login state if available",
	)
	return nil
}

// Run executes qwen non-interactively and parses its structured output.
func (a *QwenCodeAgent) Run(ctx context.Context, rt Runtime, opts ExecOptions, messages []transcript.Message) (finalResult *SessionResult, finalErr error) {
	defer func() { a.annotateSessionResult(finalResult) }()
	if err := requireBashTargetShell(rt); err != nil {
		return nil, fmt.Errorf("%s: %w", a.Name(), err)
	}
	start := time.Now()

	instruction := BuildInstructionFromMessages(messages)
	model := a.appliedModelName(ctx)

	envVars := a.credentialEnvVars(credential.EnvOpenAIAPIKey, credential.EnvOpenAIBaseURL)
	// Qwen Code resolves the active model from OPENAI_MODEL when --model is not
	// supplied; mirroring the flag into the env keeps env-only configurations
	// working and matches the OpenAI-compatible provider contract.
	if model != "" {
		envVars[credential.EnvOpenAIModel] = model
	}
	// --yolo auto-approves tool calls but does NOT sandbox: like claude_code
	// (--permission-mode=bypassPermissions) and qodercli, qwen_code relies on
	// the runtime for isolation rather than imposing its own sandbox (qwen's
	// `-s` needs docker/podman on Linux and is unreliable elsewhere). So the
	// "running headless without a sandbox" notice is silenced only when the
	// runtime already isolates execution (docker/opensandbox). On the none
	// runtime (host execution) it is left to surface — it is the user's signal
	// that tools run at host privilege; for untrusted skills, use a sandboxed
	// runtime. See docs/guide/writing-evals.md (engine kwargs / qwen_code).
	if !rt.RequiresProcessSandbox() {
		envVars["QWEN_CODE_SUPPRESS_YOLO_WARNING"] = "1"
	}
	opts = a.mergeExecOptionsEnv(ctx, opts, envVars, a.buildAgentObservabilityAttrs(nil))
	ctx = observability.ContextWithConfiguredAgentSpanAttributes(ctx, opts.Env)

	if err := ensureNodeRuntime(ctx, rt, qwenCodeBinary, opts); err != nil {
		return &SessionResult{
			Engine:     a.Name(),
			ExitCode:   1,
			DurationMs: time.Since(start).Milliseconds(),
			Artifacts:  &SessionArtifacts{},
		}, err
	}

	cmd, promptDelivery, err := deliverPrompt(ctx, rt, opts, instruction, promptCommandBuilder{
		Inline: func(prompt string) string {
			return buildQwenCodeRunCmd(prompt, model)
		},
		StdinFile: func(path string) string {
			return buildQwenCodeRunStdinCmd(path, model)
		},
	})
	if err != nil {
		return &SessionResult{
			Engine:     a.Name(),
			ExitCode:   1,
			DurationMs: time.Since(start).Milliseconds(),
			Artifacts:  &SessionArtifacts{},
		}, err
	}
	result, err := rt.Exec(ctx, cmd, opts)
	sessionResult, protocolErr := a.buildSessionResult(ctx, rt, opts, instruction, start, result)
	if sessionResult != nil {
		sessionResult.PromptDelivery = promptDelivery
	}
	if err != nil {
		return sessionResult, fmt.Errorf("qwen_code run failed: %w", err)
	}
	if result.ExitCode != 0 {
		return sessionResult, fmt.Errorf("qwen_code run failed (exit %d): %s", result.ExitCode, result.Stderr)
	}
	if protocolErr != nil {
		return sessionResult, fmt.Errorf("qwen_code run returned an incomplete structured response: %w", protocolErr)
	}

	return sessionResult, nil
}

func (a *QwenCodeAgent) appliedModelName(_ context.Context) string {
	return strings.TrimSpace(a.Cfg.ModelName)
}

func buildQwenCodeRunCmd(instruction, model string) string {
	// Feed the instruction on stdin rather than as an argument. qwen reads a
	// piped prompt in non-interactive mode and prints the final answer to
	// stdout; doing it this way (a) avoids the deprecated -p/--prompt flag,
	// which upstream warns "will be removed in a future version", and (b) is
	// immune to an instruction that begins with "-" being mis-parsed as a flag
	// (the positional-prompt form is not). --yolo auto-approves every tool
	// action so the run never blocks on a confirmation prompt.
	cmd := "printf '%s' " + shellQuote(instruction) + " | qwen --yolo --output-format stream-json"
	if model != "" {
		cmd += " -m " + shellQuote(model)
	}
	return cmd
}

func buildQwenCodeRunStdinCmd(promptPath, model string) string {
	cmd := "cat " + shellQuote(promptPath) + " | qwen --yolo --output-format stream-json"
	if model != "" {
		cmd += " -m " + shellQuote(model)
	}
	return cmd
}

// buildSessionResult parses qwen's stdout protocol directly. The protocol is
// authoritative: filesystem session discovery is intentionally not used as a
// fallback because a missing or stale session file can turn an unfinished tool
// turn into an apparently successful assistant answer.
func (a *QwenCodeAgent) buildSessionResult(ctx context.Context, rt Runtime, opts ExecOptions, instruction string, start time.Time, result ExecResult) (*SessionResult, error) {
	cleanupCtx, cleanupCancel := sessionCleanupContext(ctx)
	defer cleanupCancel()

	generatedFiles := []string{}
	if artifactPath, err := persistSessionArtifact(cleanupCtx, rt, opts.ArtifactDir, "stdout.txt", result.Stdout); err == nil {
		if opts.ArtifactDir == "" {
			generatedFiles = append(generatedFiles, artifactPath)
		}
	}

	parsed, protocolErr := parseQwenStreamOutput(result.Stdout, instruction)

	return &SessionResult{
		Engine:       a.Name(),
		ExitCode:     result.ExitCode,
		DurationMs:   time.Since(start).Milliseconds(),
		Turns:        countTurns(parsed.transcript),
		InputTokens:  parsed.inputTokens,
		OutputTokens: parsed.outputTokens,
		FinalMessage: parsed.finalMessage,
		Stderr:       result.Stderr,
		Transcript:   parsed.transcript,
		SessionID:    parsed.sessionID,
		Artifacts: &SessionArtifacts{
			GeneratedFiles: generatedFiles,
		},
	}, protocolErr
}

type qwenStreamParseResult struct {
	transcript   transcript.Transcript
	finalMessage string
	sessionID    string
	inputTokens  int
	outputTokens int
}

type qwenStreamEnvelope struct {
	Type      string             `json:"type"`
	Subtype   string             `json:"subtype,omitempty"`
	SessionID string             `json:"session_id,omitempty"`
	IsError   bool               `json:"is_error,omitempty"`
	Message   *qwenStreamMessage `json:"message,omitempty"`
	Result    string             `json:"result,omitempty"`
	Usage     qwenStreamUsage    `json:"usage"`
	Error     *qwenStreamError   `json:"error,omitempty"`
}

type qwenStreamMessage struct {
	Content json.RawMessage `json:"content"`
	Usage   qwenStreamUsage `json:"usage"`
}

type qwenStreamBlock struct {
	Type      string         `json:"type"`
	Text      string         `json:"text,omitempty"`
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name,omitempty"`
	Input     map[string]any `json:"input,omitempty"`
	ToolUseID string         `json:"tool_use_id,omitempty"`
	Content   any            `json:"content,omitempty"`
	IsError   bool           `json:"is_error,omitempty"`
}

type qwenStreamUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

type qwenStreamError struct {
	Message string `json:"message"`
}

type qwenStreamParseState struct {
	parsed          qwenStreamParseResult
	pendingTools    map[string]struct{}
	terminalSeen    bool
	terminalSuccess bool
	terminalError   string
}

func parseQwenStreamOutput(output, instruction string) (qwenStreamParseResult, error) {
	state := qwenStreamParseState{
		parsed: qwenStreamParseResult{
			transcript: transcript.Transcript{{Role: transcript.RoleUser, Content: instruction, Turn: 1}},
		},
		pendingTools: make(map[string]struct{}),
	}

	scanner := bufio.NewScanner(strings.NewReader(output))
	const maxStreamLine = 16 << 20
	scanner.Buffer(make([]byte, 64*1024), maxStreamLine)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var envelope qwenStreamEnvelope
		if err := json.Unmarshal([]byte(line), &envelope); err != nil {
			return state.parsed, fmt.Errorf("decode stream-json event: %w", err)
		}
		if err := state.apply(envelope); err != nil {
			return state.parsed, err
		}
	}
	if err := scanner.Err(); err != nil {
		return state.parsed, fmt.Errorf("read stream-json output: %w", err)
	}
	if err := state.validateTerminal(); err != nil {
		return state.parsed, err
	}
	return state.parsed, nil
}

func (state *qwenStreamParseState) apply(envelope qwenStreamEnvelope) error {
	if envelope.SessionID != "" {
		if state.parsed.sessionID != "" && state.parsed.sessionID != envelope.SessionID {
			return fmt.Errorf("stream-json session changed from %q to %q", state.parsed.sessionID, envelope.SessionID)
		}
		state.parsed.sessionID = envelope.SessionID
	}
	switch envelope.Type {
	case qwenTypeAssistant:
		return state.applyAssistant(envelope.Message)
	case qwenTypeUser:
		return state.applyUser(envelope.Message)
	case "result":
		return state.applyResult(envelope)
	default:
		return nil
	}
}

func (state *qwenStreamParseState) applyAssistant(message *qwenStreamMessage) error {
	if message == nil {
		return errors.New("assistant event omitted message")
	}
	blocks, err := parseQwenStreamBlocks(message.Content)
	if err != nil {
		return fmt.Errorf("decode assistant content: %w", err)
	}
	for _, block := range blocks {
		switch block.Type {
		case qwenBlockText:
			if block.Text != "" {
				state.parsed.transcript = append(state.parsed.transcript, transcript.Message{Role: transcript.RoleAssistant, Content: block.Text, Turn: 1})
				state.parsed.finalMessage = block.Text
			}
		case qwenBlockThinking:
		case qwenBlockToolUse:
			if err := state.applyToolUse(block); err != nil {
				return err
			}
		}
	}
	state.parsed.inputTokens = max(state.parsed.inputTokens, message.Usage.InputTokens)
	state.parsed.outputTokens = max(state.parsed.outputTokens, message.Usage.OutputTokens)
	return nil
}

func (state *qwenStreamParseState) applyToolUse(block qwenStreamBlock) error {
	if block.ID == "" || block.Name == "" {
		return errors.New("tool_use event omitted id or name")
	}
	if _, exists := state.pendingTools[block.ID]; exists {
		return fmt.Errorf("tool_use id %q was emitted more than once", block.ID)
	}
	state.pendingTools[block.ID] = struct{}{}
	state.parsed.transcript = append(state.parsed.transcript, transcript.Message{Role: transcript.RoleToolCall, ToolCall: &transcript.ToolCallInfo{ID: block.ID, Name: block.Name, Arguments: block.Input}, Turn: 1})
	return nil
}

func (state *qwenStreamParseState) applyUser(message *qwenStreamMessage) error {
	if message == nil {
		return nil
	}
	blocks, err := parseQwenStreamBlocks(message.Content)
	if err != nil {
		return fmt.Errorf("decode user content: %w", err)
	}
	for _, block := range blocks {
		if block.Type == qwenBlockToolRes {
			if err := state.applyToolResult(block); err != nil {
				return err
			}
		}
	}
	return nil
}

func (state *qwenStreamParseState) applyToolResult(block qwenStreamBlock) error {
	if block.ToolUseID == "" {
		return errors.New("tool_result event omitted tool_use_id")
	}
	if _, exists := state.pendingTools[block.ToolUseID]; !exists {
		return fmt.Errorf("tool_result references unknown tool_use_id %q", block.ToolUseID)
	}
	status := toolStatusSuccess
	if block.IsError {
		status = toolStatusError
	}
	delete(state.pendingTools, block.ToolUseID)
	state.parsed.transcript = append(state.parsed.transcript, transcript.Message{Role: transcript.RoleToolResult, ToolResult: &transcript.ToolResultInfo{CallID: block.ToolUseID, Status: status, Content: block.Content}, Turn: 1})
	return nil
}

func (state *qwenStreamParseState) applyResult(envelope qwenStreamEnvelope) error {
	if state.terminalSeen {
		return errors.New("stream-json emitted more than one terminal result")
	}
	state.terminalSeen = true
	state.terminalSuccess = envelope.Subtype == "success" && !envelope.IsError
	if envelope.Error != nil {
		state.terminalError = envelope.Error.Message
	}
	// The terminal result is Qwen's authoritative final response. Earlier
	// assistant text can be progress emitted before a tool call and must not be
	// graded when the terminal result is empty or different.
	state.parsed.finalMessage = envelope.Result
	state.parsed.inputTokens = max(state.parsed.inputTokens, envelope.Usage.InputTokens)
	state.parsed.outputTokens = max(state.parsed.outputTokens, envelope.Usage.OutputTokens)
	return nil
}

func (state *qwenStreamParseState) validateTerminal() error {
	if !state.terminalSeen {
		return errors.New("terminal result event is missing")
	}
	if !state.terminalSuccess {
		if state.terminalError == "" {
			state.terminalError = "qwen reported an execution error"
		}
		return fmt.Errorf("terminal result failed: %s", state.terminalError)
	}
	if len(state.pendingTools) > 0 {
		return fmt.Errorf("terminal result left %d tool call(s) without results", len(state.pendingTools))
	}
	if strings.TrimSpace(state.parsed.finalMessage) == "" {
		return errors.New("terminal result contained no final assistant message")
	}
	return nil
}

func parseQwenStreamBlocks(content json.RawMessage) ([]qwenStreamBlock, error) {
	if len(content) == 0 || string(content) == "null" {
		return nil, nil
	}
	var blocks []qwenStreamBlock
	if err := json.Unmarshal(content, &blocks); err == nil {
		return blocks, nil
	}
	var text string
	if err := json.Unmarshal(content, &text); err != nil {
		return nil, err
	}
	return []qwenStreamBlock{{Type: qwenBlockText, Text: text}}, nil
}

// qwenSessionEvent is one line of qwen's chat JSONL. qwen is a Gemini CLI fork,
// so messages use the Gemini shape: role ∈ {user, model} and a `parts` array
// whose entries carry text, functionCall or functionResponse.
type qwenSessionEvent struct {
	Type          string              `json:"type"` // user | assistant | system
	Model         string              `json:"model,omitempty"`
	Message       *qwenSessionMessage `json:"message,omitempty"`
	UsageMetadata *qwenUsageMetadata  `json:"usageMetadata,omitempty"`
}

type qwenSessionMessage struct {
	Role  string            `json:"role"`
	Parts []qwenSessionPart `json:"parts"`
}

type qwenSessionPart struct {
	Text             string                `json:"text,omitempty"`
	FunctionCall     *qwenFunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *qwenFunctionResponse `json:"functionResponse,omitempty"`
}

type qwenFunctionCall struct {
	ID   string         `json:"id,omitempty"`
	Name string         `json:"name"`
	Args map[string]any `json:"args,omitempty"`
}

type qwenFunctionResponse struct {
	ID       string `json:"id,omitempty"`
	Name     string `json:"name,omitempty"`
	Response any    `json:"response,omitempty"`
}

// qwenUsageMetadata mirrors Gemini's usageMetadata. totalTokenCount ==
// promptTokenCount + candidatesTokenCount (+ thoughtsTokenCount); cachedContent
// is a subset of prompt, so it is NOT added again to avoid double counting.
type qwenUsageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount"`
	TotalTokenCount         int `json:"totalTokenCount"`
}

// parseQwenSessionFile reads qwen's chat JSONL and returns the transcript, the
// final assistant message, and high-water token counts. Token semantics follow
// the other agents: max input (promptTokenCount) and max output
// (candidatesTokenCount + thoughtsTokenCount) across assistant lines.
func parseQwenSessionFile(sf string) (trans transcript.Transcript, finalMsg string, inputTokens, outputTokens int) { //nolint:nonamedreturns // named returns document the four positional results
	file, err := os.Open(sf)
	if err != nil {
		return nil, "", 0, 0
	}
	defer file.Close() //nolint:errcheck

	var messages []transcript.Message
	turn := 0

	scanner := bufio.NewScanner(file)
	const maxTokenLen = 1024 * 1024
	scanner.Buffer(make([]byte, maxTokenLen), maxTokenLen)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || line == "[]" || line == "{}" {
			continue
		}
		var ev qwenSessionEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			continue
		}
		if ev.Type == qwenTypeUser {
			turn++
		}
		if ev.Message == nil {
			continue
		}
		if final := appendQwenMessageParts(&messages, ev, max(turn, 1)); final != "" {
			finalMsg = final
		}
		if ev.Type == qwenTypeAssistant && ev.UsageMetadata != nil {
			inputTokens = max(inputTokens, ev.UsageMetadata.PromptTokenCount)
			outputTokens = max(outputTokens, ev.UsageMetadata.CandidatesTokenCount+ev.UsageMetadata.ThoughtsTokenCount)
		}
	}

	if finalMsg == "" {
		finalMsg = transcript.Transcript(messages).FinalAssistantMessage()
	}
	return messages, finalMsg, inputTokens, outputTokens
}

// appendQwenMessageParts projects one session line's parts into transcript
// messages (text → user/assistant, functionCall → tool_call, functionResponse
// → tool_result) and returns the assistant text when the line is an assistant
// turn, so the caller can track the final message.
func appendQwenMessageParts(messages *[]transcript.Message, ev qwenSessionEvent, turn int) string {
	role := transcript.RoleAssistant
	if ev.Type == qwenTypeUser {
		role = transcript.RoleUser
	}

	var textParts []string
	for _, p := range ev.Message.Parts {
		switch {
		case p.FunctionCall != nil:
			*messages = append(*messages, transcript.Message{
				Role: transcript.RoleToolCall,
				ToolCall: &transcript.ToolCallInfo{
					ID:        p.FunctionCall.ID,
					Name:      p.FunctionCall.Name,
					Arguments: p.FunctionCall.Args,
				},
				Turn: turn,
			})
		case p.FunctionResponse != nil:
			*messages = append(*messages, transcript.Message{
				Role: transcript.RoleToolResult,
				ToolResult: &transcript.ToolResultInfo{
					CallID:  p.FunctionResponse.ID,
					Status:  toolStatusSuccess,
					Content: contentBlockToString(p.FunctionResponse.Response),
				},
				Turn: turn,
			})
		case p.Text != "":
			textParts = append(textParts, p.Text)
		}
	}

	if len(textParts) == 0 {
		return ""
	}
	content := strings.Join(textParts, "\n\n")
	*messages = append(*messages, transcript.Message{Role: role, Content: content, Turn: turn})
	if role == transcript.RoleAssistant {
		return content
	}
	return ""
}
