import Foundation
import LLMProviderKit
import MLXLLM
import MLXLMCommon

/// On-device LLM provider backed by Apple's MLX (`mlx-swift`). Runs fully local
/// on Apple Silicon — no network, no cloud. Plugs into the same `Agent`/UI as any
/// other provider by overriding `complete`/`stream` (LLMProviderKit ≥ 0.1.0-alpha.7).
///
/// Models are Hugging Face MLX repos (e.g. `mlx-community/Qwen2.5-1.5B-Instruct-4bit`);
/// weights download to the cache on first use. Tool-calling is bridged for models
/// whose chat template supports it (e.g. Qwen2.5): tool schemas are passed via the
/// chat template and tool calls parsed back out of the generation.
public actor MLXProvider: LLMProvider {

    public static let name = "mlx"

    public nonisolated let configuration: LLMProviderConfiguration

    /// Loaded model containers, keyed by model id (loading is expensive; reuse).
    private var containers: [String: ModelContainer] = [:]

    public init(configuration: LLMProviderConfiguration) {
        self.configuration = configuration
    }

    /// Convenience configuration for an MLX model id.
    public static func mlx(model: String) -> LLMProviderConfiguration {
        LLMProviderConfiguration(
            name: name,
            baseURL: URL(string: "mlx://local")!,
            defaultModel: model
        )
    }

    // MARK: - LLMProvider (in-process overrides)

    public func complete(_ request: LLMRequest) async throws -> LLMResponse {
        let modelID = try Self.resolveModelID(request, defaultModel: configuration.defaultModel)
        let container = try await container(for: modelID)
        let params = Self.parameters(for: request)

        return try await container.perform { context in
            let userInput = UserInput(chat: Self.chatMessages(request.messages), tools: Self.toolSpecs(request.tools))
            let input = try await context.processor.prepare(input: userInput)
            let processor = ToolCallProcessor()

            var text = ""
            for await item in try MLXLMCommon.generate(input: input, parameters: params, context: context) {
                if case .chunk(let chunk) = item, let display = processor.processChunk(chunk) {
                    text += display
                }
            }

            let toolCalls = processor.toolCalls.map(Self.toLLMToolCall)
            return LLMResponse(
                text: text,
                finishReason: toolCalls.isEmpty ? .stop : .toolCalls,
                toolCalls: toolCalls,
                request: request,
                providerName: Self.name
            )
        }
    }

    public nonisolated func stream(_ request: LLMRequest) -> AsyncThrowingStream<LLMStreamChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let modelID = try Self.resolveModelID(request, defaultModel: self.configuration.defaultModel)
                    let container = try await self.container(for: modelID)
                    let params = Self.parameters(for: request)

                    try await container.perform { context in
                        let userInput = UserInput(chat: Self.chatMessages(request.messages), tools: Self.toolSpecs(request.tools))
                        let input = try await context.processor.prepare(input: userInput)
                        let processor = ToolCallProcessor()

                        for await item in try MLXLMCommon.generate(input: input, parameters: params, context: context) {
                            if case .chunk(let chunk) = item, let display = processor.processChunk(chunk) {
                                continuation.yield(.text(display))
                            }
                        }
                        for call in processor.toolCalls {
                            continuation.yield(.toolCall(Self.toLLMToolCall(call)))
                        }
                        continuation.yield(.finish(reason: .stop, usage: nil))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public nonisolated func availableModels() async throws -> [LLMModelInfo] {
        Self.curatedModels
    }

    public static let curatedModels: [LLMModelInfo] = [
        model("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5 1.5B Instruct (4-bit)", "Small, fast, supports tools."),
        model("mlx-community/Qwen2.5-3B-Instruct-4bit", "Qwen2.5 3B Instruct (4-bit)", "Balanced quality/speed, supports tools."),
        model("mlx-community/Llama-3.2-3B-Instruct-4bit", "Llama 3.2 3B Instruct (4-bit)", "Meta Llama, 4-bit."),
        model("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "Llama 3.1 8B Instruct (4-bit)", "Higher quality, more memory."),
    ]

    private static func model(_ id: String, _ name: String, _ notes: String) -> LLMModelInfo {
        LLMModelInfo(
            id: id, providerName: MLXProvider.name, displayName: name,
            capabilities: [.chat, .textGeneration, .streaming, .tools],
            categories: [.text], notes: notes
        )
    }

    // MARK: - Private

    private func container(for modelID: String) async throws -> ModelContainer {
        if let existing = containers[modelID] { return existing }
        let container = try await LLMModelFactory.shared.loadContainer(
            configuration: ModelConfiguration(id: modelID)
        ) { progress in
            // First-use weight download — surface progress to any UI.
            MLXDownloadReporter.shared.report(model: modelID, fraction: progress.fractionCompleted)
        }
        containers[modelID] = container
        return container
    }

    private static func resolveModelID(_ request: LLMRequest, defaultModel: String?) throws -> String {
        let id = request.model.isEmpty ? (defaultModel ?? "") : request.model
        guard !id.isEmpty else {
            throw LLMError.invalidRequest("MLXProvider: no model id (set defaultModel or request.model).")
        }
        return id
    }

    private static func parameters(for request: LLMRequest) -> GenerateParameters {
        var params = GenerateParameters()
        if let temp = request.temperature { params.temperature = Float(temp) }
        if let topP = request.topP { params.topP = Float(topP) }
        if let maxTokens = request.maxTokens { params.maxTokens = maxTokens }
        return params
    }

    /// Map our messages to MLX `Chat.Message`s so the model's own chat template
    /// (system/user/assistant/tool roles) is applied.
    private static func chatMessages(_ messages: [LLMMessage]) -> [Chat.Message] {
        messages.map { message in
            switch message.role {
            case .system:    return .system(message.content)
            case .user:      return .user(message.content)
            case .assistant: return .assistant(message.content)
            case .tool:      return .tool(message.content)
            }
        }
    }

    /// Convert our tool definitions to the chat-template tool schema
    /// (`ToolSpec` == `[String: Any]`). Returns nil when there are no tools.
    private static func toolSpecs(_ tools: [LLMToolDefinition]) -> [[String: Any]]? {
        guard !tools.isEmpty else { return nil }
        return tools.map { def in
            [
                "type": "function",
                "function": [
                    "name": def.name,
                    "description": def.description,
                    "parameters": def.parameters,
                ],
            ]
        }
    }

    private static func toLLMToolCall(_ call: ToolCall) -> LLMToolCall {
        let data = (try? JSONEncoder().encode(call.function.arguments)) ?? Data("{}".utf8)
        let json = String(data: data, encoding: .utf8) ?? "{}"
        return LLMToolCall(name: call.function.name, arguments: json)
    }
}
