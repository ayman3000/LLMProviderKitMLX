import Foundation
import LLMProviderKit
import MLXLLM
import MLXLMCommon

/// On-device LLM provider backed by Apple's MLX (`mlx-swift`). Runs fully local
/// on Apple Silicon — no network, no cloud. Plugs into the same `Agent`/UI as any
/// other provider by overriding `complete`/`stream` (see LLMProviderKit ≥ 0.1.0-alpha.7).
///
/// Models are Hugging Face MLX repos (e.g. `mlx-community/Qwen2.5-1.5B-Instruct-4bit`);
/// weights download to the cache on first use. Tool-calling is not bridged in this
/// version — MLX models are chat-only here.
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
        // The session (non-Sendable) is created and consumed entirely on the actor.
        let plan = try Self.plan(request, defaultModel: configuration.defaultModel)
        let container = try await container(for: plan.modelID)
        let session = ChatSession(container, instructions: plan.system, generateParameters: plan.params)
        let text = try await session.respond(to: plan.prompt)
        return LLMResponse(text: text, finishReason: .stop, request: request, providerName: Self.name)
    }

    public nonisolated func stream(_ request: LLMRequest) -> AsyncThrowingStream<LLMStreamChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    // Build the token stream on the actor; only the (Sendable) stream escapes.
                    let tokens = try await self.tokenStream(for: request)
                    for try await token in tokens {
                        continuation.yield(.text(token))
                    }
                    continuation.yield(.finish(reason: .stop, usage: nil))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Actor-isolated: creates the session and returns its (Sendable) token stream.
    private func tokenStream(for request: LLMRequest) async throws -> AsyncThrowingStream<String, Error> {
        let plan = try Self.plan(request, defaultModel: configuration.defaultModel)
        let container = try await container(for: plan.modelID)
        let session = ChatSession(container, instructions: plan.system, generateParameters: plan.params)
        return session.streamResponse(to: plan.prompt)
    }

    /// A small curated set of solid on-device models for a picker. Users can also
    /// type any `mlx-community/...` id directly.
    public nonisolated func availableModels() async throws -> [LLMModelInfo] {
        Self.curatedModels
    }

    public static let curatedModels: [LLMModelInfo] = [
        model("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5 1.5B Instruct (4-bit)", "Small, fast, general chat."),
        model("mlx-community/Qwen2.5-3B-Instruct-4bit", "Qwen2.5 3B Instruct (4-bit)", "Balanced quality/speed."),
        model("mlx-community/Llama-3.2-3B-Instruct-4bit", "Llama 3.2 3B Instruct (4-bit)", "Meta Llama, 4-bit."),
        model("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "Llama 3.1 8B Instruct (4-bit)", "Higher quality, more memory."),
    ]

    private static func model(_ id: String, _ name: String, _ notes: String) -> LLMModelInfo {
        LLMModelInfo(
            id: id, providerName: MLXProvider.name, displayName: name,
            capabilities: [.chat, .textGeneration, .streaming],
            categories: [.text], notes: notes
        )
    }

    // MARK: - Private

    /// Everything needed to run a request, all Sendable (no `ChatSession`).
    private struct Plan: Sendable {
        let modelID: String
        let system: String?
        let params: GenerateParameters
        let prompt: String
    }

    private static func plan(_ request: LLMRequest, defaultModel: String?) throws -> Plan {
        let modelID = request.model.isEmpty ? (defaultModel ?? "") : request.model
        guard !modelID.isEmpty else {
            throw LLMError.invalidRequest("MLXProvider: no model id (set defaultModel or request.model).")
        }
        var params = GenerateParameters()
        if let temp = request.temperature { params.temperature = Float(temp) }
        if let topP = request.topP { params.topP = Float(topP) }
        if let maxTokens = request.maxTokens { params.maxTokens = maxTokens }
        return Plan(
            modelID: modelID,
            system: request.messages.first { $0.role == .system }?.content,
            params: params,
            prompt: flatten(request.messages)
        )
    }

    private func container(for modelID: String) async throws -> ModelContainer {
        if let existing = containers[modelID] { return existing }
        let container = try await LLMModelFactory.shared.loadContainer(
            configuration: ModelConfiguration(id: modelID)
        ) { _ in }
        containers[modelID] = container
        return container
    }

    /// Flatten the non-system conversation into a single prompt. `ChatSession`
    /// manages its own turn state per call and applies `instructions` (system)
    /// via the model's chat template, so we fold prior turns into one user prompt.
    private static func flatten(_ messages: [LLMMessage]) -> String {
        let turns = messages.filter { $0.role != .system }
        guard turns.count > 1 else { return turns.last?.content ?? "" }
        return turns.map { message in
            switch message.role {
            case .user:      return "User: \(message.content)"
            case .assistant: return "Assistant: \(message.content)"
            default:         return message.content
            }
        }.joined(separator: "\n\n")
    }
}
