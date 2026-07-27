import Testing
import Foundation
import LLMProviderKit
@testable import LLMProviderKitMLX

/// Live on-device inference against a small MLX model. Gated on MLX_LIVE_TESTS=1
/// because it downloads model weights (~300MB) on first run and runs real
/// generation on Apple Silicon.
///   MLX_LIVE_TESTS=1 swift test --filter liveMLXGeneratesText
@Test(.enabled(if: ProcessInfo.processInfo.environment["MLX_LIVE_TESTS"] == "1"))
func liveMLXGeneratesText() async throws {
    let provider = MLXProvider(configuration: MLXProvider.mlx(model: "mlx-community/Qwen2.5-0.5B-Instruct-4bit"))
    let request = LLMRequest(
        model: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        messages: [
            LLMMessage(role: .system, content: "You are concise."),
            LLMMessage(role: .user, content: "Reply with exactly the word: pong"),
        ],
        maxTokens: 16
    )

    let response = try await provider.complete(request)
    #expect(!response.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    #expect(response.providerName == "mlx")
}

/// Live: the model emits a tool call when given a tool and asked to use it.
/// Qwen2.5 supports tool-calling via its chat template. Gated on MLX_LIVE_TESTS=1.
///   MLX_LIVE_TESTS=1 swift test --filter liveMLXEmitsToolCall
@Test(.enabled(if: ProcessInfo.processInfo.environment["MLX_LIVE_TESTS"] == "1"))
func liveMLXEmitsToolCall() async throws {
    let modelID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    let provider = MLXProvider(configuration: MLXProvider.mlx(model: modelID))
    let weather = LLMToolDefinition(
        name: "get_weather",
        description: "Get the current weather for a city.",
        parameters: [
            "type": "object",
            "properties": ["city": ["type": "string", "description": "City name"]],
            "required": ["city"],
        ]
    )
    let request = LLMRequest(
        model: modelID,
        messages: [LLMMessage(role: .user, content: "What's the weather in Paris right now? Use the get_weather tool.")],
        tools: [weather]
    )

    let response = try await provider.complete(request)
    #expect(!response.toolCalls.isEmpty, "expected a tool call, got text: \(response.text)")
    #expect(response.toolCalls.first?.name == "get_weather")
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["MLX_LIVE_TESTS"] == "1"))
func liveMLXStreamsTokens() async throws {
    let provider = MLXProvider(configuration: MLXProvider.mlx(model: "mlx-community/Qwen2.5-0.5B-Instruct-4bit"))
    let request = LLMRequest(
        model: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        messages: [LLMMessage(role: .user, content: "Count: one two three")],
        maxTokens: 24
    )

    var text = ""
    for try await chunk in provider.stream(request) {
        if case .text(let t) = chunk { text += t }
    }
    #expect(!text.isEmpty)
}
