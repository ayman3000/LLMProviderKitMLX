# LLMProviderKitMLX

**On-device LLM inference for [LLMProviderKit](https://github.com/ayman3000/LLMProviderKit), powered by Apple's [MLX](https://github.com/ml-explore/mlx-swift).**

`MLXProvider` runs large language models **fully locally on Apple Silicon** — no network, no cloud round-trips — and plugs into the same `LLMProvider` interface as any other provider. Use it anywhere LLMProviderKit is used (including [SwiftAgentKit](https://github.com/ayman3000/SwiftAgentKit) agents) with no other code changes.

This is a **standalone package** on purpose: the MLX dependency graph (`mlx-swift`, `swift-transformers`) is heavy, so it's kept out of the shared `LLMProviderKit` — only apps that want on-device inference pay for it.

## Features

- **Fully on-device** chat + streaming on Apple Silicon via `MLXLLM` / `ChatSession`.
- **Tool-calling** for models whose chat template supports it (e.g. Qwen2.5) — tool schemas are passed through the template and tool calls parsed back out.
- **Model download progress** — `MLXDownloadReporter` broadcasts weight-download progress so your UI can show a bar.
- **Any `mlx-community/…` model** — a curated list is provided; you can pass any Hugging Face MLX repo id.
- Model containers are **cached per id** (loading is expensive; reused across calls).

## Requirements

- macOS 14+ / iOS 16+, Apple Silicon.
- [LLMProviderKit](https://github.com/ayman3000/LLMProviderKit) ≥ `0.1.0-alpha.7` (the release that makes `complete`/`stream` overridable, so an in-process provider dispatches correctly).

## Installation

Swift Package Manager:

```swift
.package(url: "https://github.com/ayman3000/LLMProviderKitMLX.git", from: "0.1.0-alpha.1"),
```

```swift
.product(name: "LLMProviderKitMLX", package: "LLMProviderKitMLX"),
```

## Usage

```swift
import LLMProviderKit
import LLMProviderKitMLX

let provider = MLXProvider(
    configuration: MLXProvider.mlx(model: "mlx-community/Qwen2.5-1.5B-Instruct-4bit")
)

// Non-streaming
let response = try await provider.complete(
    LLMRequest(model: "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
               messages: [LLMMessage(role: .user, content: "Say hello.")])
)
print(response.text)

// Streaming
for try await chunk in provider.stream(request) {
    if case .text(let t) = chunk { print(t, terminator: "") }
}
```

Weights download to the cache on first use. Observe progress:

```swift
MLXDownloadReporter.shared.setHandler { model, fraction in
    // update UI: "\(model) — \(Int(fraction * 100))%"
}
```

### With SwiftAgentKit

`MLXProvider` is an `LLMProvider`, so it drops into an agent unchanged:

```swift
let agent = Agent(config: AgentConfig(
    provider: MLXProvider(configuration: MLXProvider.mlx(model: "mlx-community/Qwen2.5-3B-Instruct-4bit")),
    tools: [...]
))
```

## Notes

- **Running inference needs an app/Metal context.** MLX loads its Metal shader library (`default.metallib`) from the app/framework bundle. Xcode bundles it into your `.app`, so it works there. Plain `swift test` / `swift run` from the CLI **cannot** load the metallib — the included live tests are gated behind `MLX_LIVE_TESTS=1` and are meant to be understood as run-in-app.
- **Tool-calling is model-dependent** — it works for models whose chat template emits tool calls (Qwen2.5, etc.). Non-tool models simply chat.
- First model download is on the order of hundreds of MB to a few GB depending on the model.

## License

MIT.
