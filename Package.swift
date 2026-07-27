// swift-tools-version: 6.0
import PackageDescription

// A standalone product so only apps that want on-device inference pull in the
// heavy MLX dependency graph (mlx-swift, swift-transformers). Kept out of the
// shared LLMProviderKit so its consumers (SwiftAgentKit, the demo) aren't taxed.
let package = Package(
    name: "LLMProviderKitMLX",
    platforms: [.macOS(.v14), .iOS(.v16)],
    products: [
        .library(name: "LLMProviderKitMLX", targets: ["LLMProviderKitMLX"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ayman3000/LLMProviderKit.git", from: "0.1.0-alpha.7"),
        .package(url: "https://github.com/ml-explore/mlx-swift-examples.git", from: "2.29.1"),
    ],
    targets: [
        .target(
            name: "LLMProviderKitMLX",
            dependencies: [
                .product(name: "LLMProviderKit", package: "LLMProviderKit"),
                .product(name: "MLXLLM", package: "mlx-swift-examples"),
                .product(name: "MLXLMCommon", package: "mlx-swift-examples"),
            ]
        ),
        .testTarget(
            name: "LLMProviderKitMLXTests",
            dependencies: [
                "LLMProviderKitMLX",
                .product(name: "LLMProviderKit", package: "LLMProviderKit"),
            ]
        ),
    ]
)
