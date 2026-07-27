import Foundation

/// Broadcasts MLX model-download progress so an app can show a progress bar.
/// `MLXProvider` reports into `shared` while `loadContainer` downloads weights
/// on first use; the app installs a handler to drive its UI.
///
/// `fraction` is 0…1 (from `Progress.fractionCompleted`); 1.0 means the download
/// finished (the model then loads into memory before generation begins).
public final class MLXDownloadReporter: @unchecked Sendable {

    public static let shared = MLXDownloadReporter()

    private let lock = NSLock()
    private var handler: (@Sendable (_ model: String, _ fraction: Double) -> Void)?

    private init() {}

    /// Install (or clear) the progress handler. The app typically hops to the
    /// main actor inside it to update UI state.
    public func setHandler(_ handler: (@Sendable (_ model: String, _ fraction: Double) -> Void)?) {
        lock.lock(); defer { lock.unlock() }
        self.handler = handler
    }

    func report(model: String, fraction: Double) {
        lock.lock(); let handler = self.handler; lock.unlock()
        handler?(model, fraction)
    }
}
