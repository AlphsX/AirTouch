/*
 * AirMouseApp - Native macOS Menu Bar Controller
 * ================================================
 *
 * This is the main entry point for the AirMouse menu bar application.
 * It provides a minimal, Mac-native UI to control the Python hand-tracking engine.
 *
 * Architecture:
 *   Swift App (Controller) ←→ Python Engine (Worker)
 *   - Swift: UI, permissions, process lifecycle
 *   - Python: Computer vision, mouse control
 *
 * Features:
 *   - Menu bar icon with state indication
 *   - Toggle AirMouse on/off
 *   - Accessibility permission handling
 *   - Clean Python process management
 */

import SwiftUI
import AppKit
import ApplicationServices

// MARK: - App Entry Point

@main
struct AirMouseApp: App {
    @StateObject private var appState = AppState()
    
    var body: some Scene {
        // Menu bar only - no dock icon, no main window
        MenuBarExtra {
            MenuBarView()
                .environmentObject(appState)
        } label: {
            MenuBarIcon(isActive: appState.isRunning, hasError: appState.hasError)
        }
        .menuBarExtraStyle(.menu)
        
        // Onboarding window (shown on first run)
        Window("Welcome to AirMouse", id: "onboarding") {
            OnboardingView(isPresented: $appState.showOnboarding, appState: appState)
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultPosition(.center)
    }
}

// MARK: - Menu Bar Icon

/// Custom menu bar icon that reflects the app state
struct MenuBarIcon: View {
    let isActive: Bool
    let hasError: Bool
    
    var body: some View {
        Image(systemName: iconName)
            .symbolRenderingMode(.hierarchical)
    }
    
    private var iconName: String {
        if hasError {
            return "hand.raised.slash"
        } else if isActive {
            return "hand.point.up.fill"
        } else {
            return "hand.point.up"
        }
    }
}

// MARK: - Menu Bar View

/// The dropdown menu content
struct MenuBarView: View {
    @EnvironmentObject var appState: AppState
    
    var body: some View {
        // Toggle control
        Toggle("Enable AirMouse", isOn: $appState.isEnabled)
            .toggleStyle(.switch)
            .disabled(!appState.hasAccessibilityPermission)
        
        Divider()
        
        // Status section
        statusSection
        
        Divider()
        
        // Permission warning if needed
        if !appState.hasAccessibilityPermission {
            permissionSection
            Divider()
        }
        
        // Quit
        Button("Quit AirMouse") {
            appState.quit()
        }
        .keyboardShortcut("q")
    }
    
    private var statusSection: some View {
        Group {
            if appState.hasError {
                Label("Error: \(appState.errorMessage)", systemImage: "exclamationmark.triangle")
                    .foregroundColor(.red)
            } else if appState.isRunning {
                Label("Running", systemImage: "circle.fill")
                    .foregroundColor(.green)
            } else {
                Label("Stopped", systemImage: "circle")
                    .foregroundColor(.secondary)
            }
        }
    }
    
    private var permissionSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Clear, calm explanation
            Text("Permission Needed")
                .font(.caption)
                .fontWeight(.medium)
                .foregroundColor(.orange)
            
            Text("AirMouse needs permission to move the cursor on your behalf. This is a macOS security feature.")
                .font(.caption2)
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            
            // Action buttons
            HStack(spacing: 8) {
                Button("Open Settings") {
                    appState.openAccessibilitySettings()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                
                Button("Recheck") {
                    appState.checkAccessibilityPermission()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            .padding(.top, 4)
        }
        .padding(.vertical, 4)
    }
}

// MARK: - App State

/// Central state manager for the application
@MainActor
class AppState: ObservableObject {
    // MARK: Published Properties
    
    @Published var isEnabled: Bool = false {
        didSet {
            if isEnabled != oldValue {
                handleToggle()
            }
        }
    }
    
    @Published private(set) var isRunning: Bool = false
    @Published private(set) var hasError: Bool = false
    @Published private(set) var errorMessage: String = ""
    @Published private(set) var hasAccessibilityPermission: Bool = false
    
    /// Controls whether the onboarding window is shown
    @Published var showOnboarding: Bool = false {
        didSet {
            if !showOnboarding {
                // Close the onboarding window when dismissed
                NSApplication.shared.windows
                    .first { $0.title == "Welcome to AirMouse" }?
                    .close()
            }
        }
    }
    
    // MARK: Private Properties
    
    private var pythonProcess: Process?
    private var outputPipe: Pipe?
    private let enginePath: String
    private static let hasCompletedOnboardingKey = "hasCompletedOnboarding"
    
    // MARK: Initialization
    
    init() {
        // Determine the path to the Python engine
        // In development: relative to the AirTouch directory
        // In production: bundled with the app
        self.enginePath = Self.findEnginePath()
        
        // Check initial permission state
        checkAccessibilityPermission()
        
        // Set up termination handler
        setupTerminationHandler()
        
        // Set up foreground observer to re-check permission when app activates
        // This handles the case where user returns from System Settings
        setupForegroundObserver()
        
        // Check if first run
        checkFirstRun()
    }
    
    // MARK: Public Methods
    
    /// Check if accessibility permission is granted
    /// Also handles permission revocation by stopping the engine
    func checkAccessibilityPermission() {
        let wasGranted = hasAccessibilityPermission
        hasAccessibilityPermission = AXIsProcessTrusted()
        
        if hasAccessibilityPermission {
            clearError()
        } else if wasGranted && isRunning {
            // Permission was revoked while running - stop immediately
            stopEngine()
            isEnabled = false
            setError("Permission was revoked. Please re-enable in System Settings.")
        }
    }
    
    /// Open System Settings to Accessibility pane
    func openAccessibilitySettings() {
        let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        NSWorkspace.shared.open(url)
        
        // Start polling for permission grant
        startPermissionPolling()
    }
    
    /// Quit the application
    func quit() {
        stopEngine()
        NSApplication.shared.terminate(nil)
    }
    
    // MARK: Private Methods - Toggle Handling
    
    private func handleToggle() {
        if isEnabled {
            startEngine()
        } else {
            stopEngine()
        }
    }
    
    // MARK: Private Methods - Engine Management
    
    private func startEngine() {
        // Pre-flight checks
        guard hasAccessibilityPermission else {
            setError("Accessibility permission required")
            isEnabled = false
            return
        }
        
        guard FileManager.default.fileExists(atPath: enginePath) else {
            setError("Engine not found at: \(enginePath)")
            isEnabled = false
            return
        }
        
        // Create process
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = [enginePath, "--headless"]
        process.currentDirectoryURL = URL(fileURLWithPath: enginePath).deletingLastPathComponent()
        
        // Set up output capture
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        
        // Handle output asynchronously
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if let output = String(data: data, encoding: .utf8), !output.isEmpty {
                print("[Engine] \(output)", terminator: "")
            }
        }
        
        // Handle termination
        process.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                self?.handleEngineTermination(exitCode: proc.terminationStatus)
            }
        }
        
        // Launch
        do {
            try process.run()
            pythonProcess = process
            outputPipe = pipe
            isRunning = true
            clearError()
            print("[AirMouse] Engine started with PID: \(process.processIdentifier)")
        } catch {
            setError("Failed to start engine: \(error.localizedDescription)")
            isEnabled = false
        }
    }
    
    private func stopEngine() {
        guard let process = pythonProcess, process.isRunning else {
            isRunning = false
            return
        }
        
        // Send SIGTERM for graceful shutdown
        process.terminate()
        
        // Wait briefly for graceful shutdown
        DispatchQueue.global().asyncAfter(deadline: .now() + 2.0) { [weak self] in
            if process.isRunning {
                // Force kill if still running
                process.interrupt()
            }
            DispatchQueue.main.async {
                self?.pythonProcess = nil
                self?.outputPipe = nil
                self?.isRunning = false
            }
        }
        
        print("[AirMouse] Engine stop requested")
    }
    
    private func handleEngineTermination(exitCode: Int32) {
        pythonProcess = nil
        outputPipe = nil
        isRunning = false
        
        if isEnabled {
            // Unexpected termination while enabled
            if exitCode != 0 {
                setError("Engine crashed (exit code: \(exitCode))")
            }
            isEnabled = false
        }
        
        print("[AirMouse] Engine terminated with exit code: \(exitCode)")
    }
    
    // MARK: Private Methods - Permission Polling
    
    private func startPermissionPolling() {
        // Poll every 2 seconds for permission grant
        Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] timer in
            Task { @MainActor in
                guard let self = self else {
                    timer.invalidate()
                    return
                }
                
                self.checkAccessibilityPermission()
                
                if self.hasAccessibilityPermission {
                    timer.invalidate()
                }
            }
        }
    }
    
    // MARK: Private Methods - Error Handling
    
    private func setError(_ message: String) {
        hasError = true
        errorMessage = message
        print("[AirMouse] Error: \(message)")
    }
    
    private func clearError() {
        hasError = false
        errorMessage = ""
    }
    
    // MARK: Private Methods - Setup
    
    private func setupTerminationHandler() {
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.stopEngine()
            }
        }
    }
    
    /// Re-check permission when app returns to foreground
    /// Handles the case where user grants permission in System Settings
    private func setupForegroundObserver() {
        NotificationCenter.default.addObserver(
            forName: NSApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.checkAccessibilityPermission()
            }
        }
    }
    
    /// Check if this is the first run and show onboarding if needed
    private func checkFirstRun() {
        let hasCompleted = UserDefaults.standard.bool(forKey: Self.hasCompletedOnboardingKey)
        
        if !hasCompleted {
            // Show onboarding after a short delay to let the app fully initialize
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.showOnboarding = true
                
                // Open the onboarding window
                if let window = NSApplication.shared.windows.first(where: { $0.title == "Welcome to AirMouse" }) {
                    window.makeKeyAndOrderFront(nil)
                    NSApplication.shared.activate(ignoringOtherApps: true)
                }
            }
        }
    }
    
    /// Mark onboarding as completed
    func completeOnboarding() {
        UserDefaults.standard.set(true, forKey: Self.hasCompletedOnboardingKey)
        showOnboarding = false
    }
    
    /// Reset onboarding (for testing)
    func resetOnboarding() {
        UserDefaults.standard.removeObject(forKey: Self.hasCompletedOnboardingKey)
    }
    
    // MARK: Private Methods - Path Resolution
    
    private static func findEnginePath() -> String {
        // Check multiple possible locations
        let candidates = [
            // Development: alongside the Swift package
            "../main.py",
            // Development: absolute path
            "/Users/linkalphx/AirTouch/main.py",
            // Bundled in app
            Bundle.main.path(forResource: "main", ofType: "py") ?? "",
        ]
        
        for candidate in candidates {
            let path = (candidate as NSString).expandingTildeInPath
            let absolutePath: String
            
            if path.hasPrefix("/") {
                absolutePath = path
            } else {
                // Resolve relative to current directory
                absolutePath = FileManager.default.currentDirectoryPath + "/" + path
            }
            
            if FileManager.default.fileExists(atPath: absolutePath) {
                return absolutePath
            }
        }
        
        // Default fallback
        return "/Users/linkalphx/AirTouch/main.py"
    }
}

// MARK: - Info.plist Equivalent Settings

/*
 * For a proper Xcode project, add these to Info.plist:
 *
 * <key>LSUIElement</key>
 * <true/>
 *
 * <key>NSAccessibilityUsageDescription</key>
 * <string>AirMouse needs Accessibility access to control the mouse cursor using hand tracking.</string>
 *
 * <key>NSCameraUsageDescription</key>
 * <string>AirMouse uses the camera for hand tracking to control the mouse.</string>
 */
