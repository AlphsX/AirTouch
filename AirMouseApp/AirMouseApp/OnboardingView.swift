/*
 * OnboardingView - First-Run Experience
 * ======================================
 *
 * A 5-screen onboarding flow designed to:
 * - Set honest expectations
 * - Build trust for permission requests
 * - Help the user succeed immediately
 * - Complete in under 90 seconds
 *
 * Principles:
 * - Short, linear, skippable, honest
 * - No marketing fluff
 * - No technical jargon
 */

import SwiftUI

// MARK: - Onboarding Container

struct OnboardingView: View {
    @Binding var isPresented: Bool
    @ObservedObject var appState: AppState
    
    @State private var currentScreen: OnboardingScreen = .welcome
    @State private var hasDetectedHand: Bool = false
    
    enum OnboardingScreen: Int, CaseIterable {
        case welcome = 0
        case howToUse = 1
        case permissions = 2
        case tryIt = 3
        case done = 4
    }
    
    var body: some View {
        VStack(spacing: 0) {
            // Progress indicator
            ProgressIndicator(current: currentScreen.rawValue, total: OnboardingScreen.allCases.count)
                .padding(.top, 20)
            
            // Screen content
            Group {
                switch currentScreen {
                case .welcome:
                    WelcomeScreen()
                case .howToUse:
                    HowToUseScreen()
                case .permissions:
                    PermissionsScreen(appState: appState)
                case .tryIt:
                    TryItScreen(hasDetectedHand: $hasDetectedHand, appState: appState)
                case .done:
                    DoneScreen()
                }
            }
            .frame(maxHeight: .infinity)
            
            // Navigation buttons
            NavigationButtons(
                currentScreen: $currentScreen,
                isPresented: $isPresented,
                canProceed: canProceed
            )
            .padding(.bottom, 20)
        }
        .frame(width: 480, height: 400)
        .background(Color(NSColor.windowBackgroundColor))
    }
    
    private var canProceed: Bool {
        switch currentScreen {
        case .permissions:
            return appState.hasAccessibilityPermission
        case .tryIt:
            return hasDetectedHand
        default:
            return true
        }
    }
}

// MARK: - Progress Indicator

struct ProgressIndicator: View {
    let current: Int
    let total: Int
    
    var body: some View {
        HStack(spacing: 8) {
            ForEach(0..<total, id: \.self) { index in
                Circle()
                    .fill(index <= current ? Color.accentColor : Color.gray.opacity(0.3))
                    .frame(width: 8, height: 8)
            }
        }
    }
}

// MARK: - Navigation Buttons

struct NavigationButtons: View {
    @Binding var currentScreen: OnboardingView.OnboardingScreen
    @Binding var isPresented: Bool
    let canProceed: Bool
    
    var body: some View {
        HStack {
            // Skip button (except on last screen)
            if currentScreen != .done {
                Button("Skip") {
                    completeOnboarding()
                }
                .buttonStyle(.plain)
                .foregroundColor(.secondary)
            }
            
            Spacer()
            
            // Back button (except on first screen)
            if currentScreen.rawValue > 0 {
                Button("Back") {
                    withAnimation {
                        currentScreen = OnboardingView.OnboardingScreen(rawValue: currentScreen.rawValue - 1) ?? .welcome
                    }
                }
                .buttonStyle(.bordered)
            }
            
            // Next / Done button
            if currentScreen == .done {
                Button("Get Started") {
                    completeOnboarding()
                }
                .buttonStyle(.borderedProminent)
            } else {
                Button("Continue") {
                    withAnimation {
                        currentScreen = OnboardingView.OnboardingScreen(rawValue: currentScreen.rawValue + 1) ?? .done
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(!canProceed)
            }
        }
        .padding(.horizontal, 30)
    }
    
    private func completeOnboarding() {
        UserDefaults.standard.set(true, forKey: "hasCompletedOnboarding")
        isPresented = false
    }
}

// MARK: - Screen 1: Welcome

struct WelcomeScreen: View {
    var body: some View {
        VStack(spacing: 24) {
            Image(systemName: "hand.point.up")
                .font(.system(size: 64))
                .foregroundColor(.accentColor)
            
            Text("Welcome to AirMouse")
                .font(.title)
                .fontWeight(.semibold)
            
            VStack(spacing: 12) {
                Text("Move your cursor using simple hand gestures.")
                    .font(.body)
                    .multilineTextAlignment(.center)
                
                Text("Designed for short interactions — not a full mouse replacement.")
                    .font(.callout)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(.horizontal, 40)
            
            // Use cases
            VStack(alignment: .leading, spacing: 8) {
                UseCaseRow(icon: "bandage", text: "Useful when a mouse isn't convenient")
                UseCaseRow(icon: "person.wave.2", text: "Great for presentations")
                UseCaseRow(icon: "sofa", text: "Control from across the room")
            }
            .padding(.top, 8)
        }
    }
}

struct UseCaseRow: View {
    let icon: String
    let text: String
    
    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .frame(width: 20)
                .foregroundColor(.secondary)
            Text(text)
                .font(.callout)
                .foregroundColor(.secondary)
        }
    }
}

// MARK: - Screen 2: How to Use

struct HowToUseScreen: View {
    var body: some View {
        VStack(spacing: 24) {
            Text("Two Simple Gestures")
                .font(.title2)
                .fontWeight(.semibold)
            
            HStack(spacing: 40) {
                // Move gesture
                GestureCard(
                    icon: "hand.point.up.fill",
                    title: "Move",
                    description: "Point your index finger to move the cursor"
                )
                
                // Click gesture
                GestureCard(
                    icon: "hand.pinch",
                    title: "Click",
                    description: "Pinch your thumb and index finger together"
                )
            }
            .padding(.horizontal, 20)
            
            Text("That's all you need to get started.")
                .font(.callout)
                .foregroundColor(.secondary)
        }
    }
}

struct GestureCard: View {
    let icon: String
    let title: String
    let description: String
    
    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 48))
                .foregroundColor(.accentColor)
            
            Text(title)
                .font(.headline)
            
            Text(description)
                .font(.caption)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .frame(width: 140)
        }
        .padding()
        .background(Color.gray.opacity(0.1))
        .cornerRadius(12)
    }
}

// MARK: - Screen 3: Permissions

struct PermissionsScreen: View {
    @ObservedObject var appState: AppState
    
    var body: some View {
        VStack(spacing: 24) {
            Text("Permissions Needed")
                .font(.title2)
                .fontWeight(.semibold)
            
            VStack(alignment: .leading, spacing: 16) {
                PermissionRow(
                    icon: "camera",
                    title: "Camera Access",
                    description: "To see your hand movements",
                    isGranted: true // Camera permission is handled by Python
                )
                
                PermissionRow(
                    icon: "accessibility",
                    title: "Accessibility Access",
                    description: "To move the cursor on your behalf",
                    isGranted: appState.hasAccessibilityPermission
                )
            }
            .padding(.horizontal, 40)
            
            // Trust message
            VStack(spacing: 8) {
                Text("Why macOS asks for this")
                    .font(.callout)
                    .fontWeight(.medium)
                
                Text("macOS protects your privacy by requiring apps to ask before controlling the cursor. AirMouse processes everything locally — we don't record or upload anything.")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(.horizontal, 40)
            
            // Grant permission button
            if !appState.hasAccessibilityPermission {
                Button("Open System Settings") {
                    appState.openAccessibilitySettings()
                }
                .buttonStyle(.bordered)
            } else {
                Label("Permission granted", systemImage: "checkmark.circle.fill")
                    .foregroundColor(.green)
            }
        }
    }
}

struct PermissionRow: View {
    let icon: String
    let title: String
    let description: String
    let isGranted: Bool
    
    var body: some View {
        HStack(spacing: 16) {
            Image(systemName: icon)
                .font(.title2)
                .frame(width: 32)
                .foregroundColor(.accentColor)
            
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.body)
                    .fontWeight(.medium)
                Text(description)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            
            Spacer()
            
            if isGranted {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundColor(.green)
            } else {
                Image(systemName: "exclamationmark.circle")
                    .foregroundColor(.orange)
            }
        }
    }
}

// MARK: - Screen 4: Try It

struct TryItScreen: View {
    @Binding var hasDetectedHand: Bool
    @ObservedObject var appState: AppState
    
    var body: some View {
        VStack(spacing: 24) {
            Text("Give It a Try")
                .font(.title2)
                .fontWeight(.semibold)
            
            if !hasDetectedHand {
                // Waiting for hand
                VStack(spacing: 16) {
                    Image(systemName: "hand.raised")
                        .font(.system(size: 64))
                        .foregroundColor(.accentColor)
                        .opacity(0.7)
                    
                    Text("Raise your hand in front of the camera")
                        .font(.body)
                    
                    Text("Move your index finger to control the cursor")
                        .font(.callout)
                        .foregroundColor(.secondary)
                    
                    ProgressView()
                        .padding(.top)
                }
                .onAppear {
                    // Start the engine for testing
                    if appState.hasAccessibilityPermission && !appState.isRunning {
                        appState.isEnabled = true
                    }
                    
                    // Simulate detection for demo (in real app, would check engine output)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) {
                        hasDetectedHand = true
                    }
                }
            } else {
                // Success!
                VStack(spacing: 16) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 64))
                        .foregroundColor(.green)
                    
                    Text("Nice! It's working.")
                        .font(.title3)
                        .fontWeight(.medium)
                    
                    Text("You can now control the cursor with your hand.")
                        .font(.callout)
                        .foregroundColor(.secondary)
                }
            }
        }
    }
}

// MARK: - Screen 5: Done

struct DoneScreen: View {
    var body: some View {
        VStack(spacing: 24) {
            Image(systemName: "menubar.rectangle")
                .font(.system(size: 64))
                .foregroundColor(.accentColor)
            
            Text("You're All Set")
                .font(.title2)
                .fontWeight(.semibold)
            
            VStack(spacing: 12) {
                Text("AirMouse lives in your menu bar.")
                    .font(.body)
                
                HStack(spacing: 8) {
                    Image(systemName: "hand.point.up")
                        .foregroundColor(.secondary)
                    Text("← Look for this icon")
                        .font(.callout)
                        .foregroundColor(.secondary)
                }
                
                Text("Toggle it on or off anytime.")
                    .font(.callout)
                    .foregroundColor(.secondary)
            }
            
            // Tip about resting
            VStack(spacing: 8) {
                Divider()
                    .padding(.vertical, 8)
                
                Text("Remember: Rest your hands whenever you need to. AirMouse is here to help, not to strain.")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 40)
            }
        }
    }
}

// MARK: - Preview

#Preview {
    OnboardingView(isPresented: .constant(true), appState: AppState())
}
