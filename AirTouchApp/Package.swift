// swift-tools-version: 5.9
// AirTouch Menu Bar App Package

import PackageDescription

let package = Package(
    name: "AirTouchApp",
    platforms: [
        .macOS(.v14), // macOS 14 Sonoma for latest SwiftUI features
    ],
    products: [
        .executable(name: "AirTouchApp", targets: ["AirTouchApp"]),
    ],
    targets: [
        .executableTarget(
            name: "AirTouchApp",
            path: "AirTouchApp"
        ),
    ]
)
