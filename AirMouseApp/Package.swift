// swift-tools-version: 5.9
// AirMouse Menu Bar App Package

import PackageDescription

let package = Package(
    name: "AirMouseApp",
    platforms: [
        .macOS(.v14)  // macOS 14 Sonoma for latest SwiftUI features
    ],
    products: [
        .executable(name: "AirMouseApp", targets: ["AirMouseApp"])
    ],
    targets: [
        .executableTarget(
            name: "AirMouseApp",
            path: "AirMouseApp"
        )
    ]
)
