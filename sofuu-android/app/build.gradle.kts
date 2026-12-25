import java.util.Properties
import org.gradle.api.tasks.Copy

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

// Compile the canonical ES 3.0 UI shader from the UI repository, never a
// stale in-app copy. `deps/sofuu-ui` is the post-split submodule path;
// `crates/sofuu-ui` is the pre-split in-tree path; `sofuu-ui` is the
// current in-tree checkout. Generating the asset at build time keeps the
// APK in lock-step with the Rust GLES renderer.
val uiShaderSource = sequenceOf(
    rootProject.file("../deps/sofuu-ui/shaders/glsl/ui_shaders_es3.glsl"),
    rootProject.file("../crates/sofuu-ui/shaders/glsl/ui_shaders_es3.glsl"),
    rootProject.file("../sofuu-ui/shaders/glsl/ui_shaders_es3.glsl"),
).firstOrNull { it.exists() }
    ?: error("ui_shaders_es3.glsl not found (expected deps/sofuu-ui, crates/sofuu-ui or sofuu-ui)")
val uiShaderAssets = layout.buildDirectory.dir("generated/uiAssets")
val syncUiShader = tasks.register<Copy>("syncUiShader") {
    from(uiShaderSource)
    into(uiShaderAssets)
}
tasks.named("preBuild").configure { dependsOn(syncUiShader) }

// Release signing. Optional on purpose: keystore.properties is not checked
// in, so a fresh clone still configures and still runs `assembleDebug`.
// When the file is absent, assembleRelease still works but is UNSIGNED —
// which is exactly what you want for a local install or an emulator
// smoke test, and loud enough that nobody ships it by accident.
val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
    if (keystorePropsFile.exists()) {
        keystorePropsFile.inputStream().use { load(it) }
    }
}
val hasSigning = keystoreProps.getProperty("storeFile") != null

android {
    namespace = "com.sofuu"
    compileSdk = 35
    ndkVersion = "27.0.12077973"

    defaultConfig {
        applicationId = "com.sofuu"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        externalNativeBuild {
            cmake {
                cFlags += "-O2"
            }
        }
        ndk {
            // arm64 + x86_64 (emulator); armv7 is 32-bit legacy Android.
            abiFilters += "arm64-v8a"
            abiFilters += "x86_64"
        }
    }

    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a", "x86_64")
            isUniversalApk = true
        }
    }

    signingConfigs {
        if (hasSigning) {
            create("release") {
                storeFile = rootProject.file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = if (hasSigning) {
                signingConfigs.getByName("release")
            } else {
                // No keystore.properties: fall back to the debug key so
                // `assembleRelease` is locally INSTALLABLE — that matters
                // now that release (R8/optimized) is the honest way to feel
                // the app's real smoothness, debug Compose being far
                // jankier than the shipping artifact. Still warn: this is
                // test signing, not shipping.
                logger.warn("keystore.properties not found — signing the release APK with the DEBUG key (test builds only)")
                signingConfigs.getByName("debug")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    sourceSets.getByName("main").assets.srcDir(uiShaderAssets)

    packaging {
        jniLibs.useLegacyPackaging = false
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)
    implementation(libs.androidx.security.crypto)
    debugImplementation(libs.androidx.ui.tooling)
    testImplementation(libs.junit)
    // The Android mockable jar's org.json throws on every call; give unit
    // tests the real implementation so host payloads parse for real.
    testImplementation(libs.json)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation("androidx.test:core:1.6.1")
}
