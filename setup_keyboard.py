import inspect
import json
import os
import struct
import sys
import numpy as np


def write_file(path: str, content: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.lstrip("\n"))


def export_myanmar_asr():
    print(">>> Downloading freococo/myanmar_asr from Hugging Face...")
    import torch
    import torch.nn as nn
    import librosa
    from huggingface_hub import snapshot_download

    hf_dir = os.path.abspath("hf_myanmar_asr")
    snapshot_download(repo_id="freococo/myanmar_asr", local_dir=hf_dir)
    if hf_dir not in sys.path:
        sys.path.insert(0, hf_dir)

    assets_dir = os.path.join("app", "src", "main", "assets", "asr")
    os.makedirs(assets_dir, exist_ok=True)

    # 1. Load vocab.json
    with open(os.path.join(hf_dir, "vocab.json"), "r", encoding="utf-8") as f:
        raw_vocab = json.load(f)

    if isinstance(raw_vocab, list):
        vocab_list = [str(x) for x in raw_vocab]
    elif isinstance(raw_vocab, dict):
        # Detect whether token->id or id->token
        first_v = next(iter(raw_vocab.values()))
        if isinstance(first_v, int):
            max_id = max(raw_vocab.values())
            vocab_list = [""] * (max_id + 1)
            for tok, idx in raw_vocab.items():
                vocab_list[int(idx)] = str(tok)
        else:
            max_id = max(int(k) for k in raw_vocab.keys())
            vocab_list = [""] * (max_id + 1)
            for idx, tok in raw_vocab.items():
                vocab_list[int(idx)] = str(tok)
    else:
        raise ValueError("Unsupported vocab.json format")

    vocab_size = len(vocab_list)
    blank_id = 0
    for i, t in enumerate(vocab_list):
        if t.lower() in ("<blank>", "<blk>", "blank", "<pad>", ""):
            blank_id = i
            break

    # 2. Load cmvn.json
    with open(os.path.join(hf_dir, "cmvn.json"), "r", encoding="utf-8") as f:
        cmvn = json.load(f)

    mean = cmvn.get("mean") or cmvn.get("means") or [0.0] * 80
    if "std" in cmvn:
        std = cmvn["std"]
    elif "inv_std" in cmvn:
        std = [1.0 / max(float(v), 1e-8) for v in cmvn["inv_std"]]
    elif "var" in cmvn:
        std = [float(np.sqrt(max(float(v), 1e-8))) for v in cmvn["var"]]
    else:
        std = [1.0] * len(mean)
    mean = [float(x) for x in mean]
    std = [float(x) if abs(float(x)) > 1e-8 else 1.0 for x in std]

    # 3. Load preprocessor_config.json
    prep_path = os.path.join(hf_dir, "preprocessor_config.json")
    prep = {}
    if os.path.exists(prep_path):
        with open(prep_path, "r", encoding="utf-8") as f:
            prep = json.load(f)

        def get_num(d, keys, default, cast):
        for k in keys:
            val = d.get(k)
            if val is not None:
                return cast(val)
        return cast(default)

    sample_rate = get_num(prep, ("sampling_rate", "sample_rate"), 16000, int)
    n_mels = get_num(prep, ("n_mels", "feature_size"), len(mean), int)
    n_fft = get_num(prep, ("n_fft",), 400, int)
    win_length = get_num(prep, ("win_length",), n_fft, int)
    hop_length = get_num(prep, ("hop_length",), 160, int)
    fmin = get_num(prep, ("fmin", "f_min"), 0.0, float)
    fmax = get_num(prep, ("fmax", "f_max"), sample_rate / 2.0, float)

    # Inspect transcribe.py for log10 / htk hints
    transcribe_src = ""
    transcribe_path = os.path.join(hf_dir, "transcribe.py")
    if os.path.exists(transcribe_path):
        with open(transcribe_path, "r", encoding="utf-8") as f:
            transcribe_src = f.read()

    use_htk = "htk=True" in transcribe_src or "kaldi" in transcribe_src.lower()
    use_log10 = "log10" in transcribe_src

    # Compute next power of 2 for fast Radix-2 FFT on Android
    fft_size = 1
    while fft_size < n_fft:
        fft_size *= 2

    mel_fb = librosa.filters.mel(
        sr=sample_rate,
        n_fft=fft_size,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=use_htk,
    ).astype(np.float32)

    with open(os.path.join(assets_dir, "mel_fb.bin"), "wb") as f:
        f.write(mel_fb.tobytes())

    asr_config = {
        "vocab": vocab_list,
        "blank_id": blank_id,
        "mean": mean,
        "std": std,
        "sample_rate": sample_rate,
        "n_mels": n_mels,
        "n_fft": fft_size,
        "win_length": win_length,
        "hop_length": hop_length,
        "use_log10": use_log10,
    }
    with open(os.path.join(assets_dir, "asr_config.json"), "w", encoding="utf-8") as f:
        json.dump(asr_config, f, ensure_ascii=False)

    # 4. Instantiate PyTorch model via transcribe.py
    print(">>> Loading PyTorch Conformer model...")
    import transcribe

    asr_obj = transcribe.BurmeseASR(device="cpu")
    pt_model = None
    for attr in ("model", "net", "asr_model"):
        cand = getattr(asr_obj, attr, None)
        if isinstance(cand, nn.Module):
            pt_model = cand
            break
    if pt_model is None:
        for v in asr_obj.__dict__.values():
            if isinstance(v, nn.Module):
                pt_model = v
                break
    if pt_model is None:
        raise RuntimeError("Could not locate nn.Module inside BurmeseASR")

    pt_model.eval()
    pt_model.cpu()

    def find_ctc_logits(out):
        if isinstance(out, torch.Tensor):
            if out.dim() == 3 and out.shape[-1] == vocab_size:
                return out
            return None
        if isinstance(out, dict):
            for k in ("ctc_logits", "logits", "log_probs", "ctc_out", "out"):
                if k in out and isinstance(out[k], torch.Tensor) and out[k].shape[-1] == vocab_size:
                    return out[k]
            for v in out.values():
                found = find_ctc_logits(v)
                if found is not None:
                    return found
        if isinstance(out, (tuple, list)):
            for item in out:
                found = find_ctc_logits(item)
                if found is not None:
                    return found
        return None

    # Locate CTC head module if encoder is exposed
    ctc_mod = None
    for name in ("ctc_head", "ctc_proj", "ctc_out", "ctc_linear", "ctc_fc", "ctc", "fc"):
        m = getattr(pt_model, name, None)
        if isinstance(m, nn.Module):
            ctc_mod = m
            break

    dummy_x = torch.randn(1, 100, n_mels)
    dummy_lens = torch.tensor([100], dtype=torch.long)

    mode_chosen = None
    with torch.no_grad():
        # Strategy A: encoder + ctc head
        if hasattr(pt_model, "encoder") and ctc_mod is not None:
            for call_style in ("enc_len", "enc_only"):
                try:
                    enc = pt_model.encoder(dummy_x, dummy_lens) if call_style == "enc_len" else pt_model.encoder(dummy_x)
                    enc_t = enc[0] if isinstance(enc, (tuple, list)) else enc
                    logits = ctc_mod(enc_t)
                    if find_ctc_logits(logits) is not None:
                        mode_chosen = call_style
                        break
                except Exception:
                    pass

        # Strategy B: full model forward
        if mode_chosen is None:
            for call_style in ("full_len", "full_only"):
                try:
                    out = pt_model(dummy_x, dummy_lens) if call_style == "full_len" else pt_model(dummy_x)
                    if find_ctc_logits(out) is not None:
                        mode_chosen = call_style
                        break
                except Exception:
                    pass

    if mode_chosen is None:
        raise RuntimeError("Failed to find matching CTC forward signature for freococo/myanmar_asr")

    print(f">>> Selected ONNX export strategy: {mode_chosen}")

    class CtcExportWrapper(nn.Module):
        def __init__(self, m, ctc, strategy):
            super().__init__()
            self.m = m
            self.ctc = ctc
            self.strategy = strategy

        def forward(self, x):
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long, device=x.device)
            if self.strategy == "enc_len":
                enc = self.m.encoder(x, lengths)
                enc_t = enc[0] if isinstance(enc, (tuple, list)) else enc
                return self.ctc(enc_t)
            elif self.strategy == "enc_only":
                enc = self.m.encoder(x)
                enc_t = enc[0] if isinstance(enc, (tuple, list)) else enc
                return self.ctc(enc_t)
            elif self.strategy == "full_len":
                out = self.m(x, lengths)
                return find_ctc_logits(out)
            else:
                out = self.m(x)
                return find_ctc_logits(out)

    wrapper = CtcExportWrapper(pt_model, ctc_mod, mode_chosen).eval()
    fp32_onnx = os.path.join(assets_dir, "myanmar_asr_fp32.onnx")
    final_onnx = os.path.join(assets_dir, "myanmar_asr.onnx")

    print(">>> Exporting ONNX (opset 17)...")
    torch.onnx.export(
        wrapper,
        (dummy_x,),
        fp32_onnx,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {1: "time"}, "logits": {1: "out_time"}},
        opset_version=17,
        do_constant_folding=True,
    )

    # Quantize to INT8 and verify with ONNX Runtime; fallback to FP32 if needed
    import onnxruntime as ort
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        print(">>> Quantizing ONNX to INT8...")
        quantize_dynamic(fp32_onnx, final_onnx, weight_type=QuantType.QUInt8)
        sess = ort.InferenceSession(final_onnx, providers=["CPUExecutionProvider"])
        test_out = sess.run(None, {"features": dummy_x.numpy()})[0]
        assert test_out.shape[-1] == vocab_size
        os.remove(fp32_onnx)
        print(f">>> INT8 ONNX verified! Output shape: {test_out.shape}, Size: {os.path.getsize(final_onnx)//1024//1024} MB")
    except Exception as e:
        print(f">>> INT8 quantization skipped ({e}), using FP32 ONNX.")
        os.replace(fp32_onnx, final_onnx)
        sess = ort.InferenceSession(final_onnx, providers=["CPUExecutionProvider"])
        test_out = sess.run(None, {"features": dummy_x.numpy()})[0]
        print(f">>> FP32 ONNX verified! Output shape: {test_out.shape}")


# ==============================================================================
# ANDROID PROJECT FILES
# ==============================================================================

FILES = {
    "gradle.properties": r'''
org.gradle.jvmargs=-Xmx4g -Dfile.encoding=UTF-8
android.useAndroidX=true
kotlin.code.style=official
android.nonTransitiveRClass=true
''',

    "settings.gradle.kts": r'''
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "MyanglishBoard"
include(":app")
''',

    "build.gradle.kts": r'''
plugins {
    id("com.android.application") version "8.5.2" apply false
    id("org.jetbrains.kotlin.android") version "1.9.24" apply false
}
''',

    "app/build.gradle.kts": r'''
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.myanglish.board"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.myanglish.board"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    androidResources {
        noCompress += listOf("onnx", "bin")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")
}
''',

    "app/src/main/AndroidManifest.xml": r'''
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">

    <uses-permission android:name="android.permission.RECORD_AUDIO" />
    <uses-permission android:name="android.permission.VIBRATE" />

    <application
        android:allowBackup="true"
        android:label="MyanglishBoard"
        android:supportsRtl="false"
        android:theme="@style/Theme.MyanglishBoard">

        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:windowSoftInputMode="adjustResize">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>

        <service
            android:name=".MyanglishImeService"
            android:exported="true"
            android:label="MyanglishBoard"
            android:permission="android.permission.BIND_INPUT_METHOD">
            <intent-filter>
                <action android:name="android.view.InputMethod" />
            </intent-filter>
            <meta-data
                android:name="android.view.im"
                android:resource="@xml/method" />
        </service>

    </application>
</manifest>
''',

    "app/src/main/res/xml/method.xml": r'''
<?xml version="1.0" encoding="utf-8"?>
<input-method xmlns:android="http://schemas.android.com/apk/res/android"
    android:settingsActivity="com.myanglish.board.MainActivity" />
''',

    "app/src/main/res/values/themes.xml": r'''
<?xml version="1.0" encoding="utf-8"?>
<resources>
    <style name="Theme.MyanglishBoard" parent="Theme.Material3.DayNight.NoActionBar">
        <item name="colorPrimary">#3B82F6</item>
    </style>
</resources>
''',

    "app/src/main/java/com/myanglish/board/KeyboardModels.kt": r'''
package com.myanglish.board

enum class KeyboardMode(val shortLabel: String) {
    MYAN("Myan"),
    MM("မြန်မာ"),
    EN("EN")
}

enum class ActivePanel {
    KEYS,
    CLIPBOARD,
    EMOJI,
    VOICE
}

data class KeySpec(
    val label: String,
    val output: String = label,
    val shiftLabel: String = label.uppercase(),
    val shiftOutput: String = output.uppercase(),
    val weight: Float = 1f,
    val code: Int = 0
)

object KeyCodes {
    const val SHIFT = -1
    const val DELETE = -2
    const val SYMBOLS = -3
    const val MODE = -4
    const val SPACE = -5
    const val ENTER = -6
    const val EMOJI = -7
}
''',

    "app/src/main/java/com/myanglish/board/KeyboardLayouts.kt": r'''
package com.myanglish.board

object KeyboardLayouts {

    val numberRow = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0").map { KeySpec(it) }

    val qwertyRows = listOf(
        listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p").map { KeySpec(it) },
        listOf("a", "s", "d", "f", "g", "h", "j", "k", "l").map { KeySpec(it) },
        buildList {
            add(KeySpec("⇧", "", "⇪", "", 1.45f, KeyCodes.SHIFT))
            listOf("z", "x", "c", "v", "b", "n", "m").forEach { add(KeySpec(it)) }
            add(KeySpec("⌫", "", "⌫", "", 1.45f, KeyCodes.DELETE))
        },
        listOf(
            KeySpec("?123", "", "ABC", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec(",", ",", ",", ",", 0.9f),
            KeySpec("Space", " ", "Space", " ", 4.1f, KeyCodes.SPACE),
            KeySpec(".", ".", ".", ".", 0.9f),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    // Standard Myanmar Unicode Layout (Gboard / Bagan style)
    val myanmarRows = listOf(
        listOf(
            KeySpec("ဆ", "ဆ", "ဈ", "ဈ"),
            KeySpec("တ", "တ", "ဝ", "ဝ"),
            KeySpec("န", "န", "ဣ", "ဣ"),
            KeySpec("မ", "မ", "၎", "၎"),
            KeySpec("အ", "အ", "ဤ", "ဤ"),
            KeySpec("ပ", "ပ", "၌", "၌"),
            KeySpec("က", "က", "ဥ", "ဥ"),
            KeySpec("င", "င", "၍", "၍"),
            KeySpec("သ", "သ", "ဿ", "ဿ"),
            KeySpec("စ", "စ", "ဏ", "ဏ"),
            KeySpec("ဟ", "ဟ", "ဧ", "ဧ")
        ),
        listOf(
            KeySpec("ေ", "ေ", "ဗ", "ဗ"),
            KeySpec("ျ", "ျ", "ှ", "ှ"),
            KeySpec("ိ", "ိ", "ီ", "ီ"),
            KeySpec("်", "်", "္", "္"),
            KeySpec("ါ", "ါ", "ွ", "ွ"),
            KeySpec("့", "့", "ံ", "ံ"),
            KeySpec("ြ", "ြ", "ဲ", "ဲ"),
            KeySpec("ု", "ု", "ဒ", "ဒ"),
            KeySpec("ူ", "ူ", "ဓ", "ဓ"),
            KeySpec("း", "း", "ဂ", "ဂ")
        ),
        listOf(
            KeySpec("⇧", "", "⇪", "", 1.35f, KeyCodes.SHIFT),
            KeySpec("ဖ", "ဖ", "ဇ", "ဇ"),
            KeySpec("ထ", "ထ", "ဌ", "ဌ"),
            KeySpec("ခ", "ခ", "ဃ", "ဃ"),
            KeySpec("လ", "လ", "ဠ", "ဠ"),
            KeySpec("ဘ", "ဘ", "ဉ", "ဉ"),
            KeySpec("ည", "ည", "ဦ", "ဦ"),
            KeySpec("ာ", "ာ", "ရ", "ရ"),
            KeySpec("ယ", "ယ", "ဩ", "ဩ"),
            KeySpec("⌫", "", "⌫", "", 1.35f, KeyCodes.DELETE)
        ),
        listOf(
            KeySpec("?123", "", "ကခ", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec("၊", "၊", "၏", "၏", 0.9f),
            KeySpec("မြန်မာ", " ", "မြန်မာ", " ", 4.1f, KeyCodes.SPACE),
            KeySpec("။", "။", "။", "။", 0.9f),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    val symbolRows = listOf(
        listOf("@", "#", "$", "_", "&", "-", "+", "(", ")", "/").map { KeySpec(it) },
        listOf("*", "\"", "'", ":", ";", "!", "?", "%", "=").map { KeySpec(it) },
        buildList {
            add(KeySpec("၁၂၃", "", "123", "", 1.45f, KeyCodes.SHIFT))
            listOf("၁", "၂", "၃", "၄", "၅", "၆", "၇").forEach { add(KeySpec(it, it, it, it)) }
            add(KeySpec("⌫", "", "⌫", "", 1.45f, KeyCodes.DELETE))
        },
        listOf(
            KeySpec("ABC", "", "ABC", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec("၈", "၈", "၈", "၈", 0.9f),
            KeySpec("Space", " ", "Space", " ", 3.2f, KeyCodes.SPACE),
            KeySpec("၉", "၉", "၉", "၉", 0.9f),
            KeySpec("၀", "၀", "၀", "၀", 0.9f),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    fun getRows(mode: KeyboardMode, symbolsMode: Boolean): List<List<KeySpec>> {
        if (symbolsMode) return symbolRows
        return when (mode) {
            KeyboardMode.MM -> myanmarRows
            KeyboardMode.EN, KeyboardMode.MYAN -> qwertyRows
        }
    }
}
''',

    "app/src/main/java/com/myanglish/board/MyanglishEngine.kt": r'''
package com.myanglish.board

object MyanglishEngine {

    // Core high-frequency Myanglish -> Myanmar dictionary (expandable)
    val myanglishDict: Map<String, List<String>> = linkedMapOf(
        // Greetings & chat
        "mingalarpar" to listOf("မင်္ဂလာပါ"),
        "mingalarba" to listOf("မင်္ဂလာပါ"),
        "mglp" to listOf("မင်္ဂလာပါ"),
        "naykaunglar" to listOf("နေကောင်းလား"),
        "naykaung" to listOf("နေကောင်း", "နေကောင်းတယ်"),
        "kaung" to listOf("ကောင်း", "ကောင်းတယ်"),
        "kaungtl" to listOf("ကောင်းတယ်"),
        "kaungtal" to listOf("ကောင်းတယ်"),
        "sarpyilar" to listOf("စားပြီးလား", "စားပြီးပြီလား"),
        "sarpyip" to listOf("စားပြီးပြီ"),
        "sar" to listOf("စား", "စာ"),
        "bll" to listOf("ဘယ်လိုလဲ", "ဘာလုပ်လဲ"),
        "bl" to listOf("ဘယ်လို", "ဘာလဲ"),
        "bar" to listOf("ဘာ"),
        "barlote" to listOf("ဘာလုပ်"),
        "barlotel" to listOf("ဘာလုပ်နေလဲ"),
        "barpyaw" to listOf("ဘာပြော"),
        "bal" to listOf("ဘယ်"),
        "balthwar" to listOf("ဘယ်သွား"),
        "hote" to listOf("ဟုတ်", "ဟုတ်တယ်"),
        "hotetl" to listOf("ဟုတ်တယ်"),
        "hotekae" to listOf("ဟုတ်ကဲ့"),
        "hoteke" to listOf("ဟုတ်ကဲ့"),
        "hk" to listOf("ဟုတ်ကဲ့"),
        "mahote" to listOf("မဟုတ်", "မဟုတ်ဘူး"),
        "mhotebuu" to listOf("မဟုတ်ဘူး"),
        "kyayzu" to listOf("ကျေးဇူး", "ကျေးဇူးပါ"),
        "kyayzupar" to listOf("ကျေးဇူးပါ"),
        "kyayzutin" to listOf("ကျေးဇူးတင်"),
        "kzp" to listOf("ကျေးဇူးပါ"),
        "taungpan" to listOf("တောင်းပန်"),
        "aww" to listOf("ဪ"),
        "ayy" to listOf("အေး"),
        "aye" to listOf("အေး"),
        "inn" to listOf("အင်း"),
        "in" to listOf("အင်း"),
        "par" to listOf("ပါ"),
        "ba" to listOf("ပါ", "ဘာ"),
        "bya" to listOf("ဗျ"),
        "byar" to listOf("ဗျာ"),
        "shin" to listOf("ရှင်", "ရှင့်"),
        "khinbya" to listOf("ခင်ဗျာ"),
        "khinbyar" to listOf("ခင်ဗျာ"),

        // Pronouns
        "nga" to listOf("ငါ"),
        "ngar" to listOf("ငါ"),
        "min" to listOf("မင်း"),
        "nin" to listOf("နင်"),
        "thu" to listOf("သူ"),
        "thudoh" to listOf("သူတို့"),
        "kyaw" to listOf("ကျွန်တော်", "ကျော်"),
        "kyuntaw" to listOf("ကျွန်တော်"),
        "kyunma" to listOf("ကျွန်မ"),
        "ko" to listOf("ကို", "ကိုယ်"),
        "koko" to listOf("ကိုကို"),
        "mama" to listOf("မမ"),
        "nyilay" to listOf("ညီလေး"),
        "nyima" to listOf("ညီမ"),
        "doh" to listOf("တို့"),
        "toe" to listOf("တို့", "တိုး"),
        "koy" to listOf("ကိုယ်"),
        "koykoy" to listOf("ကိုယ့်ကိုယ်"),

        // Grammar particles & common verbs
        "ka" to listOf("က"),
        "k" to listOf("က"),
        "nae" to listOf("နဲ့", "နည်း"),
        "ne" to listOf("နဲ့", "နေ"),
        "nay" to listOf("နေ"),
        "mha" to listOf("မှာ"),
        "mar" to listOf("မှာ"),
        "hma" to listOf("မှာ"),
        "tal" to listOf("တယ်"),
        "tl" to listOf("တယ်"),
        "tr" to listOf("တာ"),
        "tar" to listOf("တာ"),
        "mal" to listOf("မယ်"),
        "ml" to listOf("မယ်"),
        "buu" to listOf("ဘူး"),
        "bu" to listOf("ဘူး"),
        "lar" to listOf("လား", "လာ"),
        "lr" to listOf("လား", "လာ"),
        "lae" to listOf("လဲ", "လည်း"),
        "ll" to listOf("လဲ", "လည်း"),
        "lo" to listOf("လို့", "လို"),
        "loh" to listOf("လို့"),
        "pyi" to listOf("ပြီး", "ပြီ"),
        "pi" to listOf("ပြီး", "ပြီ"),
        "p" to listOf("ပြီ", "ပြီး"),
        "pyip" to listOf("ပြီးပြီ"),
        "twy" to listOf("တွေ"),
        "tway" to listOf("တွေ"),
        "twae" to listOf("တွေ", "တွဲ"),
        "khae" to listOf("ခဲ့"),
        "ke" to listOf("ခဲ့"),
        "lite" to listOf("လိုက်"),
        "lyk" to listOf("လိုက်"),
        "pay" to listOf("ပေး"),
        "pae" to listOf("ပဲ", "ပေး"),
        "pl" to listOf("ပဲ"),
        "pel" to listOf("ပဲ"),
        "ya" to listOf("ရ"),
        "yatl" to listOf("ရတယ်"),
        "yamal" to listOf("ရမယ်"),
        "mayabu" to listOf("မရဘူး"),
        "ma" to listOf("မ"),
        "shi" to listOf("ရှိ"),
        "shitl" to listOf("ရှိတယ်"),
        "mashi" to listOf("မရှိ", "မရှိဘူး"),
        "mashibu" to listOf("မရှိဘူး"),
        "thi" to listOf("သိ"),
        "thitl" to listOf("သိတယ်"),
        "mathibu" to listOf("မသိဘူး"),
        "mtb" to listOf("မသိဘူး"),
        "thwar" to listOf("သွား"),
        "thwr" to listOf("သွား"),
        "lote" to listOf("လုပ်"),
        "lok" to listOf("လုပ်"),
        "pyaw" to listOf("ပြော", "ပျော်"),
        "kyi" to listOf("ကြည့်", "ကြီး"),
        "kyite" to listOf("ကြိုက်"),
        "kyik" to listOf("ကြိုက်"),
        "chit" to listOf("ချစ်"),
        "chittl" to listOf("ချစ်တယ်"),
        "lwan" to listOf("လွမ်း"),
        "lwantl" to listOf("လွမ်းတယ်"),
        "yat" to listOf("ရပ်", "ရက်"),
        "saut" to listOf("စောင့်"),
        "saung" to listOf("စောင့်", "ဆောင်"),
        "aite" to listOf("အိပ်"),
        "eik" to listOf("အိပ်"),
        "ht" to listOf("ထ"),
        "hta" to listOf("ထ", "ထား"),
        "htar" to listOf("ထား"),
        "yuu" to listOf("ယူ"),
        "yu" to listOf("ယူ"),
        "pyan" to listOf("ပြန်"),
        "pyanlar" to listOf("ပြန်လာ"),
        "phat" to listOf("ဖတ်"),
        "yay" to listOf("ရေး", "ရေ"),
        "yaye" to listOf("ရေး"),
        "yae" to listOf("ရဲ့", "ရဲ"),
        "ye" to listOf("ရဲ့"),
        "htamin" to listOf("ထမင်း"),
        "hin" to listOf("ဟင်း"),
        "mont" to listOf("မုန့်"),
        "kway" to listOf("ခွေး", "ကွဲ"),
        "kyaung" to listOf("ကျောင်း", "ကြောင်"),
        "alote" to listOf("အလုပ်"),
        "ein" to listOf("အိမ်"),
        "ain" to listOf("အိမ်"),
        "lan" to listOf("လမ်း"),
        "kar" to listOf("ကား"),
        "ph" to listOf("ဖုန်း"),
        "phone" to listOf("ဖုန်း"),
        "ngwe" to listOf("ငွေ"),
        "pike" to listOf("ပိုက်", "ပိုက်ဆံ"),
        "pikesan" to listOf("ပိုက်ဆံ"),
        "akhu" to listOf("အခု"),
        "khu" to listOf("ခု", "အခု"),
        "dinay" to listOf("ဒီနေ့"),
        "denay" to listOf("ဒီနေ့"),
        "manet" to listOf("မနက်"),
        "manetphan" to listOf("မနက်ဖြန်"),
        "nya" to listOf("ည"),
        "nyanay" to listOf("ညနေ"),
        "naung" to listOf("နောက်"),
        "nauk" to listOf("နောက်"),
        "khana" to listOf("ခဏ"),
        "myan" to listOf("မြန်"),
        "myanmyan" to listOf("မြန်မြန်"),
        "myanmar" to listOf("မြန်မာ"),
        "yangon" to listOf("ရန်ကုန်"),
        "mandalay" to listOf("မန္တလေး"),
        "aung" to listOf("အောင်"),
        "kyaw" to listOf("ကျော်"),
        "zin" to listOf("ဇင်"),
        "htet" to listOf("ထက်"),
        "wai" to listOf("ဝေ"),
        "yan" to listOf("ရန်", "ယံ"),
        "htun" to listOf("ထွန်း"),
        "so" to listOf("ဆို", "စို"),
        "sotaw" to listOf("ဆိုတော့"),
        "darpaymae" to listOf("ဒါပေမဲ့"),
        "dapaymae" to listOf("ဒါပေမဲ့"),
        "dar" to listOf("ဒါ"),
        "di" to listOf("ဒီ"),
        "de" to listOf("ဒီ"),
        "ho" to listOf("ဟို"),
        "ae" to listOf("အဲ", "အဲ့"),
        "aedi" to listOf("အဲ့ဒီ"),
        "aedar" to listOf("အဲ့ဒါ"),
        "arr" to listOf("အား"),
        "arrlone" to listOf("အားလုံး"),
        "akone" to listOf("အကုန်"),
        "taw" to listOf("တော်", "တော့"),
        "tawtaw" to listOf("တော်တော်"),
        "ayan" to listOf("အရမ်း"),
        "aram" to listOf("အရမ်း"),
        "naynay" to listOf("နည်းနည်း"),
        "naenae" to listOf("နည်းနည်း"),
        "myar" to listOf("များ"),
        "myarmyar" to listOf("များများ"),
        "lay" to listOf("လေး"),
        "ngal" to listOf("ငယ်"),
        "thit" to listOf("သစ်"),
        "haung" to listOf("ဟောင်း"),
        "lha" to listOf("လှ"),
        "lhatl" to listOf("လှတယ်"),
        "kyaut" to listOf("ကြောက်"),
        "pauk" to listOf("ပေါက်"),
        "hmar" to listOf("မှား", "မှာ"),
        "hman" to listOf("မှန်"),
        "hmantl" to listOf("မှန်တယ်"),
        "sin" to listOf("ဆင်", "စဉ်"),
        "pyay" to listOf("ပြေ", "ပြေး"),
        "asinpyay" to listOf("အဆင်ပြေ"),
        "asinpyaylar" to listOf("အဆင်ပြေလား"),
        "asinpyaytl" to listOf("အဆင်ပြေတယ်"),
        "sate" to listOf("စိတ်"),
        "satewin" to listOf("စိတ်ဝင်စား"),
        "win" to listOf("ဝင်"),
        "htwet" to listOf("ထွက်"),
        "phwint" to listOf("ဖွင့်"),
        "pate" to listOf("ပိတ်"),
        "shote" to listOf("ရှုပ်"),
        "shin" to listOf("ရှင်း", "ရှင်"),
        "kya" to listOf("ကြ", "ကျ"),
        "kyae" to listOf("ကျယ်"),
        "kyar" to listOf("ကြာ"),
        "myin" to listOf("မြင်"),
        "kyar" to listOf("ကြား", "ကြာ"),
        "nahtawng" to listOf("နားထောင်"),
        "nalar" to listOf("နားလည်")
    )

    // Common English words for EN tap & swipe
    val englishWords: List<String> = listOf(
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
        "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
        "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
        "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him",
        "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see", "other", "than",
        "then", "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
        "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
        "day", "most", "us", "hello", "thanks", "thank", "please", "sorry", "okay", "yes", "sure", "great",
        "nice", "awesome", "love", "happy", "today", "tomorrow", "tonight", "morning", "night", "afternoon",
        "evening", "friend", "friends", "family", "home", "house", "phone", "call", "message", "text", "send",
        "sent", "read", "write", "check", "update", "meeting", "schedule", "project", "report", "price", "stock",
        "store", "shop", "order", "customer", "product", "products", "delivery", "payment", "ready", "done",
        "start", "finish", "help", "need", "wait", "coming", "going", "where", "why", "here", "right", "left",
        "fast", "slow", "easy", "hard", "better", "best", "more", "less", "very", "much", "many", "really",
        "actually", "maybe", "probably", "always", "never", "sometimes", "still", "already", "again", "soon",
        "later", "before", "while", "during", "between", "through", "around", "under", "above", "without",
        "within", "keyboard", "android", "voice", "swipe", "myanmar", "english", "language", "download",
        "upload", "install", "build", "code", "file", "folder", "video", "photo", "image", "audio", "music",
        "coffee", "water", "food", "lunch", "dinner", "breakfast", "eat", "drink", "sleep", "tired", "busy",
        "free", "open", "close", "buy", "sell", "money", "change", "problem", "issue", "fixed", "working"
    )

    private val onsetTable = listOf(
        "khy" to "ချ", "ky" to "ကျ", "gy" to "ဂျ", "kr" to "ကြ", "gr" to "ဂြ",
        "pr" to "ပြ", "br" to "ဗြ", "py" to "ပျ", "by" to "ဗျ", "my" to "မျ",
        "kh" to "ခ", "gh" to "ဃ", "ng" to "င", "ch" to "ချ", "sh" to "ရှ",
        "ny" to "ည", "th" to "သ", "ht" to "ထ", "ph" to "ဖ", "bh" to "ဘ",
        "hm" to "မှ", "hn" to "နှ", "hl" to "လှ", "hw" to "ဝှ", "hy" to "ယှ",
        "kw" to "ကွ", "sw" to "ဆွ", "tw" to "တွ", "lw" to "လွ", "nw" to "နွ",
        "pw" to "ပွ", "mw" to "မွ", "yw" to "ရွ", "rw" to "ရွ", "zh" to "ဈ",
        "k" to "က", "g" to "ဂ", "c" to "စ", "s" to "စ", "z" to "ဇ",
        "t" to "တ", "d" to "ဒ", "n" to "န", "p" to "ပ", "b" to "ဘ",
        "m" to "မ", "y" to "ယ", "r" to "ရ", "l" to "လ", "w" to "ဝ",
        "h" to "ဟ", "f" to "ဖ", "v" to "ဗ", "j" to "ဂျ", "q" to "က", "x" to "ဇ"
    )

    private val rimeTable = listOf(
        "aung" to "ောင်", "oung" to "ောင်", "aing" to "ိုင်", "eing" to "ိန်",
        "aun" to "ောင်", "ein" to "ိန်", "ain" to "ိုင်", "eik" to "ိပ်", "aik" to "ိုက်",
        "auk" to "ောက်", "ouk" to "ောက်", "aut" to "ောက်", "out" to "ောက်",
        "ite" to "ိုက်", "ate" to "ိတ်", "ote" to "ုတ်", "oke" to "ုတ်", "ike" to "ိုက်",
        "ang" to "န်", "ing" to "င်", "ung" to "ုန်", "ong" to "ုန်", "eng" to "င်",
        "an" to "န်", "am" to "မ်း", "ar" to "ား", "at" to "တ်", "ak" to "က်", "ap" to "ပ်",
        "in" to "င်", "im" to "ိမ်", "it" to "စ်", "ik" to "ိုက်", "ip" to "ိပ်",
        "un" to "ွန်", "um" to "ုံ", "ut" to "ုတ်", "uk" to "ုပ်", "up" to "ုပ်",
        "on" to "ုန်", "om" to "ုံ", "ot" to "ုတ်", "ok" to "ုပ်", "op" to "ုပ်",
        "en" to "င်", "et" to "က်", "ek" to "က်", "ep" to "ပ်",
        "aw" to "ော်", "au" to "ော်", "oo" to "ူး", "uu" to "ူး", "ee" to "ီး", "ii" to "ီး",
        "ai" to "ိုင်", "ei" to "ေး", "ay" to "ေး", "ae" to "ဲ", "ea" to "ဲ", "oa" to "ို", "ou" to "ို",
        "a" to "ာ", "e" to "ေ", "i" to "ိ", "o" to "ို", "u" to "ု", "y" to "ီ"
    )

    fun suggestMyanglish(rawInput: String): List<String> {
        val q = rawInput.lowercase().trim()
        if (q.isEmpty()) return emptyList()

        val results = LinkedHashSet<String>()

        // 1. Exact dictionary match
        myanglishDict[q]?.let { results.addAll(it) }

        // 2. Compound split (e.g. nay + kaung + lar)
        if (results.isEmpty() && q.length >= 4) {
            splitCompound(q)?.let { results.add(it) }
        }

        // 3. Prefix dictionary matches
        myanglishDict.entries
            .asSequence()
            .filter { it.key.startsWith(q) && it.key != q }
            .sortedBy { it.key.length }
            .take(4)
            .forEach { entry -> results.addAll(entry.value) }

        // 4. Rule-based phonetic conversion
        val phonetic = phoneticConvert(q)
        if (phonetic.isNotEmpty()) {
            results.add(phonetic)
        }

        // 5. Fallback raw English text so user can always pick original word
        results.add(rawInput)
        return results.take(6)
    }

    fun suggestEnglish(rawInput: String): List<String> {
        val q = rawInput.lowercase().trim()
        if (q.isEmpty()) return emptyList()
        val results = LinkedHashSet<String>()
        results.add(rawInput)
        englishWords.asSequence()
            .filter { it.startsWith(q) && it != q }
            .sortedBy { it.length }
            .take(4)
            .forEach { results.add(if (rawInput[0].isUpperCase()) it.replaceFirstChar { c -> c.uppercase() } else it) }
        return results.take(5)
    }

    private fun splitCompound(word: String): String? {
        val n = word.length
        val dp = arrayOfNulls<String>(n + 1)
        dp[0] = ""
        for (i in 1..n) {
            for (j in maxOf(0, i - 12) until i) {
                val prev = dp[j] ?: continue
                val chunk = word.substring(j, i)
                val mm = myanglishDict[chunk]?.firstOrNull()
                if (mm != null) {
                    val candidate = prev + mm
                    if (dp[i] == null || candidate.length < dp[i]!!.length) {
                        dp[i] = candidate
                    }
                }
            }
        }
        return dp[n]
    }

    fun phoneticConvert(input: String): String {
        val s = input.lowercase().filter { it in 'a'..'z' }
        if (s.isEmpty()) return ""
        val sb = StringBuilder()
        var i = 0
        while (i < s.length) {
            // Try onset consonant
            var onset = ""
            var onsetLen = 0
            for ((k, v) in onsetTable) {
                if (s.startsWith(k, i)) {
                    onset = v
                    onsetLen = k.length
                    break
                }
            }
            if (onsetLen == 0) {
                onset = "အ"
            }
            i += onsetLen

            // Try vowel/rime
            var rime = ""
            var rimeLen = 0
            if (i < s.length) {
                for ((k, v) in rimeTable) {
                    if (s.startsWith(k, i)) {
                        rime = v
                        rimeLen = k.length
                        break
                    }
                }
            }
            i += rimeLen

            if (rime == "ာ" && onset == "အ") {
                sb.append("အာ")
            } else if (rime == "ာ" && onsetLen > 0 && i == s.length && s.endsWith("a")) {
                // Short 'a' at end often has inherent vowel (no ာ) unless doubled
                sb.append(onset)
            } else {
                sb.append(onset).append(rime)
            }
        }
        return sb.toString()
    }
}
''',

    "app/src/main/java/com/myanglish/board/SwipeEngine.kt": r'''
package com.myanglish.board

import kotlin.math.hypot
import kotlin.math.sqrt

object SwipeEngine {

    private const val SAMPLE_POINTS = 24

    fun matchSwipe(
        trail: List<Pair<Float, Float>>,
        keyCenters: Map<Char, Pair<Float, Float>>,
        keyWidth: Float,
        mode: KeyboardMode
    ): List<String> {
        if (trail.size < 4 || keyCenters.isEmpty() || keyWidth <= 1f) return emptyList()

        val resampledTrail = resample(trail, SAMPLE_POINTS)
        val startPt = resampledTrail.first()
        val endPt = resampledTrail.last()
        val maxEndpointDist = keyWidth * 1.65f

        val vocabulary: Collection<String> = when (mode) {
            KeyboardMode.MYAN -> MyanglishEngine.myanglishDict.keys
            KeyboardMode.EN -> MyanglishEngine.englishWords
            KeyboardMode.MM -> return emptyList()
        }

        val scored = ArrayList<Pair<String, Float>>()

        for (word in vocabulary) {
            if (word.length < 2) continue
            val firstCenter = keyCenters[word.first()] ?: continue
            val lastCenter = keyCenters[word.last()] ?: continue

            val dStart = hypot(startPt.first - firstCenter.first, startPt.second - firstCenter.second)
            if (dStart > maxEndpointDist) continue
            val dEnd = hypot(endPt.first - lastCenter.first, endPt.second - lastCenter.second)
            if (dEnd > maxEndpointDist) continue

            val templatePts = word.mapNotNull { keyCenters[it] }
            if (templatePts.size < 2) continue
            val resampledTemplate = resample(templatePts, SAMPLE_POINTS)

            var distSum = 0f
            for (i in 0 until SAMPLE_POINTS) {
                val dx = resampledTrail[i].first - resampledTemplate[i].first
                val dy = resampledTrail[i].second - resampledTemplate[i].second
                distSum += sqrt(dx * dx + dy * dy)
            }
            val avgDist = distSum / SAMPLE_POINTS + (dStart + dEnd) * 0.25f
            if (avgDist < keyWidth * 2.1f) {
                scored.add(word to avgDist)
            }
        }

        val topWords = scored.sortedBy { it.second }.take(4).map { it.first }
        if (mode == KeyboardMode.MYAN) {
            val out = LinkedHashSet<String>()
            for (w in topWords) {
                MyanglishEngine.myanglishDict[w]?.let { out.addAll(it) }
            }
            if (topWords.isNotEmpty()) out.add(topWords.first())
            return out.take(5)
        }
        return topWords
    }

    private fun resample(pts: List<Pair<Float, Float>>, n: Int): List<Pair<Float, Float>> {
        if (pts.size == 1) return List(n) { pts[0] }
        val cumLen = FloatArray(pts.size)
        for (i in 1 until pts.size) {
            cumLen[i] = cumLen[i - 1] + hypot(pts[i].first - pts[i - 1].first, pts[i].second - pts[i - 1].second)
        }
        val total = cumLen.last()
        if (total < 1e-3f) return List(n) { pts[0] }

        val out = ArrayList<Pair<Float, Float>>(n)
        var seg = 0
        for (k in 0 until n) {
            val target = total * k / (n - 1)
            while (seg < pts.size - 2 && cumLen[seg + 1] < target) {
                seg++
            }
            val segLen = (cumLen[seg + 1] - cumLen[seg]).coerceAtLeast(1e-4f)
            val t = ((target - cumLen[seg]) / segLen).coerceIn(0f, 1f)
            val x = pts[seg].first + (pts[seg + 1].first - pts[seg].first) * t
            val y = pts[seg].second + (pts[seg + 1].second - pts[seg].second) * t
            out.add(x to y)
        }
        return out
    }
}
''',

    "app/src/main/java/com/myanglish/board/KeyboardView.kt": r'''
package com.myanglish.board

import android.content.Context
import android.graphics.*
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot

class KeyboardView(context: Context) : View(context) {

    interface Listener {
        fun onTextKey(text: String)
        fun onDeleteChar()
        fun onDeleteWord()
        fun onSpace()
        fun onEnter()
        fun onModeCycle()
        fun onMoveCursor(delta: Int)
        fun onSwipeComplete(matches: List<String>)
    }

    var listener: Listener? = null
    var mode: KeyboardMode = KeyboardMode.MYAN
        set(value) {
            field = value
            isShifted = false
            symbolsMode = false
            rebuildRects()
            invalidate()
        }

    var darkMode: Boolean = true
        set(value) {
            field = value
            invalidate()
        }

    private var isShifted = false
    private var symbolsMode = false

    private data class KeyBox(val spec: KeySpec, val rect: RectF, val isLetter: Boolean)

    private val keyBoxes = ArrayList<KeyBox>()
    private val keyCenters = HashMap<Char, Pair<Float, Float>>()
    private var avgKeyWidth = 100f

    private var activeKey: KeyBox? = null
    private var downX = 0f
    private var downY = 0f
    private var lastGlideX = 0f
    private var isSpaceGliding = false
    private var isDeleteSwiping = false
    private var isSwipingWord = false
    private val swipeTrail = ArrayList<Pair<Float, Float>>()

    private val handler = Handler(Looper.getMainLooper())
    private val deleteRepeater = object : Runnable {
        override fun run() {
            if (activeKey?.spec?.code == KeyCodes.DELETE && !isDeleteSwiping) {
                listener?.onDeleteChar()
                handler.postDelayed(this, 65L)
            }
        }
    }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val popupPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val trailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = dp(5f)
    }

    private fun dp(v: Float) = v * resources.displayMetrics.density

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = dp(268f).toInt()
        setMeasuredDimension(w, h)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildRects()
    }

    private fun rebuildRects() {
        keyBoxes.clear()
        keyCenters.clear()
        if (width <= 0 || height <= 0) return

        val allRows = buildList {
            add(KeyboardLayouts.numberRow)
            addAll(KeyboardLayouts.getRows(mode, symbolsMode))
        }

        val padX = dp(4f)
        val padY = dp(5f)
        val gapX = dp(4f)
        val gapY = dp(6f)

        val numRowH = dp(36f)
        val remainingH = height - padY * 2 - numRowH - gapY * 4
        val mainRowH = remainingH / 4f

        var curY = padY
        allRows.forEachIndexed { rowIdx, row ->
            val rowH = if (rowIdx == 0) numRowH else mainRowH
            val totalWeight = row.sumOf { it.weight.toDouble() }.toFloat()
            val rowSideInset = if (rowIdx == 2 && !symbolsMode && mode != KeyboardMode.MM) dp(16f) else 0f
            val availW = width - padX * 2 - rowSideInset * 2 - gapX * (row.size - 1)

            var curX = padX + rowSideInset
            for (spec in row) {
                val kw = availW * (spec.weight / totalWeight)
                val rect = RectF(curX, curY, curX + kw, curY + rowH)
                val isLetter = spec.code == 0 && spec.output.length == 1 && spec.output[0] in 'a'..'z'
                keyBoxes.add(KeyBox(spec, rect, isLetter))
                if (isLetter) {
                    keyCenters[spec.output[0]] = rect.centerX() to rect.centerY()
                    avgKeyWidth = kw
                }
                curX += kw + gapX
            }
            curY += rowH + gapY
        }
    }

    override fun onDraw(canvas: Canvas) {
        val bgColor = if (darkMode) Color.parseColor("#111318") else Color.parseColor("#E8EEF5")
        val keyBg = if (darkMode) Color.parseColor("#242934") else Color.parseColor("#FFFFFF")
        val fnKeyBg = if (darkMode) Color.parseColor("#1B202A") else Color.parseColor("#D4DFEC")
        val accentBg = Color.parseColor("#3B82F6")
        val pressedBg = if (darkMode) Color.parseColor("#384255") else Color.parseColor("#CBD8EA")
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val subTxtColor = if (darkMode) Color.parseColor("#94A3B8") else Color.parseColor("#475569")

        bgPaint.color = bgColor
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        val corner = dp(8f)

        for (kb in keyBoxes) {
            val isPressed = kb == activeKey && !isSwipingWord
            val isFn = kb.spec.code != 0 && kb.spec.code != KeyCodes.SPACE
            keyPaint.color = when {
                kb.spec.code == KeyCodes.ENTER -> accentBg
                isPressed -> pressedBg
                kb.spec.code == KeyCodes.SHIFT && isShifted -> accentBg
                isFn -> fnKeyBg
                else -> keyBg
            }
            canvas.drawRoundRect(kb.rect, corner, corner, keyPaint)

            val label = when {
                kb.spec.code == KeyCodes.SPACE -> mode.shortLabel
                isShifted -> kb.spec.shiftLabel
                else -> kb.spec.label
            }

            textPaint.color = when {
                kb.spec.code == KeyCodes.ENTER -> Color.WHITE
                kb.spec.code == KeyCodes.SPACE -> subTxtColor
                else -> txtColor
            }
            textPaint.textSize = when {
                kb.spec.code == KeyCodes.SPACE -> dp(13f)
                label.length > 2 -> dp(13f)
                mode == KeyboardMode.MM -> dp(18f)
                else -> dp(19f)
            }

            val fm = textPaint.fontMetrics
            val textY = kb.rect.centerY() - (fm.ascent + fm.descent) / 2f
            canvas.drawText(label, kb.rect.centerX(), textY, textPaint)
        }

        // Draw swipe trail
        if (isSwipingWord && swipeTrail.size > 1) {
            trailPaint.color = Color.argb(190, 59, 130, 246)
            val path = Path()
            path.moveTo(swipeTrail[0].first, swipeTrail[0].second)
            for (i in 1 until swipeTrail.size) {
                path.lineTo(swipeTrail[i].first, swipeTrail[i].second)
            }
            canvas.drawPath(path, trailPaint)
        }

        // Draw key preview popup for normal taps
        val ak = activeKey
        if (ak != null && !isSwipingWord && !isSpaceGliding && ak.spec.code == 0) {
            popupPaint.color = if (darkMode) Color.parseColor("#3B82F6") else Color.parseColor("#2563EB")
            val popW = ak.rect.width() * 1.25f
            val popH = ak.rect.height() * 1.15f
            val popRect = RectF(
                ak.rect.centerX() - popW / 2f,
                (ak.rect.top - popH - dp(6f)).coerceAtLeast(dp(2f)),
                ak.rect.centerX() + popW / 2f,
                (ak.rect.top - dp(6f)).coerceAtLeast(popH + dp(2f))
            )
            canvas.drawRoundRect(popRect, dp(10f), dp(10f), popupPaint)
            textPaint.color = Color.WHITE
            textPaint.textSize = dp(24f)
            val fm = textPaint.fontMetrics
            val ty = popRect.centerY() - (fm.ascent + fm.descent) / 2f
            val lbl = if (isShifted) ak.spec.shiftLabel else ak.spec.label
            canvas.drawText(lbl, popRect.centerX(), ty, textPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val x = event.x
        val y = event.y

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = x
                downY = y
                lastGlideX = x
                isSpaceGliding = false
                isDeleteSwiping = false
                isSwipingWord = false
                swipeTrail.clear()

                activeKey = findKey(x, y)
                if (activeKey?.isLetter == true && !symbolsMode && mode != KeyboardMode.MM) {
                    swipeTrail.add(x to y)
                }
                if (activeKey?.spec?.code == KeyCodes.DELETE) {
                    handler.postDelayed(deleteRepeater, 380L)
                }
                vibrateTick()
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val ak = activeKey
                if (ak?.spec?.code == KeyCodes.SPACE) {
                    val step = dp(18f)
                    val dx = x - lastGlideX
                    if (abs(dx) >= step) {
                        isSpaceGliding = true
                        val steps = (dx / step).toInt()
                        listener?.onMoveCursor(steps)
                        lastGlideX += steps * step
                    }
                    return true
                }

                if (ak?.spec?.code == KeyCodes.DELETE) {
                    if (downX - x > dp(42f)) {
                        isDeleteSwiping = true
                        handler.removeCallbacks(deleteRepeater)
                        if (lastGlideX - x > dp(34f)) {
                            listener?.onDeleteWord()
                            lastGlideX = x
                        }
                    }
                    return true
                }

                if (ak?.isLetter == true && !symbolsMode && mode != KeyboardMode.MM) {
                    if (hypot(x - downX, y - downY) > dp(24f)) {
                        isSwipingWord = true
                    }
                    if (isSwipingWord) {
                        swipeTrail.add(x to y)
                        invalidate()
                    }
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                handler.removeCallbacks(deleteRepeater)
                val ak = activeKey
                if (isSwipingWord) {
                    val matches = SwipeEngine.matchSwipe(swipeTrail, keyCenters, avgKeyWidth, mode)
                    if (matches.isNotEmpty()) {
                        listener?.onSwipeComplete(matches)
                    }
                } else if (!isSpaceGliding && !isDeleteSwiping && ak != null) {
                    handleKeyTap(ak.spec)
                }
                activeKey = null
                isSwipingWord = false
                isSpaceGliding = false
                isDeleteSwiping = false
                swipeTrail.clear()
                invalidate()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                handler.removeCallbacks(deleteRepeater)
                activeKey = null
                isSwipingWord = false
                swipeTrail.clear()
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun handleKeyTap(spec: KeySpec) {
        when (spec.code) {
            KeyCodes.SHIFT -> {
                isShifted = !isShifted
                invalidate()
            }
            KeyCodes.DELETE -> listener?.onDeleteChar()
            KeyCodes.SPACE -> listener?.onSpace()
            KeyCodes.ENTER -> listener?.onEnter()
            KeyCodes.MODE -> listener?.onModeCycle()
            KeyCodes.SYMBOLS -> {
                symbolsMode = !symbolsMode
                isShifted = false
                rebuildRects()
                invalidate()
            }
            else -> {
                val out = if (isShifted) spec.shiftOutput else spec.output
                listener?.onTextKey(out)
                if (isShifted) {
                    isShifted = false
                    invalidate()
                }
            }
        }
    }

    private fun findKey(x: Float, y: Float): KeyBox? {
        keyBoxes.firstOrNull { it.rect.contains(x, y) }?.let { return it }
        return keyBoxes.minByOrNull { hypot(it.rect.centerX() - x, it.rect.centerY() - y) }
    }

    @Suppress("DEPRECATION")
    private fun vibrateTick() {
        val v = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            v.vibrate(VibrationEffect.createOneShot(12L, 45))
        } else {
            v.vibrate(12L)
        }
    }
}
''',

    "app/src/main/java/com/myanglish/board/MyanmarAsrEngine.kt": r'''
package com.myanglish.board

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.*

class MyanmarAsrEngine(private val context: Context) {

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    private var vocab: Array<String> = emptyArray()
    private var blankId = 0
    private var mean = FloatArray(80)
    private var std = FloatArray(80) { 1f }
    private var melFb = FloatArray(0)
    private var nMels = 80
    private var nFft = 512
    private var winLength = 400
    private var hopLength = 160
    private var useLog10 = false

    val isLoaded: Boolean get() = session != null

    @Synchronized
    fun ensureLoaded() {
        if (session != null) return

        val cfgText = context.assets.open("asr/asr_config.json").bufferedReader().use { it.readText() }
        val cfg = JSONObject(cfgText)
        val vArr = cfg.getJSONArray("vocab")
        vocab = Array(vArr.length()) { vArr.getString(it) }
        blankId = cfg.optInt("blank_id", 0)
        nMels = cfg.optInt("n_mels", 80)
        nFft = cfg.optInt("n_fft", 512)
        winLength = cfg.optInt("win_length", 400)
        hopLength = cfg.optInt("hop_length", 160)
        useLog10 = cfg.optBoolean("use_log10", false)

        val mArr = cfg.getJSONArray("mean")
        val sArr = cfg.getJSONArray("std")
        mean = FloatArray(mArr.length()) { mArr.getDouble(it).toFloat() }
        std = FloatArray(sArr.length()) { sArr.getDouble(it).toFloat().let { v -> if (abs(v) < 1e-6f) 1f else v } }

        val melBytes = context.assets.open("asr/mel_fb.bin").use { it.readBytes() }
        melFb = FloatArray(melBytes.size / 4)
        ByteBuffer.wrap(melBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(melFb)

        // Copy model once to cache dir so ONNX Runtime can mmap cleanly without double RAM
        val modelFile = File(context.cacheDir, "myanmar_asr.onnx")
        if (!modelFile.exists() || modelFile.length() == 0L) {
            context.assets.open("asr/myanmar_asr.onnx").use { input ->
                modelFile.outputStream().use { output -> input.copyTo(output) }
            }
        }

        val e = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
        }
        env = e
        session = e.createSession(modelFile.absolutePath, opts)
    }

    @Synchronized
    fun unload() {
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
    }

    fun transcribe(pcmSamples: ShortArray): String {
        if (pcmSamples.size < 1600) return ""
        ensureLoaded()
        val s = session ?: return ""
        val e = env ?: return ""

        val audio = FloatArray(pcmSamples.size) { pcmSamples[it] / 32768.0f }
        val (features, numFrames) = computeLogMel(audio)
        if (numFrames < 4) return ""

        val inputName = s.inputNames.first()
        val shape = longArrayOf(1L, numFrames.toLong(), nMels.toLong())
        val tensor = OnnxTensor.createTensor(e, FloatBuffer.wrap(features), shape)

        return tensor.use { t ->
            s.run(mapOf(inputName to t)).use { res ->
                val outTensor = res[0] as OnnxTensor
                val outShape = outTensor.info.shape
                val timeSteps = outShape[1].toInt()
                val vocabLen = outShape[2].toInt()
                val buf = outTensor.floatBuffer
                val flat = FloatArray(buf.remaining())
                buf.get(flat)
                ctcGreedyDecode(flat, timeSteps, vocabLen)
            }
        }
    }

    private fun ctcGreedyDecode(logits: FloatArray, timeSteps: Int, vocabLen: Int): String {
        val tokens = ArrayList<String>()
        var prevId = -1
        for (t in 0 until timeSteps) {
            val base = t * vocabLen
            var bestId = 0
            var bestVal = logits[base]
            for (v in 1 until vocabLen) {
                val score = logits[base + v]
                if (score > bestVal) {
                    bestVal = score
                    bestId = v
                }
            }
            if (bestId != blankId && bestId != prevId && bestId < vocab.size) {
                val tok = vocab[bestId]
                if (tok.isNotEmpty() && !tok.startsWith("<")) {
                    tokens.add(tok)
                }
            }
            prevId = bestId
        }
        return tokens.joinToString("")
    }

    private fun computeLogMel(audio: FloatArray): Pair<FloatArray, Int> {
        val nBins = nFft / 2 + 1
        val numFrames = ((audio.size - winLength) / hopLength + 1).coerceAtLeast(1)
        val window = FloatArray(winLength) { i ->
            (0.5 - 0.5 * cos(2.0 * PI * i / winLength)).toFloat()
        }

        val out = FloatArray(numFrames * nMels)
        val real = FloatArray(nFft)
        val imag = FloatArray(nFft)
        val power = FloatArray(nBins)

        for (f in 0 until numFrames) {
            val start = f * hopLength
            real.fill(0f)
            imag.fill(0f)
            for (i in 0 until winLength) {
                val idx = start + i
                real[i] = if (idx < audio.size) audio[idx] * window[i] else 0f
            }

            fftRadix2(real, imag)

            for (b in 0 until nBins) {
                power[b] = real[b] * real[b] + imag[b] * imag[b]
            }

            val rowOffset = f * nMels
            for (m in 0 until nMels) {
                var melEnergy = 0f
                val fbOffset = m * nBins
                for (b in 0 until nBins) {
                    melEnergy += melFb[fbOffset + b] * power[b]
                }
                val clamped = melEnergy.coerceAtLeast(1e-10f)
                val logVal = if (useLog10) log10(clamped) else ln(clamped)
                out[rowOffset + m] = (logVal - mean[m]) / std[m]
            }
        }
        return out to numFrames
    }

    private fun fftRadix2(real: FloatArray, imag: FloatArray) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wLenR = cos(ang).toFloat()
            val wLenI = sin(ang).toFloat()
            var i = 0
            while (i < n) {
                var wR = 1f
                var wI = 0f
                val half = len / 2
                for (k in 0 until half) {
                    val uR = real[i + k]
                    val uI = imag[i + k]
                    val vR = real[i + k + half] * wR - imag[i + k + half] * wI
                    val vI = real[i + k + half] * wI + imag[i + k + half] * wR
                    real[i + k] = uR + vR
                    imag[i + k] = uI + vI
                    real[i + k + half] = uR - vR
                    imag[i + k + half] = uI - vI
                    val nextWR = wR * wLenR - wI * wLenI
                    wI = wR * wLenI + wI * wLenR
                    wR = nextWR
                }
                i += len
            }
            len = len shl 1
        }
    }
}
''',

    "app/src/main/java/com/myanglish/board/MyanglishImeService.kt": r'''
package com.myanglish.board

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.*
import androidx.core.content.ContextCompat
import kotlinx.coroutines.*

class MyanglishImeService : InputMethodService(), KeyboardView.Listener {

    private var currentMode = KeyboardMode.MYAN
    private var activePanel = ActivePanel.KEYS
    private var darkMode = true
    private val composing = StringBuilder()
    private var lastSuggestions: List<String> = emptyList()

    private lateinit var rootContainer: LinearLayout
    private lateinit var topBar: LinearLayout
    private lateinit var contentHolder: FrameLayout
    private lateinit var keyboardView: KeyboardView
    private lateinit var clipboardPanel: ScrollView
    private lateinit var clipboardList: LinearLayout
    private lateinit var emojiPanel: ScrollView
    private lateinit var voicePanel: LinearLayout
    private lateinit var voiceStatusText: TextView
    private lateinit var voiceActionBtn: Button

    private val clipHistory = ArrayDeque<String>()
    private var clipboardManager: ClipboardManager? = null
    private val clipListener = ClipboardManager.OnPrimaryClipChangedListener {
        val text = clipboardManager?.primaryClip?.getItemAt(0)?.coerceToText(this)?.toString()?.trim()
        if (!text.isNullOrEmpty()) {
            clipHistory.remove(text)
            clipHistory.addFirst(text)
            while (clipHistory.size > 25) clipHistory.removeLast()
            if (activePanel == ActivePanel.CLIPBOARD) refreshClipboardPanel()
        }
    }

    private lateinit var asrEngine: MyanmarAsrEngine
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var recordingJob: Job? = null
    private var isRecording = false
    private val unloadHandler = Handler(Looper.getMainLooper())
    private val unloadRunnable = Runnable { asrEngine.unload() }

    private fun dp(v: Int): Int = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics
    ).toInt()

    override fun onCreate() {
        super.onCreate()
        asrEngine = MyanmarAsrEngine(applicationContext)
        clipboardManager = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        clipboardManager?.addPrimaryClipChangedListener(clipListener)
    }

    override fun onDestroy() {
        super.onDestroy()
        clipboardManager?.removePrimaryClipChangedListener(clipListener)
        stopRecordingAndCancel()
        asrEngine.unload()
        serviceScope.cancel()
    }

    override fun onCreateInputView(): View {
        rootContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }

        topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(4), dp(8), dp(4))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(46))
        }

        contentHolder = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }

        keyboardView = KeyboardView(this).apply {
            listener = this@MyanglishImeService
            mode = currentMode
            darkMode = this@MyanglishImeService.darkMode
        }

        buildClipboardPanel()
        buildEmojiPanel()
        buildVoicePanel()

        contentHolder.addView(keyboardView)
        contentHolder.addView(clipboardPanel)
        contentHolder.addView(emojiPanel)
        contentHolder.addView(voicePanel)

        rootContainer.addView(topBar)
        rootContainer.addView(contentHolder)

        applyThemeColors()
        switchPanel(ActivePanel.KEYS)
        refreshTopBar()
        return rootContainer
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        composing.clear()
        lastSuggestions = emptyList()
        switchPanel(ActivePanel.KEYS)
        refreshTopBar()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        commitComposingRaw()
        stopRecordingAndCancel()
    }

    // ---------------- Toolbar & Suggestion Bar ----------------

    private fun refreshTopBar() {
        topBar.removeAllViews()
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val chipBg = if (darkMode) Color.parseColor("#1E2430") else Color.parseColor("#DCE6F2")
        val accentBg = Color.parseColor("#3B82F6")

        if (lastSuggestions.isNotEmpty() && activePanel == ActivePanel.KEYS) {
            val scroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
            }
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            lastSuggestions.forEachIndexed { idx, cand ->
                val chip = TextView(this).apply {
                    text = cand
                    textSize = 15f
                    setTextColor(if (idx == 0) Color.WHITE else txtColor)
                    setPadding(dp(14), dp(6), dp(14), dp(6))
                    background = roundedBg(if (idx == 0) accentBg else chipBg, 16)
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    ).apply { rightMargin = dp(8) }
                    setOnClickListener { commitSuggestion(cand) }
                }
                row.addView(chip)
            }
            scroll.addView(row)
            topBar.addView(scroll)
            return
        }

        // Idle Toolbar: Mode Pill | Clipboard | Emoji | Theme | Voice Mic
        fun addToolBtn(label: String, highlighted: Boolean = false, onClick: () -> Unit) {
            val btn = TextView(this).apply {
                text = label
                textSize = 13f
                gravity = Gravity.CENTER
                setTextColor(if (highlighted) Color.WHITE else txtColor)
                setPadding(dp(12), dp(6), dp(12), dp(6))
                background = roundedBg(if (highlighted) accentBg else chipBg, 14)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { rightMargin = dp(8) }
                setOnClickListener { onClick() }
            }
            topBar.addView(btn)
        }

        addToolBtn(currentMode.shortLabel, true) { onModeCycle() }
        addToolBtn("📋", activePanel == ActivePanel.CLIPBOARD) {
            switchPanel(if (activePanel == ActivePanel.CLIPBOARD) ActivePanel.KEYS else ActivePanel.CLIPBOARD)
        }
        addToolBtn("😊", activePanel == ActivePanel.EMOJI) {
            switchPanel(if (activePanel == ActivePanel.EMOJI) ActivePanel.KEYS else ActivePanel.EMOJI)
        }
        addToolBtn(if (darkMode) "☀" else "🌙", false) {
            darkMode = !darkMode
            keyboardView.darkMode = darkMode
            applyThemeColors()
            refreshTopBar()
        }

        val spacer = View(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
        }
        topBar.addView(spacer)

        addToolBtn("🎤 Voice", activePanel == ActivePanel.VOICE) {
            if (activePanel == ActivePanel.VOICE) {
                stopRecordingAndCancel()
                switchPanel(ActivePanel.KEYS)
            } else {
                startOfflineVoice()
            }
        }
    }

    private fun applyThemeColors() {
        val bg = if (darkMode) Color.parseColor("#111318") else Color.parseColor("#E8EEF5")
        val barBg = if (darkMode) Color.parseColor("#161A22") else Color.parseColor("#EDF2F8")
        rootContainer.setBackgroundColor(bg)
        topBar.setBackgroundColor(barBg)
        clipboardPanel.setBackgroundColor(bg)
        emojiPanel.setBackgroundColor(bg)
        voicePanel.setBackgroundColor(bg)
        voiceStatusText.setTextColor(if (darkMode) Color.WHITE else Color.parseColor("#0F172A"))
    }

    private fun switchPanel(panel: ActivePanel) {
        activePanel = panel
        keyboardView.visibility = if (panel == ActivePanel.KEYS) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (panel == ActivePanel.CLIPBOARD) View.VISIBLE else View.GONE
        emojiPanel.visibility = if (panel == ActivePanel.EMOJI) View.VISIBLE else View.GONE
        voicePanel.visibility = if (panel == ActivePanel.VOICE) View.VISIBLE else View.GONE
        if (panel == ActivePanel.CLIPBOARD) refreshClipboardPanel()
        refreshTopBar()
    }

    // ---------------- Sub Panels (Clipboard, Emoji, Voice) ----------------

    private fun buildClipboardPanel() {
        clipboardList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
        }
        clipboardPanel = ScrollView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(268))
            addView(clipboardList)
        }
    }

    private fun refreshClipboardPanel() {
        clipboardList.removeAllViews()
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val cardBg = if (darkMode) Color.parseColor("#1E2430") else Color.WHITE

        if (clipHistory.isEmpty()) {
            val empty = TextView(this).apply {
                text = "Copy ကူးထားတဲ့ စာသားများ ဒီမှာ ပေါ်ပါမယ်။"
                setTextColor(Color.GRAY)
                gravity = Gravity.CENTER
                setPadding(dp(16), dp(40), dp(16), dp(40))
            }
            clipboardList.addView(empty)
            return
        }

        clipHistory.forEach { item ->
            val tv = TextView(this).apply {
                text = item
                maxLines = 2
                setTextColor(txtColor)
                textSize = 14f
                setPadding(dp(12), dp(10), dp(12), dp(10))
                background = roundedBg(cardBg, 10)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dp(8) }
                setOnClickListener {
                    currentInputConnection?.commitText(item, 1)
                    switchPanel(ActivePanel.KEYS)
                }
            }
            clipboardList.addView(tv)
        }
    }

    private fun buildEmojiPanel() {
        val emojis = listOf(
            "😀", "😂", "🤣", "😊", "😍", "🥰", "😘", "😎", "🤩", "🥳",
            "😅", "😢", "😭", "😤", "😡", "🤔", "🤗", "😴", "🤯", "🫠",
            "👍", "👎", "👌", "✌️", "🙏", "👏", "🔥", "✨", "💯", "🎉",
            "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍", "💔", "💖",
            "☕", "🍜", "🍚", "📱", "💻", "🎧", "⚡", "🌟", "🌈", "🇲🇲"
        )
        val grid = GridLayout(this).apply {
            columnCount = 8
            setPadding(dp(8), dp(8), dp(8), dp(8))
        }
        emojis.forEach { emo ->
            val tv = TextView(this).apply {
                text = emo
                textSize = 24f
                gravity = Gravity.CENTER
                setPadding(dp(6), dp(8), dp(6), dp(8))
                setOnClickListener { currentInputConnection?.commitText(emo, 1) }
            }
            grid.addView(tv)
        }
        emojiPanel = ScrollView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(268))
            addView(grid)
        }
    }

    private fun buildVoicePanel() {
        voiceStatusText = TextView(this).apply {
            text = "မြန်မာလို ပြောပါ..."
            textSize = 16f
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }
        voiceActionBtn = Button(this).apply {
            text = "ရပ်ပြီး စာထည့်မယ်"
            setTextColor(Color.WHITE)
            background = roundedBg(Color.parseColor("#EF4444"), 24)
            setPadding(dp(24), dp(12), dp(24), dp(12))
            setOnClickListener { stopAndTranscribe() }
        }
        voicePanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(268))
            addView(voiceStatusText)
            addView(voiceActionBtn)
        }
    }

    // ---------------- Keyboard Events ----------------

    override fun onTextKey(text: String) {
        val ic = currentInputConnection ?: return
        if (currentMode == KeyboardMode.MYAN && text.length == 1 && text[0].isLetter()) {
            composing.append(text)
            ic.setComposingText(composing.toString(), 1)
            lastSuggestions = MyanglishEngine.suggestMyanglish(composing.toString())
            refreshTopBar()
        } else if (currentMode == KeyboardMode.EN && text.length == 1 && text[0].isLetter()) {
            composing.append(text)
            ic.setComposingText(composing.toString(), 1)
            lastSuggestions = MyanglishEngine.suggestEnglish(composing.toString())
            refreshTopBar()
        } else {
            commitComposingTopIfMyan()
            ic.commitText(text, 1)
            refreshTopBar()
        }
    }

    override fun onSwipeComplete(matches: List<String>) {
        val ic = currentInputConnection ?: return
        if (matches.isEmpty()) return
        commitComposingRaw()
        val best = matches.first()
        val suffix = if (currentMode == KeyboardMode.EN) " " else ""
        ic.commitText(best + suffix, 1)
        lastSuggestions = matches
        refreshTopBar()
    }

    private fun commitSuggestion(cand: String) {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            composing.clear()
            val suffix = if (currentMode == KeyboardMode.EN) " " else ""
            ic.commitText(cand + suffix, 1)
        } else {
            ic.commitText(cand, 1)
        }
        lastSuggestions = emptyList()
        refreshTopBar()
    }

    private fun commitComposingTopIfMyan() {
        val ic = currentInputConnection ?: return
        if (composing.isEmpty()) return
        val chosen = if (currentMode == KeyboardMode.MYAN && lastSuggestions.isNotEmpty()) {
            lastSuggestions.first()
        } else {
            composing.toString()
        }
        composing.clear()
        lastSuggestions = emptyList()
        ic.commitText(chosen, 1)
    }

    private fun commitComposingRaw() {
        if (composing.isEmpty()) return
        currentInputConnection?.commitText(composing.toString(), 1)
        composing.clear()
        lastSuggestions = emptyList()
    }

    override fun onSpace() {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            commitComposingTopIfMyan()
            if (currentMode == KeyboardMode.EN) ic.commitText(" ", 1)
        } else {
            ic.commitText(" ", 1)
        }
        refreshTopBar()
    }

    override fun onEnter() {
        val ic = currentInputConnection ?: return
        commitComposingTopIfMyan()
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
        refreshTopBar()
    }

    override fun onDeleteChar() {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            composing.deleteCharAt(composing.length - 1)
            if (composing.isEmpty()) {
                ic.setComposingText("", 1)
                lastSuggestions = emptyList()
            } else {
                ic.setComposingText(composing.toString(), 1)
                lastSuggestions = if (currentMode == KeyboardMode.MYAN) {
                    MyanglishEngine.suggestMyanglish(composing.toString())
                } else {
                    MyanglishEngine.suggestEnglish(composing.toString())
                }
            }
            refreshTopBar()
        } else {
            ic.deleteSurroundingText(1, 0)
        }
    }

    override fun onDeleteWord() {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            composing.clear()
            lastSuggestions = emptyList()
            ic.setComposingText("", 1)
            refreshTopBar()
            return
        }
        val before = ic.getTextBeforeCursor(40, 0)?.toString() ?: return
        if (before.isEmpty()) return
        var count = 0
        var i = before.length - 1
        while (i >= 0 && before[i].isWhitespace()) { count++; i-- }
        while (i >= 0 && !before[i].isWhitespace()) { count++; i-- }
        ic.deleteSurroundingText(count.coerceAtLeast(1), 0)
    }

    override fun onModeCycle() {
        commitComposingRaw()
        currentMode = when (currentMode) {
            KeyboardMode.MYAN -> KeyboardMode.MM
            KeyboardMode.MM -> KeyboardMode.EN
            KeyboardMode.EN -> KeyboardMode.MYAN
        }
        keyboardView.mode = currentMode
        refreshTopBar()
    }

    override fun onMoveCursor(delta: Int) {
        val ic = currentInputConnection ?: return
        commitComposingRaw()
        val key = if (delta > 0) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
        repeat(kotlin.math.abs(delta).coerceAtMost(5)) {
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, key))
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, key))
        }
    }

    // ---------------- Offline Myanmar Voice Typing ----------------

    private val pcmBuffer = ArrayList<Short>()

    @SuppressLint("MissingPermission")
    private fun startOfflineVoice() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (!granted) {
            Toast.makeText(this, "Mic ခွင့်ပြုချက် အရင်ပေးပါ", Toast.LENGTH_SHORT).show()
            val intent = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
            return
        }

        unloadHandler.removeCallbacks(unloadRunnable)
        switchPanel(ActivePanel.VOICE)
        voiceStatusText.text = "🎤 နားထောင်နေပါတယ်... မြန်မာလို ပြောပါ"
        voiceActionBtn.text = "ရပ်ပြီး စာထည့်မယ်"
        voiceActionBtn.isEnabled = true

        synchronized(pcmBuffer) { pcmBuffer.clear() }
        isRecording = true

        // Preload ONNX model in background while user speaks
        serviceScope.launch(Dispatchers.IO) {
            try {
                asrEngine.ensureLoaded()
            } catch (_: Exception) {
            }
        }

        recordingJob = serviceScope.launch(Dispatchers.IO) {
            val sr = 16000
            val minBuf = AudioRecord.getMinBufferSize(
                sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
            ).coerceAtLeast(3200)
            val recorder = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                sr,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                minBuf * 2
            )
            val chunk = ShortArray(1600)
            try {
                recorder.startRecording()
                while (isActive && isRecording) {
                    val read = recorder.read(chunk, 0, chunk.size)
                    if (read > 0) {
                        synchronized(pcmBuffer) {
                            for (i in 0 until read) pcmBuffer.add(chunk[i])
                            // Cap at 20 seconds to keep RAM safe
                            if (pcmBuffer.size > sr * 20) isRecording = false
                        }
                    }
                }
            } finally {
                try {
                    recorder.stop()
                    recorder.release()
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun stopAndTranscribe() {
        if (!isRecording) return
        isRecording = false
        voiceActionBtn.isEnabled = false
        voiceStatusText.text = "⏳ မြန်မာစာ ပြောင်းနေပါတယ်..."

        serviceScope.launch {
            recordingJob?.join()
            val samples = synchronized(pcmBuffer) { pcmBuffer.toShortArray() }
            val result = withContext(Dispatchers.IO) {
                try {
                    asrEngine.transcribe(samples)
                } catch (e: Exception) {
                    "ERROR:${e.message}"
                }
            }

            if (result.startsWith("ERROR:")) {
                voiceStatusText.text = "အသံပြောင်းမရပါ (${result.removePrefix("ERROR:")})"
                voiceActionBtn.isEnabled = true
                voiceActionBtn.text = "ပြန်ပိတ်မယ်"
            } else {
                if (result.isNotBlank()) {
                    currentInputConnection?.commitText(result, 1)
                }
                switchPanel(ActivePanel.KEYS)
            }
            // Unload ONNX model after 2 minutes of idle time to save RAM
            unloadHandler.postDelayed(unloadRunnable, 120_000L)
        }
    }

    private fun stopRecordingAndCancel() {
        isRecording = false
        recordingJob?.cancel()
        recordingJob = null
    }

    private fun roundedBg(color: Int, radiusDp: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radiusDp).toFloat()
    }
}
''',

    "app/src/main/java/com/myanglish/board/MainActivity.kt": r'''
package com.myanglish.board

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 72, 48, 48)
        }

        val title = TextView(this).apply {
            text = "MyanglishBoard"
            textSize = 26f
            setTextColor(Color.parseColor("#3B82F6"))
        }

        val subtitle = TextView(this).apply {
            text = "EN • မြန်မာ • Myanglish (Tap + Swipe) • Offline Voice"
            textSize = 14f
            setPadding(0, 8, 0, 36)
        }

        fun makeBtn(label: String, onClick: () -> Unit): Button {
            return Button(this).apply {
                text = label
                isAllCaps = false
                setOnClickListener { onClick() }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = 24 }
            }
        }

        val btnEnable = makeBtn("၁။ Keyboard ကို ဖွင့်မယ် (Enable IME)") {
            startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
        }

        val btnSelect = makeBtn("၂။ MyanglishBoard ကို ရွေးမယ် (Select IME)") {
            val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
            imm.showInputMethodPicker()
        }

        val btnMic = makeBtn("၃။ Offline Voice အတွက် Mic ခွင့်ပြုချက်ပေးမယ်") {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED
            ) {
                ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 100)
            } else {
                Toast.makeText(this, "Mic ခွင့်ပြုချက် ပေးပြီးသားပါ", Toast.LENGTH_SHORT).show()
            }
        }

        val testBox = EditText(this).apply {
            hint = "ဒီမှာ နှိပ်ပြီး Myanglish (ဥပမာ- mingalarpar, naykaunglar) စမ်းရိုက်/ဆွဲ ကြည့်ပါ..."
            minLines = 4
            setPadding(24, 24, 24, 24)
        }

        root.addView(title)
        root.addView(subtitle)
        root.addView(btnEnable)
        root.addView(btnSelect)
        root.addView(btnMic)
        root.addView(testBox)

        setContentView(ScrollView(this).apply { addView(root) })
    }
}
'''
}


def main():
    print(">>> Generating MyanglishBoard Android project...")
    for path, content in FILES.items():
        write_file(path, content)
    export_myanmar_asr()
    print(">>> Done! Ready for Gradle build.")


if __name__ == "__main__":
    main()
  
