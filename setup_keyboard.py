import inspect
import json
import os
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

    orig_cwd = os.getcwd()
    hf_dir = os.path.abspath("hf_myanmar_asr")
    snapshot_download(repo_id="freococo/myanmar_asr", local_dir=hf_dir)
    if hf_dir not in sys.path:
        sys.path.insert(0, hf_dir)

    assets_dir = os.path.abspath(os.path.join("app", "src", "main", "assets", "asr"))
    os.makedirs(assets_dir, exist_ok=True)

    with open(os.path.join(hf_dir, "vocab.json"), "r", encoding="utf-8") as f:
        raw_vocab = json.load(f)

    if isinstance(raw_vocab, list):
        vocab_list = [str(x) for x in raw_vocab]
    elif isinstance(raw_vocab, dict):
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

    with open(os.path.join(hf_dir, "cmvn.json"), "r", encoding="utf-8") as f:
        cmvn = json.load(f)

    raw_mean = cmvn.get("mean") if cmvn.get("mean") is not None else cmvn.get("means")
    if raw_mean is None:
        raw_mean = [0.0] * 80
    mean = [float(x) for x in np.array(raw_mean, dtype=np.float32).flatten().tolist()]

    if cmvn.get("std") is not None:
        raw_std = np.array(cmvn["std"], dtype=np.float32).flatten().tolist()
        std = [float(x) if abs(float(x)) > 1e-8 else 1.0 for x in raw_std]
    elif cmvn.get("inv_std") is not None:
        raw_inv = np.array(cmvn["inv_std"], dtype=np.float32).flatten().tolist()
        std = [1.0 / max(abs(float(v)), 1e-8) for v in raw_inv]
    elif cmvn.get("var") is not None:
        raw_var = np.array(cmvn["var"], dtype=np.float32).flatten().tolist()
        std = [float(np.sqrt(max(float(v), 1e-8))) for v in raw_var]
    else:
        std = [1.0] * len(mean)

    prep_path = os.path.join(hf_dir, "preprocessor_config.json")
    prep = {}
    if os.path.exists(prep_path):
        with open(prep_path, "r", encoding="utf-8") as f:
            prep = json.load(f)

    sample_rate = int(next((v for v in (prep.get("sampling_rate"), prep.get("sample_rate")) if v is not None), 16000))
    n_mels = int(next((v for v in (prep.get("n_mels"), prep.get("feature_size")) if v is not None), len(mean)))
    n_fft = int(next((v for v in (prep.get("n_fft"),) if v is not None), 400))
    win_length = int(next((v for v in (prep.get("win_length"),) if v is not None), n_fft))
    hop_length = int(next((v for v in (prep.get("hop_length"),) if v is not None), 160))
    fmin = float(next((v for v in (prep.get("fmin"), prep.get("f_min")) if v is not None), 0.0))
    fmax = float(next((v for v in (prep.get("fmax"), prep.get("f_max")) if v is not None), sample_rate / 2.0))

    transcribe_src = ""
    transcribe_path = os.path.join(hf_dir, "transcribe.py")
    if os.path.exists(transcribe_path):
        with open(transcribe_path, "r", encoding="utf-8") as f:
            transcribe_src = f.read()

    use_htk = "htk=True" in transcribe_src or "kaldi" in transcribe_src.lower()
    use_log10 = "log10" in transcribe_src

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

    print(">>> Loading PyTorch Conformer model...")
    os.chdir(hf_dir)
    try:
        import transcribe
        asr_obj = transcribe.BurmeseASR(device="cpu")
    finally:
        os.chdir(orig_cwd)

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
    export_kwargs = dict(
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {1: "time"}, "logits": {1: "out_time"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_x,), fp32_onnx, **export_kwargs)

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
# ANDROID PROJECT FILES (v2.1)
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
        versionCode = 3
        versionName = "2.1"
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
    <uses-permission android:name="android.permission.INTERNET" />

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
    val code: Int = 0,
    val hint: String = "",
    val longPress: List<String> = emptyList()
)

object KeyCodes {
    const val SHIFT = -1
    const val DELETE = -2
    const val SYMBOLS = -3
    const val MODE = -4
    const val SPACE = -5
    const val ENTER = -6
}
''',

    "app/src/main/java/com/myanglish/board/KeyboardLayouts.kt": r'''
package com.myanglish.board

object KeyboardLayouts {

    private val qwertyRow1 = listOf(
        KeySpec("q", "q", "Q", "Q", hint = "1", longPress = listOf("1")),
        KeySpec("w", "w", "W", "W", hint = "2", longPress = listOf("2")),
        KeySpec("e", "e", "E", "E", hint = "3", longPress = listOf("3")),
        KeySpec("r", "r", "R", "R", hint = "4", longPress = listOf("4")),
        KeySpec("t", "t", "T", "T", hint = "5", longPress = listOf("5")),
        KeySpec("y", "y", "Y", "Y", hint = "6", longPress = listOf("6")),
        KeySpec("u", "u", "U", "U", hint = "7", longPress = listOf("7")),
        KeySpec("i", "i", "I", "I", hint = "8", longPress = listOf("8")),
        KeySpec("o", "o", "O", "O", hint = "9", longPress = listOf("9")),
        KeySpec("p", "p", "P", "P", hint = "0", longPress = listOf("0"))
    )

    private val qwertyRow2 = listOf(
        KeySpec("a", "a", "A", "A", hint = "@", longPress = listOf("@")),
        KeySpec("s", "s", "S", "S", hint = "#", longPress = listOf("#")),
        KeySpec("d", "d", "D", "D", hint = "$", longPress = listOf("$")),
        KeySpec("f", "f", "F", "F", hint = "_", longPress = listOf("_")),
        KeySpec("g", "g", "G", "G", hint = "&", longPress = listOf("&")),
        KeySpec("h", "h", "H", "H", hint = "-", longPress = listOf("-")),
        KeySpec("j", "j", "J", "J", hint = "+", longPress = listOf("+")),
        KeySpec("k", "k", "K", "K", hint = "(", longPress = listOf("(")),
        KeySpec("l", "l", "L", "L", hint = ")", longPress = listOf(")"))
    )

    private val qwertyRow3 = listOf(
        KeySpec("⇧", "", "⇪", "", 1.45f, KeyCodes.SHIFT),
        KeySpec("z", "z", "Z", "Z", hint = "*", longPress = listOf("*")),
        KeySpec("x", "x", "X", "X", hint = "\"", longPress = listOf("\"")),
        KeySpec("c", "c", "C", "C", hint = "'", longPress = listOf("'")),
        KeySpec("v", "v", "V", "V", hint = ":", longPress = listOf(":")),
        KeySpec("b", "b", "B", "B", hint = ";", longPress = listOf(";")),
        KeySpec("n", "n", "N", "N", hint = "!", longPress = listOf("!")),
        KeySpec("m", "m", "M", "M", hint = "?", longPress = listOf("?")),
        KeySpec("⌫", "", "⌫", "", 1.45f, KeyCodes.DELETE)
    )

    val englishRows = listOf(
        qwertyRow1,
        qwertyRow2,
        qwertyRow3,
        listOf(
            KeySpec("?123", "", "ABC", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec(",", ",", ",", ",", 0.9f, hint = ";", longPress = listOf(",", ";", ":", "(")),
            KeySpec("Space", " ", "Space", " ", 4.1f, KeyCodes.SPACE),
            KeySpec(".", ".", ".", ".", 0.9f, hint = "?", longPress = listOf(".", "?", "!", ",", "'", "\"")),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    val myanglishRows = listOf(
        qwertyRow1,
        qwertyRow2,
        qwertyRow3,
        listOf(
            KeySpec("?123", "", "ABC", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec("၊", "၊ ", ",", ",", 0.9f, hint = ",", longPress = listOf("၊ ", ",", ";")),
            KeySpec("Space", " ", "Space", " ", 4.1f, KeyCodes.SPACE),
            KeySpec("။", "။ ", ".", ".", 0.9f, hint = ".", longPress = listOf("။ ", ".", "?", "!", "၊ ")),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    // Computer Pyidaungsu / Myanmar3 Layout + Gboard-style Long-Press Popups
    val myanmarRows = listOf(
        listOf(
            KeySpec("ဆ", "ဆ", "ဈ", "ဈ", hint = "၁", longPress = listOf("၁", "ဈ", "1")),
            KeySpec("တ", "တ", "ဝ", "ဝ", hint = "၂", longPress = listOf("၂", "ဝ", "2")),
            KeySpec("န", "န", "ဣ", "ဣ", hint = "၃", longPress = listOf("၃", "ဣ", "3")),
            KeySpec("မ", "မ", "၎", "၎", hint = "၄", longPress = listOf("၄", "၎", "4")),
            KeySpec("အ", "အ", "ဤ", "ဤ", hint = "၅", longPress = listOf("၅", "ဤ", "5")),
            KeySpec("ပ", "ပ", "၌", "၌", hint = "၆", longPress = listOf("၆", "၌", "6")),
            KeySpec("က", "က", "ဥ", "ဥ", hint = "၇", longPress = listOf("၇", "ဥ", "7")),
            KeySpec("င", "င", "၍", "၍", hint = "၈", longPress = listOf("၈", "၍", "8")),
            KeySpec("သ", "သ", "ဿ", "ဿ", hint = "၉", longPress = listOf("၉", "ဿ", "9")),
            KeySpec("စ", "စ", "ဏ", "ဏ", hint = "၀", longPress = listOf("၀", "ဏ", "0")),
            KeySpec("ဟ", "ဟ", "ဧ", "ဧ", hint = "ဧ", longPress = listOf("ဧ", "ဪ", "ဩ"))
        ),
        listOf(
            KeySpec("ေ", "ေ", "ဗ", "ဗ", hint = "ဗ", longPress = listOf("ဗ")),
            KeySpec("ျ", "ျ", "ှ", "ှ", hint = "ှ", longPress = listOf("ှ")),
            KeySpec("ိ", "ိ", "ီ", "ီ", hint = "ီ", longPress = listOf("ီ")),
            KeySpec("်", "်", "္", "္", hint = "္", longPress = listOf("္")),
            KeySpec("ါ", "ါ", "ွ", "ွ", hint = "ွ", longPress = listOf("ွ")),
            KeySpec("့", "့", "ံ", "ံ", hint = "ံ", longPress = listOf("ံ")),
            KeySpec("ြ", "ြ", "ဲ", "ဲ", hint = "ဲ", longPress = listOf("ဲ")),
            KeySpec("ု", "ု", "ဒ", "ဒ", hint = "ဒ", longPress = listOf("ဒ")),
            KeySpec("ူ", "ူ", "ဓ", "ဓ", hint = "ဓ", longPress = listOf("ဓ")),
            KeySpec("း", "း", "ဂ", "ဂ", hint = "ဂ", longPress = listOf("ဂ"))
        ),
        listOf(
            KeySpec("⇧", "", "⇪", "", 1.25f, KeyCodes.SHIFT),
            KeySpec("ဖ", "ဖ", "ဇ", "ဇ", hint = "ဇ", longPress = listOf("ဇ")),
            KeySpec("ထ", "ထ", "ဌ", "ဌ", hint = "ဌ", longPress = listOf("ဌ", "ဋ")),
            KeySpec("ခ", "ခ", "ဃ", "ဃ", hint = "ဃ", longPress = listOf("ဃ")),
            KeySpec("လ", "လ", "ဠ", "ဠ", hint = "ဠ", longPress = listOf("ဠ")),
            KeySpec("ဘ", "ဘ", "ဍ", "ဍ", hint = "ဍ", longPress = listOf("ဍ", "ဎ")),
            KeySpec("ည", "ည", "ဉ", "ဉ", hint = "ဉ", longPress = listOf("ဉ")),
            KeySpec("ာ", "ာ", "ဦ", "ဦ", hint = "ဦ", longPress = listOf("ဦ")),
            KeySpec("ယ", "ယ", "ဩ", "ဩ", hint = "ဩ", longPress = listOf("ဩ", "ဪ")),
            KeySpec("ရ", "ရ", "၏", "၏", hint = "၏", longPress = listOf("၏")),
            KeySpec("⌫", "", "⌫", "", 1.25f, KeyCodes.DELETE)
        ),
        listOf(
            KeySpec("?123", "", "ကခ", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec("၊", "၊ ", "၏", "၏", 0.9f, hint = ",", longPress = listOf("၊ ", ",", "၏")),
            KeySpec("မြန်မာ", " ", "မြန်မာ", " ", 4.1f, KeyCodes.SPACE),
            KeySpec("။", "။ ", "?", "?", 0.9f, hint = ".", longPress = listOf("။ ", ".", "?", "!")),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    val symbolRows = listOf(
        listOf(
            KeySpec("1", "1", "၁", "၁", hint = "၁", longPress = listOf("၁", "1")),
            KeySpec("2", "2", "၂", "၂", hint = "၂", longPress = listOf("၂", "2")),
            KeySpec("3", "3", "၃", "၃", hint = "၃", longPress = listOf("၃", "3")),
            KeySpec("4", "4", "၄", "၄", hint = "၄", longPress = listOf("၄", "4")),
            KeySpec("5", "5", "၅", "၅", hint = "၅", longPress = listOf("၅", "5")),
            KeySpec("6", "6", "၆", "၆", hint = "၆", longPress = listOf("၆", "6")),
            KeySpec("7", "7", "၇", "၇", hint = "၇", longPress = listOf("၇", "7")),
            KeySpec("8", "8", "၈", "၈", hint = "၈", longPress = listOf("၈", "8")),
            KeySpec("9", "9", "၉", "၉", hint = "၉", longPress = listOf("၉", "9")),
            KeySpec("0", "0", "၀", "၀", hint = "၀", longPress = listOf("၀", "0"))
        ),
        listOf("@", "#", "$", "_", "&", "-", "+", "(", ")", "/").map { KeySpec(it) },
        listOf(
            KeySpec("၁၂၃", "", "123", "", 1.45f, KeyCodes.SHIFT),
            KeySpec("*", "*", "%", "%"),
            KeySpec("\"", "\"", "~", "~"),
            KeySpec("'", "'", "`", "`"),
            KeySpec(":", ":", "[", "["),
            KeySpec(";", ";", "]", "]"),
            KeySpec("!", "!", "{", "{"),
            KeySpec("?", "?", "}", "}"),
            KeySpec("⌫", "", "⌫", "", 1.45f, KeyCodes.DELETE)
        ),
        listOf(
            KeySpec("ABC", "", "ABC", "", 1.35f, KeyCodes.SYMBOLS),
            KeySpec("🌐", "", "🌐", "", 1.1f, KeyCodes.MODE),
            KeySpec("၊", "၊ ", ",", ",", 0.9f, longPress = listOf("၊ ", ",")),
            KeySpec("Space", " ", "Space", " ", 4.1f, KeyCodes.SPACE),
            KeySpec("။", "။ ", ".", ".", 0.9f, longPress = listOf("။ ", ".")),
            KeySpec("↵", "\n", "↵", "\n", 1.55f, KeyCodes.ENTER)
        )
    )

    val numberPadRows = listOf(
        listOf(
            KeySpec("1", "1", "1", "1"),
            KeySpec("2", "2", "2", "2"),
            KeySpec("3", "3", "3", "3"),
            KeySpec("-", "-", "-", "-", hint = "/", longPress = listOf("-", "/", "_"))
        ),
        listOf(
            KeySpec("4", "4", "4", "4"),
            KeySpec("5", "5", "5", "5"),
            KeySpec("6", "6", "6", "6"),
            KeySpec("+", "+", "+", "+", hint = "*", longPress = listOf("+", "*", "="))
        ),
        listOf(
            KeySpec("7", "7", "7", "7"),
            KeySpec("8", "8", "8", "8"),
            KeySpec("9", "9", "9", "9"),
            KeySpec("⌫", "", "⌫", "", 1f, KeyCodes.DELETE)
        ),
        listOf(
            KeySpec("*", "*", "*", "*", hint = "#", longPress = listOf("*", "#", "(", ")")),
            KeySpec("0", "0", "0", "0", hint = "+", longPress = listOf("0", "+")),
            KeySpec(".", ".", ".", ".", hint = ",", longPress = listOf(".", ",", ":")),
            KeySpec("↵", "\n", "↵", "\n", 1f, KeyCodes.ENTER)
        )
    )

    fun getRows(mode: KeyboardMode, symbolsMode: Boolean, isNumberPad: Boolean): List<List<KeySpec>> {
        if (isNumberPad) return numberPadRows
        if (symbolsMode) return symbolRows
        return when (mode) {
            KeyboardMode.MM -> myanmarRows
            KeyboardMode.EN -> englishRows
            KeyboardMode.MYAN -> myanglishRows
        }
    }
}
''',

    "app/src/main/java/com/myanglish/board/MyanglishEngine.kt": r'''
package com.myanglish.board

import android.content.Context
import org.json.JSONObject

object MyanglishEngine {

    private const val PREF_NAME = "myanglish_prefs"
    private const val KEY_USER_DICT = "user_myanglish_dict"

    val userDict = LinkedHashMap<String, String>()

    fun loadUserDict(context: Context) {
        val raw = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_USER_DICT, null) ?: return
        try {
            val obj = JSONObject(raw)
            userDict.clear()
            val it = obj.keys()
            while (it.hasNext()) {
                val k = it.next()
                userDict[k] = obj.getString(k)
            }
        } catch (_: Exception) {
        }
    }

    fun learn(context: Context, roman: String, myanmar: String) {
        val k = roman.lowercase().trim()
        val v = myanmar.trim()
        if (k.length < 2 || v.isEmpty() || k == v.lowercase()) return
        if (!v.any { it in '\u1000'..'\u109F' }) return
        userDict[k] = v
        try {
            val obj = JSONObject()
            val recent = userDict.entries.toList().takeLast(500)
            for (entry in recent) {
                obj.put(entry.key, entry.value)
            }
            context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
                .edit().putString(KEY_USER_DICT, obj.toString()).apply()
        } catch (_: Exception) {
        }
    }

    private val clauseEndings = setOf(
        "တယ်", "ဘူး", "လား", "လဲ", "ပြီ", "မယ်", "ပါ", "ဗျ", "ဗျာ", "ရှင်",
        "တော့", "ပေမဲ့", "ဆိုတော့", "လို့", "နော်", "ကွာ", "ဟာ", "လေ", "ပေါ့", "ဦး"
    )

    fun shouldAddTrailingSpace(mmText: String): Boolean {
        val t = mmText.trim()
        return clauseEndings.any { t.endsWith(it) }
    }

    val myanglishDict: Map<String, List<String>> = linkedMapOf(
        "mingalarpar" to listOf("မင်္ဂလာပါ"),
        "mingalarba" to listOf("မင်္ဂလာပါ"),
        "mglp" to listOf("မင်္ဂလာပါ"),
        "naykaunglar" to listOf("နေကောင်းလား"),
        "naykaungl" to listOf("နေကောင်းလား"),
        "naykaung" to listOf("နေကောင်း", "နေကောင်းတယ်"),
        "naykaungtl" to listOf("နေကောင်းတယ်"),
        "naykaungtal" to listOf("နေကောင်းတယ်"),
        "kaung" to listOf("ကောင်း"),
        "kaungtl" to listOf("ကောင်းတယ်"),
        "kaungtal" to listOf("ကောင်းတယ်"),
        "kaungbu" to listOf("ကောင်းဘူး"),
        "makaungbu" to listOf("မကောင်းဘူး"),
        "sarpyilar" to listOf("စားပြီးလား", "စားပြီးပြီလား"),
        "sarpyipilar" to listOf("စားပြီးပြီလား"),
        "sarpyip" to listOf("စားပြီးပြီ"),
        "sarpyi" to listOf("စားပြီး"),
        "sar" to listOf("စား", "စာ"),
        "bll" to listOf("ဘယ်လိုလဲ", "ဘာလုပ်လဲ"),
        "bl" to listOf("ဘယ်လို", "ဘာလဲ"),
        "ballo" to listOf("ဘယ်လို"),
        "ballolae" to listOf("ဘယ်လိုလဲ"),
        "balloll" to listOf("ဘယ်လိုလဲ"),
        "barlae" to listOf("ဘာလဲ"),
        "barll" to listOf("ဘာလဲ"),
        "bar" to listOf("ဘာ"),
        "barlote" to listOf("ဘာလုပ်"),
        "barlotenayll" to listOf("ဘာလုပ်နေလဲ"),
        "barlotenaylar" to listOf("ဘာလုပ်နေလဲ"),
        "barlotel" to listOf("ဘာလုပ်နေလဲ"),
        "barpyaw" to listOf("ဘာပြော"),
        "barphit" to listOf("ဘာဖြစ်"),
        "barphitlo" to listOf("ဘာဖြစ်လို့"),
        "barphitll" to listOf("ဘာဖြစ်လဲ"),
        "bal" to listOf("ဘယ်"),
        "balmha" to listOf("ဘယ်မှာ"),
        "balmar" to listOf("ဘယ်မှာ"),
        "balhma" to listOf("ဘယ်မှာ"),
        "balthwar" to listOf("ဘယ်သွား"),
        "baltaw" to listOf("ဘယ်တော့"),
        "balthu" to listOf("ဘယ်သူ"),
        "balaut" to listOf("ဘယ်လောက်"),
        "balauk" to listOf("ဘယ်လောက်"),
        "hote" to listOf("ဟုတ်"),
        "hotetl" to listOf("ဟုတ်တယ်"),
        "hotetal" to listOf("ဟုတ်တယ်"),
        "htl" to listOf("ဟုတ်တယ်"),
        "hotekae" to listOf("ဟုတ်ကဲ့"),
        "hoteke" to listOf("ဟုတ်ကဲ့"),
        "hk" to listOf("ဟုတ်ကဲ့"),
        "hotelar" to listOf("ဟုတ်လား"),
        "mahote" to listOf("မဟုတ်"),
        "mahotebu" to listOf("မဟုတ်ဘူး"),
        "mhotebuu" to listOf("မဟုတ်ဘူး"),
        "mhb" to listOf("မဟုတ်ဘူး"),
        "kyayzu" to listOf("ကျေးဇူး", "ကျေးဇူးပါ"),
        "kyayzupar" to listOf("ကျေးဇူးပါ"),
        "kyayzutin" to listOf("ကျေးဇူးတင်"),
        "kzp" to listOf("ကျေးဇူးပါ"),
        "taungpan" to listOf("တောင်းပန်"),
        "sry" to listOf("ဆောရီး"),
        "sorry" to listOf("ဆောရီး"),
        "aww" to listOf("ဪ"),
        "aw" to listOf("ဪ"),
        "ayy" to listOf("အေး"),
        "aye" to listOf("အေး"),
        "ayepar" to listOf("အေးပါ"),
        "ayesay" to listOf("အေးဆေး"),
        "inn" to listOf("အင်း"),
        "in" to listOf("အင်း"),
        "par" to listOf("ပါ"),
        "pr" to listOf("ပါ"),
        "ba" to listOf("ပါ", "ဘာ"),
        "bya" to listOf("ဗျ"),
        "byar" to listOf("ဗျာ"),
        "shin" to listOf("ရှင်", "ရှင်း", "ရှင့်"),
        "khinbya" to listOf("ခင်ဗျာ"),
        "khinbyar" to listOf("ခင်ဗျာ"),
        "naw" to listOf("နော်"),
        "kwar" to listOf("ကွာ"),
        "kwa" to listOf("ကွာ"),
        "lay" to listOf("လေး", "လေ"),
        "poh" to listOf("ပေါ့", "ပို့"),
        "paw" to listOf("ပေါ့", "ပေါ်"),
        "har" to listOf("ဟာ"),
        "ha" to listOf("ဟာ"),
        "nga" to listOf("ငါ"),
        "ngar" to listOf("ငါ", "ငါး"),
        "ngr" to listOf("ငါ"),
        "ngako" to listOf("ငါ့ကို"),
        "ngak" to listOf("ငါက"),
        "ngaka" to listOf("ငါက"),
        "min" to listOf("မင်း"),
        "minko" to listOf("မင်းကို"),
        "nin" to listOf("နင်"),
        "ninko" to listOf("နင့်ကို"),
        "thu" to listOf("သူ"),
        "thuko" to listOf("သူ့ကို"),
        "thudoh" to listOf("သူတို့"),
        "thutoe" to listOf("သူတို့"),
        "kyaw" to listOf("ကျွန်တော်", "ကျော်"),
        "kyuntaw" to listOf("ကျွန်တော်"),
        "knt" to listOf("ကျွန်တော်"),
        "kyunma" to listOf("ကျွန်မ"),
        "knm" to listOf("ကျွန်မ"),
        "ko" to listOf("ကို", "ကိုယ်"),
        "koe" to listOf("ကို", "ကိုယ်", "ကိုး"),
        "koko" to listOf("ကိုကို"),
        "mama" to listOf("မမ"),
        "nyilay" to listOf("ညီလေး"),
        "nyima" to listOf("ညီမ"),
        "ako" to listOf("အစ်ကို"),
        "ama" to listOf("အစ်မ"),
        "aphay" to listOf("အဖေ"),
        "amay" to listOf("အမေ"),
        "lu" to listOf("လူ"),
        "luu" to listOf("လူ"),
        "lutwy" to listOf("လူတွေ"),
        "thangaychin" to listOf("သူငယ်ချင်း"),
        "sngc" to listOf("သူငယ်ချင်း"),
        "sayar" to listOf("ဆရာ"),
        "sayama" to listOf("ဆရာမ"),
        "doh" to listOf("တို့"),
        "toe" to listOf("တို့", "တိုး", "တို"),
        "koy" to listOf("ကိုယ်"),
        "koykoy" to listOf("ကိုယ့်ကိုယ်"),
        "koytine" to listOf("ကိုယ်တိုင်"),
        "ka" to listOf("က"),
        "k" to listOf("က"),
        "nae" to listOf("နဲ့", "နည်း"),
        "ne" to listOf("နဲ့", "နေ"),
        "nk" to listOf("နဲ့"),
        "nay" to listOf("နေ"),
        "mha" to listOf("မှာ"),
        "mar" to listOf("မှာ"),
        "hma" to listOf("မှာ"),
        "mr" to listOf("မှာ"),
        "tal" to listOf("တယ်"),
        "tl" to listOf("တယ်"),
        "tel" to listOf("တယ်"),
        "tr" to listOf("တာ"),
        "tar" to listOf("တာ"),
        "ta" to listOf("တာ", "တ"),
        "mal" to listOf("မယ်"),
        "ml" to listOf("မယ်"),
        "mel" to listOf("မယ်"),
        "m" to listOf("မယ်", "မ"),
        "buu" to listOf("ဘူး"),
        "bu" to listOf("ဘူး"),
        "boo" to listOf("ဘူး"),
        "lar" to listOf("လား", "လာ"),
        "lr" to listOf("လား", "လာ"),
        "la" to listOf("လား", "လာ", "လ"),
        "lae" to listOf("လဲ", "လည်း"),
        "ll" to listOf("လဲ", "လည်း"),
        "le" to listOf("လဲ", "လည်း"),
        "lo" to listOf("လို့", "လို"),
        "loh" to listOf("လို့"),
        "loe" to listOf("လို့", "လို"),
        "pyi" to listOf("ပြီး", "ပြီ", "ပြည့်"),
        "pyee" to listOf("ပြီး", "ပြီ"),
        "pi" to listOf("ပြီး", "ပြီ"),
        "pee" to listOf("ပြီး", "ပြီ"),
        "p" to listOf("ပြီ", "ပြီး"),
        "pyip" to listOf("ပြီးပြီ"),
        "pyitaw" to listOf("ပြီးတော့"),
        "twy" to listOf("တွေ"),
        "tway" to listOf("တွေ"),
        "twae" to listOf("တွေ", "တွေ့", "တွဲ"),
        "twe" to listOf("တွေ"),
        "khae" to listOf("ခဲ့"),
        "ke" to listOf("ခဲ့"),
        "khe" to listOf("ခဲ့"),
        "lite" to listOf("လိုက်"),
        "lyk" to listOf("လိုက်"),
        "laik" to listOf("လိုက်"),
        "pay" to listOf("ပေး"),
        "pae" to listOf("ပဲ", "ပေး"),
        "pl" to listOf("ပဲ"),
        "pel" to listOf("ပဲ"),
        "pe" to listOf("ပဲ", "ပေး"),
        "ya" to listOf("ရ"),
        "yatl" to listOf("ရတယ်"),
        "yatal" to listOf("ရတယ်"),
        "yamal" to listOf("ရမယ်"),
        "yaml" to listOf("ရမယ်"),
        "mayabu" to listOf("မရဘူး"),
        "mrybu" to listOf("မရဘူး"),
        "ma" to listOf("မ"),
        "naing" to listOf("နိုင်"),
        "nine" to listOf("နိုင်"),
        "manaingbu" to listOf("မနိုင်ဘူး"),
        "chin" to listOf("ချင်", "ခြင်း"),
        "chintl" to listOf("ချင်တယ်"),
        "thay" to listOf("သေး"),
        "thae" to listOf("သေး", "ထဲ"),
        "htae" to listOf("ထဲ", "ထည့်"),
        "hte" to listOf("ထဲ"),
        "htemha" to listOf("ထဲမှာ"),
        "apaw" to listOf("အပေါ်"),
        "auk" to listOf("အောက်"),
        "shae" to listOf("ရှေ့", "ရှည်"),
        "nauk" to listOf("နောက်"),
        "naung" to listOf("နောက်"),
        "naut" to listOf("နောက်"),
        "atwet" to listOf("အတွက်"),
        "twet" to listOf("အတွက်", "တွက်"),
        "so" to listOf("ဆို"),
        "sotaw" to listOf("ဆိုတော့"),
        "soyin" to listOf("ဆိုရင်"),
        "sorin" to listOf("ဆိုရင်"),
        "yin" to listOf("ရင်"),
        "rin" to listOf("ရင်"),
        "darpaymae" to listOf("ဒါပေမဲ့"),
        "dapaymae" to listOf("ဒါပေမဲ့"),
        "dpm" to listOf("ဒါပေမဲ့"),
        "paymae" to listOf("ပေမဲ့"),
        "dar" to listOf("ဒါ"),
        "da" to listOf("ဒါ", "ဒ"),
        "di" to listOf("ဒီ"),
        "de" to listOf("ဒီ"),
        "d" to listOf("ဒီ"),
        "ho" to listOf("ဟို"),
        "ae" to listOf("အဲ", "အဲ့"),
        "aedi" to listOf("အဲ့ဒီ"),
        "aedar" to listOf("အဲ့ဒါ"),
        "aedr" to listOf("အဲ့ဒါ"),
        "aelo" to listOf("အဲ့လို"),
        "taw" to listOf("တော်", "တော့"),
        "toh" to listOf("တော့"),
        "tawtaw" to listOf("တော်တော်"),
        "tt" to listOf("တော်တော်"),
        "arr" to listOf("အား"),
        "arrlone" to listOf("အားလုံး"),
        "akone" to listOf("အကုန်"),
        "akonlone" to listOf("အကုန်လုံး"),
        "ayan" to listOf("အရမ်း"),
        "aram" to listOf("အရမ်း"),
        "ayann" to listOf("အရမ်း"),
        "naynay" to listOf("နည်းနည်း"),
        "naenae" to listOf("နည်းနည်း"),
        "myar" to listOf("များ"),
        "myarmyar" to listOf("များများ"),
        "myartl" to listOf("များတယ်"),
        "oo" to listOf("ဦး"),
        "oun" to listOf("ဦး"),
        "ohn" to listOf("ဦး"),
        "kya" to listOf("ကြ", "ကျ"),
        "kyar" to listOf("ကြာ", "ကြား"),
        "kyatl" to listOf("ကြာတယ်"),
        "kyaung" to listOf("ကြောင့်", "ကျောင်း", "ကြောင်"),
        "kyaunt" to listOf("ကြောင့်"),
        "shi" to listOf("ရှိ"),
        "shitl" to listOf("ရှိတယ်"),
        "shital" to listOf("ရှိတယ်"),
        "shilar" to listOf("ရှိလား"),
        "mashi" to listOf("မရှိ"),
        "mashibu" to listOf("မရှိဘူး"),
        "msb" to listOf("မရှိဘူး"),
        "thi" to listOf("သိ"),
        "thitl" to listOf("သိတယ်"),
        "thilar" to listOf("သိလား"),
        "mathi" to listOf("မသိ"),
        "mathibu" to listOf("မသိဘူး"),
        "mtb" to listOf("မသိဘူး"),
        "thwar" to listOf("သွား"),
        "thwr" to listOf("သွား"),
        "thwa" to listOf("သွား"),
        "thwarmal" to listOf("သွားမယ်"),
        "thwarml" to listOf("သွားမယ်"),
        "lote" to listOf("လုပ်"),
        "lok" to listOf("လုပ်"),
        "loke" to listOf("လုပ်"),
        "lotenay" to listOf("လုပ်နေ"),
        "lotemal" to listOf("လုပ်မယ်"),
        "pyaw" to listOf("ပြော", "ပျော်"),
        "pyw" to listOf("ပြော"),
        "pyor" to listOf("ပြော", "ပျော်"),
        "pyawpya" to listOf("ပြောပြ"),
        "kyi" to listOf("ကြည့်", "ကြီး"),
        "kyee" to listOf("ကြည့်", "ကြီး"),
        "kyite" to listOf("ကြိုက်"),
        "kyik" to listOf("ကြိုက်"),
        "kyaik" to listOf("ကြိုက်"),
        "kyitetl" to listOf("ကြိုက်တယ်"),
        "makyitebu" to listOf("မကြိုက်ဘူး"),
        "chit" to listOf("ချစ်"),
        "chittl" to listOf("ချစ်တယ်"),
        "lwan" to listOf("လွမ်း"),
        "lwantl" to listOf("လွမ်းတယ်"),
        "yat" to listOf("ရပ်", "ရက်"),
        "saut" to listOf("စောင့်"),
        "saung" to listOf("စောင့်", "ဆောင်"),
        "aite" to listOf("အိပ်"),
        "eik" to listOf("အိပ်"),
        "ait" to listOf("အိပ်"),
        "ht" to listOf("ထ"),
        "hta" to listOf("ထ", "ထား"),
        "htar" to listOf("ထား"),
        "htr" to listOf("ထား"),
        "yuu" to listOf("ယူ"),
        "yu" to listOf("ယူ"),
        "pyan" to listOf("ပြန်"),
        "pyanlar" to listOf("ပြန်လာ"),
        "pyanthwar" to listOf("ပြန်သွား"),
        "phat" to listOf("ဖတ်"),
        "yay" to listOf("ရေး", "ရေ"),
        "yaye" to listOf("ရေး"),
        "yae" to listOf("ရဲ့", "ရဲ"),
        "ye" to listOf("ရဲ့"),
        "myin" to listOf("မြင်"),
        "shar" to listOf("ရှာ"),
        "poe" to listOf("ပို့", "ပို"),
        "yauk" to listOf("ရောက်"),
        "yaut" to listOf("ရောက်"),
        "win" to listOf("ဝင်"),
        "htwet" to listOf("ထွက်"),
        "phwint" to listOf("ဖွင့်"),
        "pate" to listOf("ပိတ်"),
        "paik" to listOf("ပိတ်"),
        "pyin" to listOf("ပြင်"),
        "phyat" to listOf("ဖျက်", "ဖြတ်"),
        "pyat" to listOf("ပြတ်", "ပျက်"),
        "pyet" to listOf("ပျက်"),
        "phit" to listOf("ဖြစ်"),
        "phittl" to listOf("ဖြစ်တယ်"),
        "maphitbu" to listOf("မဖြစ်ဘူး"),
        "thone" to listOf("သုံး"),
        "sone" to listOf("စုံ", "ဆုံး"),
        "sann" to listOf("စမ်း"),
        "san" to listOf("စမ်း", "ဆန်"),
        "yike" to listOf("ရိုက်"),
        "yaik" to listOf("ရိုက်"),
        "htat" to listOf("ထပ်"),
        "htaut" to listOf("ထောက်"),
        "swe" to listOf("ဆွဲ"),
        "swae" to listOf("ဆွဲ"),
        "yway" to listOf("ရွေး"),
        "ywae" to listOf("ရွေး"),
        "pyaung" to listOf("ပြောင်း"),
        "pya" to listOf("ပြ"),
        "ku" to listOf("ကူ"),
        "kunyi" to listOf("ကူညီ"),
        "tin" to listOf("တင်"),
        "cha" to listOf("ချ"),
        "tat" to listOf("တတ်", "တက်"),
        "sin" to listOf("ဆင်း", "စဉ်", "ဆင်"),
        "sinsar" to listOf("စဉ်းစား"),
        "hmat" to listOf("မှတ်"),
        "mae" to listOf("မေ့", "မဲ့"),
        "may" to listOf("မေး", "မေ့"),
        "phyay" to listOf("ဖြေ"),
        "nahtawng" to listOf("နားထောင်"),
        "nalar" to listOf("နားလည်"),
        "nalay" to listOf("နားလည်"),
        "naltl" to listOf("နားလည်တယ်"),
        "wal" to listOf("ဝယ်"),
        "wae" to listOf("ဝယ်"),
        "yaung" to listOf("ရောင်း"),
        "thauk" to listOf("သောက်"),
        "thaut" to listOf("သောက်"),
        "hsaung" to listOf("ဆောင်"),
        "khaw" to listOf("ခေါ်"),
        "set" to listOf("ဆက်", "စက်"),
        "kyoe" to listOf("ကြိုး"),
        "kyoesar" to listOf("ကြိုးစား"),
        "asinpyay" to listOf("အဆင်ပြေ"),
        "asinpye" to listOf("အဆင်ပြေ"),
        "aspy" to listOf("အဆင်ပြေ"),
        "asinpyaylar" to listOf("အဆင်ပြေလား"),
        "asinpyaytl" to listOf("အဆင်ပြေတယ်"),
        "pyay" to listOf("ပြေ", "ပြေး"),
        "lha" to listOf("လှ"),
        "lhatl" to listOf("လှတယ်"),
        "ngal" to listOf("ငယ်"),
        "thit" to listOf("သစ်"),
        "haung" to listOf("ဟောင်း"),
        "myan" to listOf("မြန်"),
        "myanmyan" to listOf("မြန်မြန်"),
        "hnay" to listOf("နှေး"),
        "lwal" to listOf("လွယ်"),
        "khet" to listOf("ခက်"),
        "khat" to listOf("ခက်"),
        "hmar" to listOf("မှား", "မှာ"),
        "hman" to listOf("မှန်"),
        "hmantl" to listOf("မှန်တယ်"),
        "shote" to listOf("ရှုပ်"),
        "kyaut" to listOf("ကြောက်"),
        "pauk" to listOf("ပေါက်"),
        "kyae" to listOf("ကျယ်"),
        "pu" to listOf("ပူ"),
        "pinpan" to listOf("ပင်ပန်း"),
        "maung" to listOf("မော", "မောင်"),
        "maw" to listOf("မော"),
        "sai" to listOf("ဆာ"),
        "byik" to listOf("ဗိုက်"),
        "baite" to listOf("ဗိုက်"),
        "lotl" to listOf("လိုတယ်"),
        "malobu" to listOf("မလိုဘူး"),
        "tu" to listOf("တူ"),
        "tutu" to listOf("တူတူ"),
        "matubu" to listOf("မတူဘူး"),
        "sate" to listOf("စိတ်"),
        "satewin" to listOf("စိတ်ဝင်စား"),
        "satepu" to listOf("စိတ်ပူ"),
        "sateso" to listOf("စိတ်ဆိုး"),
        "satepyet" to listOf("စိတ်ပျက်"),
        "htamin" to listOf("ထမင်း"),
        "hin" to listOf("ဟင်း"),
        "mont" to listOf("မုန့်"),
        "kway" to listOf("ခွေး", "ကွဲ"),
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
        "zay" to listOf("ဈေး"),
        "saine" to listOf("ဆိုင်"),
        "sine" to listOf("ဆိုင်"),
        "pyitsii" to listOf("ပစ္စည်း"),
        "pitsi" to listOf("ပစ္စည်း"),
        "yone" to listOf("ရုံး"),
        "akhan" to listOf("အခန်း"),
        "sakar" to listOf("စကား"),
        "sakarlone" to listOf("စကားလုံး"),
        "akhu" to listOf("အခု"),
        "aku" to listOf("အခု"),
        "khu" to listOf("ခု", "အခု"),
        "dinay" to listOf("ဒီနေ့"),
        "denay" to listOf("ဒီနေ့"),
        "diny" to listOf("ဒီနေ့"),
        "manet" to listOf("မနက်"),
        "mnet" to listOf("မနက်"),
        "manetphan" to listOf("မနက်ဖြန်"),
        "manayka" to listOf("မနေ့က"),
        "nya" to listOf("ည"),
        "nyanay" to listOf("ညနေ"),
        "naylae" to listOf("နေ့လယ်"),
        "akhane" to listOf("အချိန်"),
        "achein" to listOf("အချိန်"),
        "khana" to listOf("ခဏ"),
        "narri" to listOf("နာရီ"),
        "minit" to listOf("မိနစ်"),
        "myanmar" to listOf("မြန်မာ"),
        "yangon" to listOf("ရန်ကုန်"),
        "mandalay" to listOf("မန္တလေး"),
        "naypyitaw" to listOf("နေပြည်တော်"),
        "taunggyi" to listOf("တောင်ကြီး"),
        "pyinoolwin" to listOf("ပြင်ဦးလွင်"),
        "bagan" to listOf("ပုဂံ"),
        "dubai" to listOf("ဒူဘိုင်း"),
        "aung" to listOf("အောင်"),
        "zin" to listOf("ဇင်"),
        "htet" to listOf("ထက်"),
        "wai" to listOf("ဝေ"),
        "yan" to listOf("ရန်", "ယံ"),
        "htun" to listOf("ထွန်း"),
        "tit" to listOf("တစ်"),
        "hnit" to listOf("နှစ်"),
        "layy" to listOf("လေး"),
        "chauk" to listOf("ခြောက်"),
        "khunnit" to listOf("ခုနစ်"),
        "shit" to listOf("ရှစ်"),
        "tasae" to listOf("တစ်ဆယ်"),
        "tayar" to listOf("တစ်ရာ"),
        "tathaung" to listOf("တစ်ထောင်"),
        "takhukhu" to listOf("တစ်ခုခု"),
        "takhutae" to listOf("တစ်ခုတည်း"),
        "tasathtae" to listOf("တစ်ဆက်တည်း")
    )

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
        "free", "open", "close", "buy", "sell", "money", "change", "problem", "issue", "fixed", "working",
        "confirm", "address", "number", "email", "account", "password", "login", "search", "select",
        "delete", "copy", "paste", "share", "save", "cancel", "submit", "available", "discount",
        "total", "amount", "receipt", "invoice", "warranty", "charger", "cable", "speaker", "earbuds", "case"
    )

    private val onsetTable = listOf(
        "khyw" to "ချွ", "kyw" to "ကျွ", "gyw" to "ဂျွ", "pyw" to "ပျွ", "myw" to "မျွ",
        "thw" to "သွ", "khw" to "ခွ", "shw" to "ရွှ", "chw" to "ချွ", "phw" to "ဖွ",
        "htw" to "ထွ", "nyw" to "ညွ", "hmw" to "မွှ", "hnw" to "နွှ", "hlw" to "လွှ",
        "khy" to "ချ", "khr" to "ခြ", "phr" to "ဖြ", "thr" to "သြ", "shr" to "ရှ",
        "ky" to "ကျ", "gy" to "ဂျ", "kr" to "ကြ", "gr" to "ဂြ",
        "pr" to "ပြ", "br" to "ဗြ", "py" to "ပျ", "by" to "ဗျ", "my" to "မျ", "mr" to "မြ",
        "kh" to "ခ", "gh" to "ဃ", "ng" to "င", "ch" to "ချ", "sh" to "ရှ",
        "ny" to "ည", "th" to "သ", "ht" to "ထ", "ph" to "ဖ", "bh" to "ဘ", "hs" to "ဆ",
        "hm" to "မှ", "hn" to "နှ", "hl" to "လှ", "hw" to "ဝှ", "hy" to "ယှ",
        "kw" to "ကွ", "gw" to "ဂွ", "sw" to "ဆွ", "cw" to "စွ", "tw" to "တွ", "dw" to "ဒွ",
        "lw" to "လွ", "nw" to "နွ", "pw" to "ပွ", "bw" to "ဘွ", "mw" to "မွ", "yw" to "ရွ", "rw" to "ရွ",
        "zh" to "ဈ",
        "k" to "က", "g" to "ဂ", "c" to "စ", "s" to "စ", "z" to "ဇ",
        "t" to "တ", "d" to "ဒ", "n" to "န", "p" to "ပ", "b" to "ဘ",
        "m" to "မ", "y" to "ယ", "r" to "ရ", "l" to "လ", "w" to "ဝ",
        "h" to "ဟ", "f" to "ဖ", "v" to "ဗ", "j" to "ဂျ", "q" to "က", "x" to "ဇ"
    )

    private val rimeTable = listOf(
        "aung" to "ောင်", "oung" to "ောင်", "aing" to "ိုင်", "eing" to "ိန်", "awng" to "ောင်",
        "aun" to "ောင်", "ein" to "ိန်", "ain" to "ိုင်", "eik" to "ိပ်", "aik" to "ိုက်",
        "auk" to "ောက်", "ouk" to "ောက်", "aut" to "ောက်", "out" to "ောက်", "awk" to "ောက်",
        "ite" to "ိုက်", "ate" to "ိတ်", "ote" to "ုတ်", "oke" to "ုတ်", "ike" to "ိုက်",
        "ine" to "ိုင်", "ane" to "ိန်", "one" to "ုံး", "une" to "ွန်",
        "ang" to "န်", "ing" to "င်", "ung" to "ုန်", "ong" to "ုန်", "eng" to "င်",
        "ann" to "န်း", "inn" to "င်း", "unn" to "ွန်း", "onn" to "ုန်း",
        "an" to "န်", "am" to "မ်း", "ar" to "ား", "at" to "တ်", "ak" to "က်", "ap" to "ပ်", "al" to "ယ်",
        "in" to "င်", "im" to "ိမ်", "it" to "စ်", "ik" to "ိုက်", "ip" to "ိပ်",
        "un" to "ွန်", "um" to "ုံ", "ut" to "ုတ်", "uk" to "ုပ်", "up" to "ုပ်",
        "on" to "ုန်", "om" to "ုံ", "ot" to "ုတ်", "ok" to "ုပ်", "op" to "ုပ်",
        "en" to "င်", "et" to "က်", "ek" to "က်", "ep" to "ပ်", "el" to "ယ်",
        "aw" to "ော်", "au" to "ော်", "or" to "ော်",
        "oo" to "ူး", "uu" to "ူး", "ee" to "ီး", "ii" to "ီး",
        "ai" to "ိုင်", "ei" to "ေး", "ay" to "ေး", "ae" to "ဲ", "ea" to "ဲ", "oa" to "ို", "ou" to "ို",
        "a" to "ာ", "e" to "ေ", "i" to "ိ", "o" to "ို", "u" to "ု", "y" to "ီ"
    )

    private data class BeamItem(val text: String, val score: Int, val endsClause: Boolean)

    fun suggestMyanglish(rawInput: String): List<String> {
        val q = rawInput.lowercase().trim()
        if (q.isEmpty()) return emptyList()

        val results = LinkedHashSet<String>()

        userDict[q]?.let { results.add(it) }
        myanglishDict[q]?.let { results.addAll(it) }

        if (q.length >= 3) {
            results.addAll(segmentContinuous(q))
        }

        if (q.length <= 10) {
            myanglishDict.entries
                .asSequence()
                .filter { it.key.startsWith(q) && it.key != q }
                .sortedBy { it.key.length }
                .take(3)
                .forEach { entry -> results.addAll(entry.value.take(1)) }
        }

        val phonetic = phoneticConvert(q)
        if (phonetic.isNotEmpty()) {
            results.add(phonetic)
        }

        results.add(rawInput)
        return results.take(6)
    }

    private fun segmentContinuous(word: String): List<String> {
        val n = word.length
        if (n > 48) return listOf(phoneticConvert(word))

        val beamSize = 4
        val dp = Array<List<BeamItem>>(n + 1) { emptyList() }
        dp[0] = listOf(BeamItem("", 0, false))

        for (i in 1..n) {
            val candidates = HashMap<String, BeamItem>()

            fun offer(text: String, score: Int, endsClause: Boolean) {
                val existing = candidates[text]
                if (existing == null || score > existing.score) {
                    candidates[text] = BeamItem(text, score, endsClause)
                }
            }

            val maxBack = minOf(i, 14)
            for (len in 1..maxBack) {
                val j = i - len
                val prevList = dp[j]
                if (prevList.isEmpty()) continue
                val chunk = word.substring(j, i)

                val uMatch = userDict[chunk]
                val dMatches = myanglishDict[chunk]

                if (uMatch != null) {
                    val bonus = len * 15 + len * len + 25
                    val ec = shouldAddTrailingSpace(uMatch)
                    for (prev in prevList) {
                        val sep = if (prev.endsClause) " " else ""
                        offer(prev.text + sep + uMatch, prev.score + bonus, ec)
                    }
                }

                if (dMatches != null) {
                    dMatches.take(2).forEachIndexed { rank, mm ->
                        val bonus = len * 11 + len * len + 10 - rank * 3
                        val ec = shouldAddTrailingSpace(mm)
                        for (prev in prevList) {
                            val sep = if (prev.endsClause) " " else ""
                            offer(prev.text + sep + mm, prev.score + bonus, ec)
                        }
                    }
                } else if (len in 1..6) {
                    val syl = singleSyllablePhonetic(chunk)
                    if (syl != null) {
                        val bonus = len * 2 - 4
                        for (prev in prevList) {
                            val sep = if (prev.endsClause) " " else ""
                            offer(prev.text + sep + syl, prev.score + bonus, false)
                        }
                    }
                }
            }

            if (candidates.isNotEmpty()) {
                dp[i] = candidates.values.sortedByDescending { it.score }.take(beamSize)
            }
        }

        return dp[n].map { it.text }.distinct()
    }

    private fun singleSyllablePhonetic(chunk: String): String? {
        if (chunk.isEmpty()) return null
        var onset = ""
        var onsetLen = 0
        for ((k, v) in onsetTable) {
            if (chunk.startsWith(k)) {
                onset = v
                onsetLen = k.length
                break
            }
        }
        val rem = chunk.substring(onsetLen)
        if (rem.isEmpty()) {
            return if (onsetLen > 0) onset else null
        }
        for ((k, v) in rimeTable) {
            if (rem == k) {
                val base = if (onsetLen == 0) "အ" else onset
                return when {
                    v == "ာ" && base == "အ" -> "အာ"
                    v == "ာ" && onsetLen > 0 && k == "a" -> base
                    else -> base + v
                }
            }
        }
        return null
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
            .forEach {
                results.add(if (rawInput[0].isUpperCase()) it.replaceFirstChar { c -> c.uppercase() } else it)
            }
        return results.take(5)
    }

    fun phoneticConvert(input: String): String {
        val s = input.lowercase().filter { it in 'a'..'z' }
        if (s.isEmpty()) return ""
        val sb = StringBuilder()
        var i = 0
        while (i < s.length) {
            var onset = ""
            var onsetLen = 0
            for ((k, v) in onsetTable) {
                if (s.startsWith(k, i)) {
                    onset = v
                    onsetLen = k.length
                    break
                }
            }
            if (onsetLen == 0) onset = "အ"
            i += onsetLen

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
        val maxEndpointDist = keyWidth * 1.75f

        val vocabulary: Collection<String> = when (mode) {
            KeyboardMode.MYAN -> (MyanglishEngine.userDict.keys + MyanglishEngine.myanglishDict.keys).distinct()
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
            if (avgDist < keyWidth * 2.2f) {
                scored.add(word to avgDist)
            }
        }

        val topWords = scored.sortedBy { it.second }.take(5).map { it.first }
        if (mode == KeyboardMode.MYAN) {
            val out = LinkedHashSet<String>()
            for (w in topWords) {
                MyanglishEngine.userDict[w]?.let { out.add(it) }
                MyanglishEngine.myanglishDict[w]?.let { out.addAll(it) }
            }
            if (topWords.isNotEmpty()) out.add(topWords.first())
            return out.take(6)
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

    "app/src/main/java/com/myanglish/board/GeminiAiHelper.kt": r'''
package com.myanglish.board

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

object GeminiAiHelper {

    private const val PREF_NAME = "myanglish_prefs"
    private const val KEY_API = "gemini_api_key"
    private const val KEY_MODEL = "gemini_model"
    private const val DEFAULT_MODEL = "gemini-2.5-flash-lite"

    fun getApiKey(context: Context): String =
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_API, "")?.trim().orEmpty()

    fun getModel(context: Context): String =
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_MODEL, DEFAULT_MODEL)?.trim().takeUnless { it.isNullOrEmpty() } ?: DEFAULT_MODEL

    fun saveSettings(context: Context, apiKey: String, model: String) {
        context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_API, apiKey.trim())
            .putString(KEY_MODEL, model.trim().ifEmpty { DEFAULT_MODEL })
            .apply()
    }

    fun convertMyanglish(context: Context, rawText: String): Result<String> {
        val apiKey = getApiKey(context)
        if (apiKey.isEmpty()) {
            return Result.failure(IllegalStateException("NO_KEY"))
        }
        val model = getModel(context)
        val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$apiKey"

        return try {
            val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 8000
                readTimeout = 12000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=UTF-8")
            }

            val prompt = "You are a Burmese Myanglish keyboard assistant. " +
                "Convert the input text (which may be continuous Burmese Myanglish without spaces, mixed English, or unpunctuated Burmese) " +
                "into natural, accurate Myanmar Unicode. Add proper clause spacing and Burmese punctuation (၊ and ။) where appropriate. " +
                "Keep genuine English technical/brand terms in English when natural. " +
                "Reply with ONLY the converted text, no quotes or explanation.\n\nInput: $rawText"

            val body = JSONObject().apply {
                put("contents", JSONArray().apply {
                    put(JSONObject().apply {
                        put("parts", JSONArray().apply {
                            put(JSONObject().put("text", prompt))
                        })
                    })
                })
                put("generationConfig", JSONObject().apply {
                    put("temperature", 0.1)
                    put("maxOutputTokens", 256)
                })
            }

            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(body.toString()) }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val respText = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }

            if (code !in 200..299) {
                return Result.failure(RuntimeException("HTTP $code"))
            }

            val root = JSONObject(respText)
            val text = root.getJSONArray("candidates")
                .getJSONObject(0)
                .getJSONObject("content")
                .getJSONArray("parts")
                .getJSONObject(0)
                .getString("text")
                .trim()
            Result.success(text)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }
}
''',

    "app/src/main/java/com/myanglish/board/KeyPopupOverlayView.kt": r'''
package com.myanglish.board

import android.content.Context
import android.graphics.*
import android.view.View

class KeyPopupOverlayView(context: Context) : View(context) {

    var darkMode: Boolean = true
    private var singlePreviewLabel: String? = null
    private var singlePreviewRect: RectF? = null

    private var options: List<String> = emptyList()
    private var optionsBoxRect: RectF? = null
    private var selectedIndex: Int = 0
    private var cellWidth: Float = 0f

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.2f)
    }
    private val highlightPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }

    private fun dp(v: Float) = v * resources.displayMetrics.density

    fun showTapPreview(label: String, anchorX: Float, anchorTopY: Float, keyW: Float, keyH: Float) {
        options = emptyList()
        optionsBoxRect = null
        singlePreviewLabel = label
        val popW = (keyW * 1.25f).coerceAtLeast(dp(44f))
        val popH = (keyH * 1.15f).coerceAtLeast(dp(48f))
        val left = (anchorX - popW / 2f).coerceIn(dp(4f), (width - popW - dp(4f)).coerceAtLeast(dp(4f)))
        val top = (anchorTopY - popH - dp(6f)).coerceAtLeast(dp(2f))
        singlePreviewRect = RectF(left, top, left + popW, top + popH)
        invalidate()
    }

    fun showLongPressOptions(
        items: List<String>,
        anchorX: Float,
        anchorTopY: Float
    ): RectF {
        singlePreviewLabel = null
        singlePreviewRect = null
        options = items
        selectedIndex = 0
        cellWidth = dp(44f)
        val pad = dp(6f)
        val totalW = cellWidth * items.size + pad * 2
        val totalH = dp(52f)
        val maxLeft = (width - totalW - dp(6f)).coerceAtLeast(dp(6f))
        val left = (anchorX - totalW / 2f).coerceIn(dp(6f), maxLeft)
        val top = (anchorTopY - totalH - dp(8f)).coerceAtLeast(dp(2f))
        val rect = RectF(left, top, left + totalW, top + totalH)
        optionsBoxRect = rect
        invalidate()
        return rect
    }

    fun updateSelectionByX(x: Float): Int {
        val rect = optionsBoxRect ?: return 0
        if (options.isEmpty()) return 0
        val pad = dp(6f)
        val rel = x - (rect.left + pad)
        val idx = (rel / cellWidth).toInt().coerceIn(0, options.size - 1)
        if (idx != selectedIndex) {
            selectedIndex = idx
            invalidate()
        }
        return selectedIndex
    }

    fun hideAll() {
        if (singlePreviewLabel != null || options.isNotEmpty()) {
            singlePreviewLabel = null
            singlePreviewRect = null
            options = emptyList()
            optionsBoxRect = null
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        val accent = Color.parseColor("#3B82F6")

        val spRect = singlePreviewRect
        val spLbl = singlePreviewLabel
        if (spRect != null && spLbl != null) {
            boxPaint.color = if (darkMode) Color.parseColor("#334155") else Color.WHITE
            borderPaint.color = if (darkMode) Color.parseColor("#475569") else Color.parseColor("#CBD5E1")
            canvas.drawRoundRect(spRect, dp(10f), dp(10f), boxPaint)
            canvas.drawRoundRect(spRect, dp(10f), dp(10f), borderPaint)

            textPaint.color = if (darkMode) Color.WHITE else Color.parseColor("#0F172A")
            textPaint.textSize = dp(24f)
            val fm = textPaint.fontMetrics
            val ty = spRect.centerY() - (fm.ascent + fm.descent) / 2f
            canvas.drawText(spLbl, spRect.centerX(), ty, textPaint)
            return
        }

        val optRect = optionsBoxRect
        if (optRect != null && options.isNotEmpty()) {
            boxPaint.color = if (darkMode) Color.parseColor("#1E293B") else Color.WHITE
            borderPaint.color = accent
            canvas.drawRoundRect(optRect, dp(12f), dp(12f), boxPaint)
            canvas.drawRoundRect(optRect, dp(12f), dp(12f), borderPaint)

            val pad = dp(6f)
            options.forEachIndexed { idx, item ->
                val cLeft = optRect.left + pad + idx * cellWidth
                val cRect = RectF(cLeft + dp(2f), optRect.top + dp(5f), cLeft + cellWidth - dp(2f), optRect.bottom - dp(5f))
                if (idx == selectedIndex) {
                    highlightPaint.color = accent
                    canvas.drawRoundRect(cRect, dp(8f), dp(8f), highlightPaint)
                }
                textPaint.color = when {
                    idx == selectedIndex -> Color.WHITE
                    darkMode -> Color.parseColor("#F1F5F9")
                    else -> Color.parseColor("#0F172A")
                }
                textPaint.textSize = dp(20f)
                val fm = textPaint.fontMetrics
                val ty = cRect.centerY() - (fm.ascent + fm.descent) / 2f
                canvas.drawText(item.trim(), cRect.centerX(), ty, textPaint)
            }
        }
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
    var overlay: KeyPopupOverlayView? = null
    var topOffsetProvider: (() -> Int)? = null

    var mode: KeyboardMode = KeyboardMode.MYAN
        set(value) {
            field = value
            isShifted = false
            symbolsMode = false
            rebuildRects()
            invalidate()
        }

    var isNumberPad: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                isShifted = false
                symbolsMode = false
                rebuildRects()
                invalidate()
            }
        }

    var darkMode: Boolean = true
        set(value) {
            field = value
            overlay?.darkMode = value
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
    private var isLongPressOpen = false
    private var activePopupOptions: List<String> = emptyList()
    private var selectedPopupIdx = 0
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

    private val longPressTrigger = Runnable {
        val ak = activeKey ?: return@Runnable
        if (!isSwipingWord && !isSpaceGliding && !isDeleteSwiping && ak.spec.longPress.isNotEmpty()) {
            isLongPressOpen = true
            activePopupOptions = ak.spec.longPress
            selectedPopupIdx = 0
            val offsetY = (topOffsetProvider?.invoke() ?: 0).toFloat()
            overlay?.showLongPressOptions(activePopupOptions, ak.rect.centerX(), ak.rect.top + offsetY)
            vibrateTick(22L, 70)
            invalidate()
        }
    }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.RIGHT
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
    }
    private val trailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = dp(5f)
    }

    private fun dp(v: Float) = v * resources.displayMetrics.density

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = dp(242f).toInt()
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

        val allRows = KeyboardLayouts.getRows(mode, symbolsMode, isNumberPad)

        val padX = dp(4f)
        val padY = dp(6f)
        val gapX = if (isNumberPad) dp(8f) else dp(4f)
        val gapY = dp(7f)

        val rowCount = allRows.size
        val mainRowH = (height - padY * 2 - gapY * (rowCount - 1)) / rowCount.toFloat()

        var curY = padY
        allRows.forEachIndexed { rowIdx, row ->
            val totalWeight = row.sumOf { it.weight.toDouble() }.toFloat()
            val rowSideInset = if (!isNumberPad && rowIdx == 1 && !symbolsMode && mode != KeyboardMode.MM) dp(16f) else 0f
            val availW = width - padX * 2 - rowSideInset * 2 - gapX * (row.size - 1)

            var curX = padX + rowSideInset
            for (spec in row) {
                val kw = availW * (spec.weight / totalWeight)
                val rect = RectF(curX, curY, curX + kw, curY + mainRowH)
                val isLetter = !isNumberPad && spec.code == 0 && spec.output.length == 1 && spec.output[0] in 'a'..'z'
                keyBoxes.add(KeyBox(spec, rect, isLetter))
                if (isLetter) {
                    keyCenters[spec.output[0]] = rect.centerX() to rect.centerY()
                    avgKeyWidth = kw
                }
                curX += kw + gapX
            }
            curY += mainRowH + gapY
        }
    }

    override fun onDraw(canvas: Canvas) {
        val bgColor = if (darkMode) Color.parseColor("#111318") else Color.parseColor("#E8EEF5")
        val keyBg = if (darkMode) Color.parseColor("#242934") else Color.parseColor("#FFFFFF")
        val fnKeyBg = if (darkMode) Color.parseColor("#1B202A") else Color.parseColor("#D4DFEC")
        val accentBg = Color.parseColor("#3B82F6")
        val pressedBg = if (darkMode) Color.parseColor("#384255") else Color.parseColor("#CBD8EA")
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val subTxtColor = if (darkMode) Color.parseColor("#94A3B8") else Color.parseColor("#64748B")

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
                isNumberPad -> dp(22f)
                kb.spec.code == KeyCodes.SPACE -> dp(13f)
                label.length > 2 -> dp(13f)
                mode == KeyboardMode.MM -> dp(18f)
                else -> dp(20f)
            }

            val fm = textPaint.fontMetrics
            val textY = kb.rect.centerY() - (fm.ascent + fm.descent) / 2f + if (kb.spec.hint.isNotEmpty()) dp(3f) else 0f
            canvas.drawText(label, kb.rect.centerX(), textY, textPaint)

            if (kb.spec.hint.isNotEmpty() && !isShifted) {
                hintPaint.color = subTxtColor
                hintPaint.textSize = dp(9.5f)
                canvas.drawText(kb.spec.hint, kb.rect.right - dp(4f), kb.rect.top + dp(11.5f), hintPaint)
            }
        }

        if (isSwipingWord && swipeTrail.size > 1) {
            trailPaint.color = Color.argb(190, 59, 130, 246)
            val path = Path()
            path.moveTo(swipeTrail[0].first, swipeTrail[0].second)
            for (i in 1 until swipeTrail.size) {
                path.lineTo(swipeTrail[i].first, swipeTrail[i].second)
            }
            canvas.drawPath(path, trailPaint)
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
                isLongPressOpen = false
                activePopupOptions = emptyList()
                swipeTrail.clear()

                activeKey = findKey(x, y)
                val ak = activeKey
                if (ak != null) {
                    if (ak.isLetter && !symbolsMode && !isNumberPad && mode != KeyboardMode.MM) {
                        swipeTrail.add(x to y)
                    }
                    if (ak.spec.code == KeyCodes.DELETE) {
                        handler.postDelayed(deleteRepeater, 380L)
                    } else if (ak.spec.code == 0) {
                        val lbl = if (isShifted) ak.spec.shiftLabel else ak.spec.label
                        val offsetY = (topOffsetProvider?.invoke() ?: 0).toFloat()
                        overlay?.showTapPreview(lbl, ak.rect.centerX(), ak.rect.top + offsetY, ak.rect.width(), ak.rect.height())
                        if (ak.spec.longPress.isNotEmpty()) {
                            handler.postDelayed(longPressTrigger, 270L)
                        }
                    }
                }
                vibrateTick(12L, 45)
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                if (isLongPressOpen) {
                    selectedPopupIdx = overlay?.updateSelectionByX(x) ?: 0
                    return true
                }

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

                if (hypot(x - downX, y - downY) > dp(20f)) {
                    handler.removeCallbacks(longPressTrigger)
                    overlay?.hideAll()
                    if (ak?.isLetter == true && !symbolsMode && !isNumberPad && mode != KeyboardMode.MM) {
                        isSwipingWord = true
                    }
                }

                if (isSwipingWord) {
                    swipeTrail.add(x to y)
                    invalidate()
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                handler.removeCallbacks(deleteRepeater)
                handler.removeCallbacks(longPressTrigger)
                overlay?.hideAll()

                val ak = activeKey
                if (isLongPressOpen && activePopupOptions.isNotEmpty()) {
                    val chosen = activePopupOptions[selectedPopupIdx.coerceIn(0, activePopupOptions.size - 1)]
                    listener?.onTextKey(chosen)
                    if (isShifted) isShifted = false
                } else if (isSwipingWord) {
                    val matches = SwipeEngine.matchSwipe(swipeTrail, keyCenters, avgKeyWidth, mode)
                    if (matches.isNotEmpty()) {
                        listener?.onSwipeComplete(matches)
                    }
                } else if (!isSpaceGliding && !isDeleteSwiping && ak != null) {
                    handleKeyTap(ak.spec)
                }

                activeKey = null
                isLongPressOpen = false
                activePopupOptions = emptyList()
                isSwipingWord = false
                isSpaceGliding = false
                isDeleteSwiping = false
                swipeTrail.clear()
                invalidate()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                handler.removeCallbacks(deleteRepeater)
                handler.removeCallbacks(longPressTrigger)
                overlay?.hideAll()
                activeKey = null
                isLongPressOpen = false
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
    private fun vibrateTick(ms: Long, amp: Int) {
        val v = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            v.vibrate(VibrationEffect.createOneShot(ms, amp))
        } else {
            v.vibrate(ms)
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
                val mv = if (m < mean.size) mean[m] else 0f
                val sv = if (m < std.size) std[m] else 1f
                out[rowOffset + m] = (logVal - mv) / sv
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
import android.text.InputType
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
    private var isNumericField = false

    private val composing = StringBuilder()
    private var lastSuggestions: List<String> = emptyList()
    private var lastSwipeLength = 0
    private var lastSpaceTime = 0L
    private var aiBusy = false

    private lateinit var outerFrame: FrameLayout
    private lateinit var rootContainer: LinearLayout
    private lateinit var topBar: LinearLayout
    private lateinit var contentHolder: FrameLayout
    private lateinit var keyboardView: KeyboardView
    private lateinit var popupOverlay: KeyPopupOverlayView
    private lateinit var clipboardPanel: ScrollView
    private lateinit var clipboardList: LinearLayout
    private lateinit var emojiPanel: LinearLayout
    private lateinit var emojiTabsRow: LinearLayout
    private lateinit var emojiRowsContainer: LinearLayout
    private var activeEmojiCategory = 0
    private lateinit var voicePanel: LinearLayout
    private lateinit var voiceStatusText: TextView
    private lateinit var voiceActionBtn: Button

    private val emojiCategories: List<Pair<String, List<String>>> = listOf(
        "😀" to listOf(
            "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂",
            "🙂", "🙃", "😉", "😊", "😇", "🥰", "😍", "🤩",
            "😘", "😗", "😚", "😋", "😛", "😜", "🤪", "😝",
            "🤑", "🤗", "🤭", "🤫", "🤔", "🤐", "🤨", "😐",
            "😑", "😶", "😏", "😒", "🙄", "😬", "🤥", "😌",
            "😔", "😪", "🤤", "😴", "😷", "🤒", "🤕", "🤢",
            "🤮", "🤧", "🥵", "🥶", "🥴", "😵", "🤯", "🤠",
            "🥳", "😎", "🤓", "🧐", "😕", "😟", "🙁", "😮",
            "😯", "😲", "😳", "🥺", "😦", "😧", "😨", "😰",
            "😥", "😢", "😭", "😱", "😖", "😣", "😞", "😓",
            "😩", "😫", "🥱", "😤", "😡", "😠", "🤬", "😈",
            "💀", "💩", "🤡", "👻", "👽", "🤖", "🫠", "🥹"
        ),
        "👍" to listOf(
            "👍", "👎", "👌", "🤌", "🤏", "✌️", "🤞", "🤟",
            "🤘", "🤙", "👈", "👉", "👆", "👇", "☝️", "✋",
            "🤚", "🖐️", "🖖", "👋", "🫶", "👏", "🙌", "👐",
            "🤲", "🤝", "🙏", "✍️", "💅", "💪", "🦾", "👀",
            "👁️", "👅", "👄", "🧠", "🤦", "🤷", "🙋", "🙇"
        ),
        "❤️" to listOf(
            "❤️", "🩷", "🧡", "💛", "💚", "💙", "🩵", "💜",
            "🖤", "🩶", "🤍", "🤎", "💔", "❤️‍🔥", "❤️‍🩹", "❣️",
            "💕", "💞", "💓", "💗", "💖", "💘", "💝", "💟",
            "💋", "💯", "💢", "💥", "💫", "💦", "💨", "💤"
        ),
        "🍜" to listOf(
            "🍚", "🍜", "🍲", "🍛", "🍣", "🍱", "🥟", "🍤",
            "🍔", "🍟", "🍕", "🌭", "🥪", "🌮", "🌯", "🥗",
            "🍗", "🍖", "🥩", "🍳", "🥐", "🍞", "🥨", "🧀",
            "🍰", "🎂", "🧁", "🍩", "🍪", "🍫", "🍬", "🍦",
            "☕", "🍵", "🧋", "🥤", "🧃", "🍺", "🍻", "🥂"
        ),
        "📱" to listOf(
            "📱", "💻", "🖥️", "⌨️", "🖱️", "🎧", "🎤", "📷",
            "📹", "🔋", "🔌", "💡", "🔦", "📦", "🛒", "🛍️",
            "💰", "💵", "💳", "🧾", "📊", "📈", "📉", "📋",
            "📌", "📎", "✏️", "📝", "📅", "⏰", "🔒", "🔑"
        ),
        "🔥" to listOf(
            "🔥", "✨", "⭐", "🌟", "⚡", "☀️", "🌙", "🌈",
            "☁️", "🌧️", "❄️", "🌸", "🌹", "🌻", "🍀", "🌴",
            "🐶", "🐱", "🐼", "🦊", "🦁", "🦋", "🎉", "🎊",
            "🎁", "🎈", "🏆", "🥇", "⚽", "🎮", "🎵", "🎶",
            "🚗", "✈️", "🚀", "🏠", "✅", "❌", "⚠️", "🇲🇲"
        )
    )

    private val clipHistory = ArrayDeque<String>()
    private var clipboardManager: ClipboardManager? = null
    private val clipListener = ClipboardManager.OnPrimaryClipChangedListener {
        captureCurrentClip()
        if (activePanel == ActivePanel.CLIPBOARD) refreshClipboardPanel()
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
        MyanglishEngine.loadUserDict(applicationContext)
        asrEngine = MyanmarAsrEngine(applicationContext)
        clipboardManager = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        clipboardManager?.addPrimaryClipChangedListener(clipListener)
        captureCurrentClip()
    }

    override fun onDestroy() {
        super.onDestroy()
        clipboardManager?.removePrimaryClipChangedListener(clipListener)
        stopRecordingAndCancel()
        asrEngine.unload()
        serviceScope.cancel()
    }

    private fun captureCurrentClip() {
        val text = clipboardManager?.primaryClip?.getItemAt(0)?.coerceToText(this)?.toString()?.trim()
        if (!text.isNullOrEmpty()) {
            clipHistory.remove(text)
            clipHistory.addFirst(text)
            while (clipHistory.size > 30) clipHistory.removeLast()
        }
    }

    override fun onCreateInputView(): View {
        outerFrame = FrameLayout(this).apply {
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }

        rootContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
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

        popupOverlay = KeyPopupOverlayView(this).apply {
            darkMode = this@MyanglishImeService.darkMode
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }

        keyboardView = KeyboardView(this).apply {
            listener = this@MyanglishImeService
            mode = currentMode
            darkMode = this@MyanglishImeService.darkMode
            overlay = popupOverlay
            topOffsetProvider = { topBar.height }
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

        outerFrame.addView(rootContainer)
        outerFrame.addView(popupOverlay)

        applyThemeColors()
        switchPanel(ActivePanel.KEYS)
        refreshTopBar()
        return outerFrame
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        composing.clear()
        lastSuggestions = emptyList()
        lastSwipeLength = 0

        val inputClass = (info?.inputType ?: 0) and InputType.TYPE_MASK_CLASS
        isNumericField = inputClass == InputType.TYPE_CLASS_NUMBER ||
            inputClass == InputType.TYPE_CLASS_PHONE ||
            inputClass == InputType.TYPE_CLASS_DATETIME
        keyboardView.isNumberPad = isNumericField

        switchPanel(ActivePanel.KEYS)
        refreshTopBar()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        commitComposingRaw()
        lastSwipeLength = 0
        popupOverlay.hideAll()
        stopRecordingAndCancel()
    }

    override fun onUpdateSelection(
        oldSelStart: Int, oldSelEnd: Int,
        newSelStart: Int, newSelEnd: Int,
        candidatesStart: Int, candidatesEnd: Int
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        if (newSelStart != newSelEnd) {
            composing.clear()
            lastSuggestions = emptyList()
            lastSwipeLength = 0
            refreshTopBar()
        }
    }

    // ---------------- Toolbar & Suggestion Bar ----------------

    private fun refreshTopBar() {
        topBar.removeAllViews()
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val chipBg = if (darkMode) Color.parseColor("#1E2430") else Color.parseColor("#DCE6F2")
        val accentBg = Color.parseColor("#3B82F6")

        if (isNumericField && activePanel == ActivePanel.KEYS) {
            val lbl = TextView(this).apply {
                text = "123 Number Pad"
                textSize = 13f
                setTextColor(txtColor)
                setPadding(dp(8), dp(4), dp(8), dp(4))
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            topBar.addView(lbl)
            val clipBtn = TextView(this).apply {
                text = "📋"
                textSize = 14f
                setTextColor(txtColor)
                setPadding(dp(12), dp(6), dp(12), dp(6))
                background = roundedBg(chipBg, 14)
                setOnClickListener { switchPanel(ActivePanel.CLIPBOARD) }
            }
            topBar.addView(clipBtn)
            return
        }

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

            val aiBtn = TextView(this).apply {
                text = if (aiBusy) "⏳" else "✨"
                textSize = 15f
                setTextColor(Color.WHITE)
                setPadding(dp(10), dp(6), dp(10), dp(6))
                background = roundedBg(Color.parseColor("#8B5CF6"), 14)
                setOnClickListener { runAiConvert() }
            }
            topBar.addView(aiBtn)
            return
        }

        fun addToolBtn(label: String, highlighted: Boolean = false, customBg: Int? = null, onClick: () -> Unit) {
            val btn = TextView(this).apply {
                text = label
                textSize = 13f
                gravity = Gravity.CENTER
                setTextColor(if (highlighted || customBg != null) Color.WHITE else txtColor)
                setPadding(dp(10), dp(6), dp(10), dp(6))
                background = roundedBg(customBg ?: if (highlighted) accentBg else chipBg, 14)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { rightMargin = dp(6) }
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
        addToolBtn(if (aiBusy) "⏳" else "✨ AI", false, Color.parseColor("#8B5CF6")) {
            runAiConvert()
        }
        addToolBtn(if (darkMode) "☀" else "🌙", false) {
            darkMode = !darkMode
            keyboardView.darkMode = darkMode
            applyThemeColors()
            if (activePanel == ActivePanel.EMOJI) refreshEmojiPanel()
            if (activePanel == ActivePanel.CLIPBOARD) refreshClipboardPanel()
            refreshTopBar()
        }

        val spacer = View(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
        }
        topBar.addView(spacer)

        addToolBtn("🎤", activePanel == ActivePanel.VOICE) {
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
        emojiTabsRow.setBackgroundColor(barBg)
        voicePanel.setBackgroundColor(bg)
        voiceStatusText.setTextColor(if (darkMode) Color.WHITE else Color.parseColor("#0F172A"))
    }

    private fun switchPanel(panel: ActivePanel) {
        activePanel = panel
        keyboardView.visibility = if (panel == ActivePanel.KEYS) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (panel == ActivePanel.CLIPBOARD) View.VISIBLE else View.GONE
        emojiPanel.visibility = if (panel == ActivePanel.EMOJI) View.VISIBLE else View.GONE
        voicePanel.visibility = if (panel == ActivePanel.VOICE) View.VISIBLE else View.GONE
        if (panel == ActivePanel.CLIPBOARD) {
            captureCurrentClip()
            refreshClipboardPanel()
        } else if (panel == ActivePanel.EMOJI) {
            refreshEmojiPanel()
        }
        refreshTopBar()
    }

    // ---------------- Sub Panels ----------------

    private fun buildClipboardPanel() {
        clipboardList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
        }
        clipboardPanel = ScrollView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(242))
            addView(clipboardList)
        }
    }

    private fun refreshClipboardPanel() {
        clipboardList.removeAllViews()
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")
        val cardBg = if (darkMode) Color.parseColor("#1E2430") else Color.WHITE

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        val title = TextView(this).apply {
            text = "Clipboard (${clipHistory.size})"
            textSize = 13f
            setTextColor(Color.GRAY)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        header.addView(title)

        if (clipHistory.isNotEmpty()) {
            val clearAll = TextView(this).apply {
                text = "အကုန်ဖျက်"
                textSize = 12f
                setTextColor(Color.WHITE)
                setPadding(dp(10), dp(4), dp(10), dp(4))
                background = roundedBg(Color.parseColor("#EF4444"), 10)
                setOnClickListener {
                    clipHistory.clear()
                    refreshClipboardPanel()
                }
            }
            header.addView(clearAll)
        }
        clipboardList.addView(header)

        if (clipHistory.isEmpty()) {
            val empty = TextView(this).apply {
                text = "Copy ကူးထားတဲ့ စာသားများ ဒီမှာ ပေါ်ပါမယ်။"
                setTextColor(Color.GRAY)
                gravity = Gravity.CENTER
                setPadding(dp(16), dp(36), dp(16), dp(36))
            }
            clipboardList.addView(empty)
            return
        }

        clipHistory.toList().forEach { item ->
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = roundedBg(cardBg, 10)
                setPadding(dp(12), dp(8), dp(8), dp(8))
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dp(8) }
            }

            val tv = TextView(this).apply {
                text = item
                maxLines = 2
                setTextColor(txtColor)
                textSize = 14f
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                setOnClickListener {
                    currentInputConnection?.commitText(item, 1)
                    switchPanel(ActivePanel.KEYS)
                }
            }

            val delBtn = TextView(this).apply {
                text = "✕"
                textSize = 15f
                gravity = Gravity.CENTER
                setTextColor(Color.parseColor("#F87171"))
                setPadding(dp(10), dp(6), dp(10), dp(6))
                setOnClickListener {
                    clipHistory.remove(item)
                    refreshClipboardPanel()
                }
            }

            card.addView(tv)
            card.addView(delBtn)
            clipboardList.addView(card)
        }
    }

    private fun buildEmojiPanel() {
        emojiTabsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6), dp(4), dp(6), dp(4))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(40))
        }

        emojiRowsContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(6), dp(4), dp(6), dp(8))
        }

        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            addView(emojiRowsContainer)
        }

        emojiPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(242))
            addView(emojiTabsRow)
            addView(scroll)
        }

        refreshEmojiPanel()
    }

    private fun refreshEmojiPanel() {
        emojiTabsRow.removeAllViews()
        val accent = Color.parseColor("#3B82F6")
        val txtColor = if (darkMode) Color.parseColor("#F1F5F9") else Color.parseColor("#0F172A")

        emojiCategories.forEachIndexed { idx, (icon, _) ->
            val tab = TextView(this).apply {
                text = icon
                textSize = 17f
                gravity = Gravity.CENTER
                setPadding(dp(4), dp(4), dp(4), dp(4))
                if (idx == activeEmojiCategory) {
                    background = roundedBg(accent, 10)
                }
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
                setOnClickListener {
                    activeEmojiCategory = idx
                    refreshEmojiPanel()
                }
            }
            emojiTabsRow.addView(tab)
        }

        // Quick backspace right on the emoji tab bar
        val delTab = TextView(this).apply {
            text = "⌫"
            textSize = 17f
            gravity = Gravity.CENTER
            setTextColor(txtColor)
            setPadding(dp(6), dp(4), dp(6), dp(4))
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
            setOnClickListener { onDeleteChar() }
        }
        emojiTabsRow.addView(delTab)

        emojiRowsContainer.removeAllViews()
        val list = emojiCategories[activeEmojiCategory.coerceIn(0, emojiCategories.lastIndex)].second
        val cols = 8
        list.chunked(cols).forEach { chunk ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                )
            }
            for (i in 0 until cols) {
                val emo = chunk.getOrNull(i)
                val tv = TextView(this).apply {
                    text = emo.orEmpty()
                    textSize = 23f
                    gravity = Gravity.CENTER
                    setPadding(dp(2), dp(7), dp(2), dp(7))
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    if (emo != null) {
                        setOnClickListener {
                            commitComposingTopIfMyan()
                            currentInputConnection?.commitText(emo, 1)
                        }
                    }
                }
                row.addView(tv)
            }
            emojiRowsContainer.addView(row)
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
            setOnClickListener {
                if (isRecording) stopAndTranscribe() else switchPanel(ActivePanel.KEYS)
            }
        }
        voicePanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(242))
            addView(voiceStatusText)
            addView(voiceActionBtn)
        }
    }

    // ---------------- Gemini AI Smart Myanglish Convert ----------------

    private fun runAiConvert() {
        if (aiBusy) return
        val ic = currentInputConnection ?: return

        val targetText: String
        val replaceCount: Int

        if (composing.isNotEmpty()) {
            targetText = composing.toString()
            replaceCount = -1
        } else {
            val selected = ic.getSelectedText(0)?.toString()
            if (!selected.isNullOrBlank()) {
                targetText = selected
                replaceCount = 0
            } else {
                val before = ic.getTextBeforeCursor(200, 0)?.toString().orEmpty()
                val lastLine = before.substringAfterLast('\n').trimStart()
                if (lastLine.isBlank()) {
                    Toast.makeText(this, "ပြောင်းချင်တဲ့ စာ အရင်ရိုက်ပါ", Toast.LENGTH_SHORT).show()
                    return
                }
                targetText = lastLine
                replaceCount = lastLine.length
            }
        }

        aiBusy = true
        refreshTopBar()

        serviceScope.launch {
            val res = withContext(Dispatchers.IO) {
                GeminiAiHelper.convertMyanglish(applicationContext, targetText)
            }
            aiBusy = false

            res.onSuccess { converted ->
                if (converted.isNotBlank()) {
                    val conn = currentInputConnection
                    if (replaceCount == -1) {
                        MyanglishEngine.learn(applicationContext, targetText, converted)
                        composing.clear()
                        lastSuggestions = emptyList()
                        conn?.commitText(converted, 1)
                    } else if (replaceCount == 0) {
                        conn?.commitText(converted, 1)
                    } else {
                        conn?.deleteSurroundingText(replaceCount, 0)
                        conn?.commitText(converted, 1)
                    }
                    lastSwipeLength = converted.length
                }
            }.onFailure { err ->
                if (err.message == "NO_KEY") {
                    Toast.makeText(
                        this@MyanglishImeService,
                        "MyanglishBoard App ထဲမှာ Gemini API Key အရင်ထည့်ပါ",
                        Toast.LENGTH_LONG
                    ).show()
                } else {
                    Toast.makeText(
                        this@MyanglishImeService,
                        "AI ချိတ်ဆက်မရပါ (${err.message})",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
            refreshTopBar()
        }
    }

    // ---------------- Keyboard Events ----------------

    override fun onTextKey(text: String) {
        val ic = currentInputConnection ?: return
        lastSwipeLength = 0
        lastSpaceTime = 0L

        if (!isNumericField && currentMode == KeyboardMode.MYAN && text.length == 1 && text[0].isLetter()) {
            composing.append(text)
            ic.setComposingText(composing.toString(), 1)
            lastSuggestions = MyanglishEngine.suggestMyanglish(composing.toString())
            refreshTopBar()
        } else if (!isNumericField && currentMode == KeyboardMode.EN && text.length == 1 && text[0].isLetter()) {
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
        val suffix = when {
            currentMode == KeyboardMode.EN -> " "
            currentMode == KeyboardMode.MYAN && MyanglishEngine.shouldAddTrailingSpace(best) -> " "
            else -> ""
        }
        val finalOut = best + suffix
        ic.commitText(finalOut, 1)
        lastSwipeLength = finalOut.length
        lastSuggestions = matches
        refreshTopBar()
    }

    private fun commitSuggestion(cand: String) {
        val ic = currentInputConnection ?: return
        if (composing.isNotEmpty()) {
            val raw = composing.toString()
            if (currentMode == KeyboardMode.MYAN) {
                MyanglishEngine.learn(applicationContext, raw, cand)
            }
            composing.clear()
            val suffix = when {
                currentMode == KeyboardMode.EN -> " "
                currentMode == KeyboardMode.MYAN && MyanglishEngine.shouldAddTrailingSpace(cand) -> " "
                else -> ""
            }
            val finalOut = cand + suffix
            ic.commitText(finalOut, 1)
            lastSwipeLength = finalOut.length
        } else if (lastSwipeLength > 0) {
            ic.deleteSurroundingText(lastSwipeLength, 0)
            val suffix = when {
                currentMode == KeyboardMode.EN -> " "
                currentMode == KeyboardMode.MYAN && MyanglishEngine.shouldAddTrailingSpace(cand) -> " "
                else -> ""
            }
            val finalOut = cand + suffix
            ic.commitText(finalOut, 1)
            lastSwipeLength = finalOut.length
        } else {
            ic.commitText(cand, 1)
        }
        lastSuggestions = emptyList()
        refreshTopBar()
    }

    private fun commitComposingTopIfMyan(): String {
        val ic = currentInputConnection ?: return ""
        if (composing.isEmpty()) return ""
        val raw = composing.toString()
        val chosen = if (currentMode == KeyboardMode.MYAN && lastSuggestions.isNotEmpty()) {
            lastSuggestions.first()
        } else {
            raw
        }
        if (currentMode == KeyboardMode.MYAN) {
            MyanglishEngine.learn(applicationContext, raw, chosen)
        }
        composing.clear()
        lastSuggestions = emptyList()
        ic.commitText(chosen, 1)
        return chosen
    }

    private fun commitComposingRaw() {
        if (composing.isEmpty()) return
        currentInputConnection?.commitText(composing.toString(), 1)
        composing.clear()
        lastSuggestions = emptyList()
    }

    override fun onSpace() {
        val ic = currentInputConnection ?: return
        lastSwipeLength = 0
        val now = System.currentTimeMillis()

        if (composing.isNotEmpty()) {
            val committed = commitComposingTopIfMyan()
            if (currentMode == KeyboardMode.EN || MyanglishEngine.shouldAddTrailingSpace(committed)) {
                ic.commitText(" ", 1)
                lastSpaceTime = now
            } else {
                lastSpaceTime = 0L
            }
        } else {
            val before = ic.getTextBeforeCursor(2, 0)?.toString().orEmpty()
            if (now - lastSpaceTime < 380L && before.endsWith(" ") && !before.endsWith("။ ") && !before.endsWith(". ")) {
                ic.deleteSurroundingText(1, 0)
                val punct = if (currentMode == KeyboardMode.EN) ". " else "။ "
                ic.commitText(punct, 1)
                lastSpaceTime = 0L
            } else {
                ic.commitText(" ", 1)
                lastSpaceTime = now
            }
        }
        refreshTopBar()
    }

    override fun onEnter() {
        lastSwipeLength = 0
        lastSpaceTime = 0L
        commitComposingTopIfMyan()
        sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
        refreshTopBar()
    }

    override fun onDeleteChar() {
        val ic = currentInputConnection ?: return
        lastSpaceTime = 0L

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
            return
        }

        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
            lastSwipeLength = 0
            lastSuggestions = emptyList()
            refreshTopBar()
            return
        }

        if (lastSwipeLength > 0) {
            ic.deleteSurroundingText(lastSwipeLength, 0)
            lastSwipeLength = 0
            lastSuggestions = emptyList()
            refreshTopBar()
            return
        }

        sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
    }

    override fun onDeleteWord() {
        val ic = currentInputConnection ?: return
        lastSpaceTime = 0L

        if (composing.isNotEmpty()) {
            composing.clear()
            lastSuggestions = emptyList()
            ic.setComposingText("", 1)
            refreshTopBar()
            return
        }

        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
            lastSwipeLength = 0
            return
        }

        if (lastSwipeLength > 0) {
            ic.deleteSurroundingText(lastSwipeLength, 0)
            lastSwipeLength = 0
            lastSuggestions = emptyList()
            refreshTopBar()
            return
        }

        val before = ic.getTextBeforeCursor(40, 0)?.toString() ?: return
        if (before.isEmpty()) return
        var count = 0
        var i = before.length - 1
        while (i >= 0 && (before[i].isWhitespace() || before[i] == '၊' || before[i] == '။')) {
            count++; i--
        }
        while (i >= 0 && !before[i].isWhitespace() && before[i] != '၊' && before[i] != '။') {
            count++; i--
            if (count >= 12) break
        }
        ic.deleteSurroundingText(count.coerceAtLeast(1), 0)
    }

    override fun onModeCycle() {
        commitComposingRaw()
        lastSwipeLength = 0
        currentMode = when (currentMode) {
            KeyboardMode.MYAN -> KeyboardMode.MM
            KeyboardMode.MM -> KeyboardMode.EN
            KeyboardMode.EN -> KeyboardMode.MYAN
        }
        keyboardView.mode = currentMode
        refreshTopBar()
    }

    override fun onMoveCursor(delta: Int) {
        commitComposingRaw()
        lastSwipeLength = 0
        val key = if (delta > 0) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
        repeat(kotlin.math.abs(delta).coerceAtMost(5)) {
            sendDownUpKeyEvents(key)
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
                    lastSwipeLength = result.length
                }
                switchPanel(ActivePanel.KEYS)
            }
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
import android.text.InputType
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
            setPadding(48, 64, 48, 48)
        }

        val title = TextView(this).apply {
            text = "MyanglishBoard v2.1"
            textSize = 26f
            setTextColor(Color.parseColor("#3B82F6"))
        }

        val subtitle = TextView(this).apply {
            text = "EN • မြန်မာ (Pyidaungsu) • Myanglish + Swipe • Offline Voice • AI"
            textSize = 13f
            setPadding(0, 8, 0, 28)
        }

        fun makeBtn(label: String, onClick: () -> Unit): Button {
            return Button(this).apply {
                text = label
                isAllCaps = false
                setOnClickListener { onClick() }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = 18 }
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

        val aiHeader = TextView(this).apply {
            text = "✨ AI Myanglish & ပုဒ်ဖြတ် (Optional)"
            textSize = 16f
            setTextColor(Color.parseColor("#8B5CF6"))
            setPadding(0, 20, 0, 8)
        }

        val aiDesc = TextView(this).apply {
            text = "API Key ထည့်ထားရင် Keyboard ပေါ်က ✨ ခလုတ်နှိပ်ပြီး တစ်ဆက်တည်းရေးထားတဲ့ Myanglish ဝါကျရှည်တွေကို နေရာခြား၊ ၊ ။ တပ်ပြီး မြန်မာစာ တန်းပြောင်းနိုင်ပါတယ်။"
            textSize = 12f
            setPadding(0, 0, 0, 12)
        }

        val apiKeyInput = EditText(this).apply {
            hint = "Gemini API Key (AIza...)"
            setText(GeminiAiHelper.getApiKey(this@MainActivity))
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
        }

        val modelInput = EditText(this).apply {
            hint = "Model (ဥပမာ- gemini-2.5-flash-lite)"
            setText(GeminiAiHelper.getModel(this@MainActivity))
            inputType = InputType.TYPE_CLASS_TEXT
        }

        val btnSaveAi = makeBtn("AI Settings သိမ်းမယ်") {
            GeminiAiHelper.saveSettings(
                this,
                apiKeyInput.text.toString(),
                modelInput.text.toString()
            )
            Toast.makeText(this, "AI Settings သိမ်းပြီးပါပြီ", Toast.LENGTH_SHORT).show()
        }

        val testHeader = TextView(this).apply {
            text = "စမ်းသပ်ရန် Box များ"
            textSize = 15f
            setPadding(0, 20, 0, 8)
        }

        val testBox = EditText(this).apply {
            hint = "Myanglish စမ်းရိုက် (ဥပမာ- ngakodinyelotemharaloteayanmyartl)..."
            minLines = 3
            setPadding(20, 20, 20, 20)
        }

        val numTestBox = EditText(this).apply {
            hint = "Number Pad စမ်းရန် (ဒီမှာနှိပ်ရင် ဂဏန်းကီးဘုတ်ပဲ ပေါ်မယ်)"
            inputType = InputType.TYPE_CLASS_NUMBER
            setPadding(20, 20, 20, 20)
        }

        root.addView(title)
        root.addView(subtitle)
        root.addView(btnEnable)
        root.addView(btnSelect)
        root.addView(btnMic)
        root.addView(aiHeader)
        root.addView(aiDesc)
        root.addView(apiKeyInput)
        root.addView(modelInput)
        root.addView(btnSaveAi)
        root.addView(testHeader)
        root.addView(testBox)
        root.addView(numTestBox)

        setContentView(ScrollView(this).apply { addView(root) })
    }
}
'''
}


def main():
    print(">>> Generating MyanglishBoard v2.1 Android project...")
    for path, content in FILES.items():
        write_file(path, content)
    export_myanmar_asr()
    print(">>> Done! Ready for Gradle build.")


if __name__ == "__main__":
    main()
