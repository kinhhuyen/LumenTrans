from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent
DIST_ROOT = PROJECT_ROOT / "dist"
DIST_APP_DIR = DIST_ROOT / "LumenTrans"
BUILD_ROOT = PROJECT_ROOT / "build"
RELEASE_DIR = PROJECT_ROOT / "release"
RELEASE_ZIP = RELEASE_DIR / "LumenTrans_Windows_Portable.zip"

FORBIDDEN_FILENAMES = {
    "config.json",
    ".env",
    "translation_cache.db",
    "translation_cache.db-wal",
    "translation_cache.db-shm",
}
FORBIDDEN_SUFFIXES = {".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".log"}
SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}"),
    re.compile(r"\bgsk_[0-9A-Za-z_\-]{16,}"),
)
TEXT_SCAN_SUFFIXES = {
    ".py", ".json", ".yaml", ".yml", ".txt", ".md", ".ini", ".cfg", ".bat", ".env", ".toml",
}


def _load_dev_api_keys() -> list[str]:
    """Read dev API key strings from local config.json strictly for leak verification (never printed)."""
    cfg_path = PROJECT_ROOT / "config.json"
    if not cfg_path.exists():
        return []
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw = str(data.get("api_key", "") or "").strip()
    except Exception:
        return []
    keys: list[str] = []
    for part in re.split(r"[\r\n,;]+", raw):
        cleaned = part.strip()
        if len(cleaned) >= 10:
            keys.append(cleaned)
    return keys


def run_pyinstaller_build() -> None:
    for d in (DIST_APP_DIR, BUILD_ROOT):
        if d.exists():
            shutil.rmtree(d)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "LumenTrans",
        # Bundle RapidOCR ONNX models, YAML configs, and ONNXRuntime binaries/modules cleanly
        "--collect-data",
        "rapidocr",
        "--collect-all",
        "onnxruntime",
        "--collect-submodules",
        "rapidocr.cal_rec_boxes",
        "--collect-submodules",
        "rapidocr.ch_ppocr_cls",
        "--collect-submodules",
        "rapidocr.ch_ppocr_det",
        "--collect-submodules",
        "rapidocr.ch_ppocr_rec",
        "--collect-submodules",
        "rapidocr.inference_engine.onnxruntime",
        "--collect-submodules",
        "rapidocr.utils",
        "--collect-submodules",
        "strategies",
        "--hidden-import",
        "rapidocr",
        "--hidden-import",
        "rapidocr.main",
        "--hidden-import",
        "rapidocr.inference_engine.base",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "mss",
        "--hidden-import",
        "keyboard",
        "--hidden-import",
        "PIL",
        "--hidden-import",
        "requests",
        "--hidden-import",
        "pyclipper",
        "--hidden-import",
        "shapely",
        "--hidden-import",
        "yaml",
        "--hidden-import",
        "omegaconf",
        # Exclude unused heavy ML/scientific backends so portable .zip stays compact & fast
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "tensorflow",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "pandas",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "IPython",
        "--exclude-module",
        "jupyter",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "setuptools",
        "--exclude-module",
        "rapidocr.inference_engine.pytorch",
        "--exclude-module",
        "rapidocr.inference_engine.paddle",
        "--exclude-module",
        "rapidocr.inference_engine.openvino",
        "--exclude-module",
        "rapidocr.inference_engine.mnn",
        "--exclude-module",
        "rapidocr.inference_engine.tensorrt",
        str(PROJECT_ROOT / "main.py"),
    ]
    print("[BUILD] Running PyInstaller...")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    # Copy ONLY clean template config.example.json (empty API keys) + README.md into portable folder
    example_src = PROJECT_ROOT / "config.example.json"
    if example_src.exists():
        shutil.copy2(example_src, DIST_APP_DIR / "config.example.json")
    readme_src = PROJECT_ROOT / "README.md"
    if readme_src.exists():
        shutil.copy2(readme_src, DIST_APP_DIR / "README.md")


def verify_dist_security(target_dir: Path) -> None:
    """Audit dist/LumenTrans/ for forbidden files or any leaked API key strings."""
    if not target_dir.exists():
        raise RuntimeError(f"Distribution directory missing: {target_dir}")

    dev_keys = _load_dev_api_keys()
    violations: list[str] = []

    for path in target_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(target_dir)
        lower_name = path.name.lower()
        if lower_name in FORBIDDEN_FILENAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"Forbidden file present: {rel}")
            continue

        if path.suffix.lower() in TEXT_SCAN_SUFFIXES and path.stat().st_size <= 5 * 1024 * 1024:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for dev_k in dev_keys:
                if dev_k in content:
                    violations.append(f"Dev API key matched inside: {rel}")
            for pat in SECRET_PATTERNS:
                if pat.search(content):
                    violations.append(f"Secret token pattern ({pat.pattern}) matched inside: {rel}")

    if violations:
        raise RuntimeError("SECURITY AUDIT FAILED:\n  - " + "\n  - ".join(violations))
    print(f"[SECURITY] Verified clean: 0 forbidden files, 0 API keys in {target_dir}")


def smoke_test_exe(app_dir: Path) -> None:
    """Launch LumenTrans.exe briefly to verify zero missing DLL/module crashes, then clean generated files."""
    exe_path = app_dir / "LumenTrans.exe"
    if not exe_path.exists():
        raise RuntimeError(f"Executable not found: {exe_path}")

    print(f"[SMOKE] Launching {exe_path} for startup check...")
    proc = subprocess.Popen([str(exe_path)], cwd=str(app_dir))
    try:
        time.sleep(3.5)
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(f"LumenTrans.exe exited prematurely with code {exit_code}")
        # Verify frozen mode created config.json and translation_cache.db right next to LumenTrans.exe
        gen_cfg = app_dir / "config.json"
        if gen_cfg.exists():
            parsed = json.loads(gen_cfg.read_text(encoding="utf-8"))
            if str(parsed.get("api_key", "")).strip() != "":
                raise RuntimeError("Auto-generated config.json next to .exe had a non-empty api_key!")
        print("[SMOKE] LumenTrans.exe started cleanly and remained healthy!")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        # Clean up any runtime files generated during the smoke check so the zip stays spotless
        for fname in (
            "config.json",
            "translation_cache.db",
            "translation_cache.db-wal",
            "translation_cache.db-shm",
        ):
            fpath = app_dir / fname
            if fpath.exists():
                for _ in range(5):
                    try:
                        fpath.unlink()
                        break
                    except OSError:
                        time.sleep(0.2)


def package_release_zip(app_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    print(f"[PACKAGE] Compressing {app_dir} -> {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(app_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path("LumenTrans") / file_path.relative_to(app_dir)
                zf.write(file_path, arcname.as_posix())
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PACKAGE] Created {zip_path} ({size_mb:.1f} MB)")


def main() -> int:
    run_pyinstaller_build()
    smoke_test_exe(DIST_APP_DIR)
    verify_dist_security(DIST_APP_DIR)
    package_release_zip(DIST_APP_DIR, RELEASE_ZIP)
    print("[DONE] Portable Windows release ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
