"""
Cleans the local voice agent down to what it needs, and installs the cleaned code.

    python scripts\\cleanup_local_agent.py            shows what would be done (changes nothing)
    python scripts\\cleanup_local_agent.py --apply    does it (makes a full backup first)

What --apply does, in this order:
  1. Backup     the whole project folder to D:\\Agent_AI_backup_<date-time> (models included)
  2. New code   copies the cleaned files from _incoming_clean into place, deletes the obsolete ones
               (Sarvam ear/voice, Ollama brain, old pipeline copies)
  3. Project    deletes installer files, old _incoming* / before_* folders, inventory files,
               temporary audio and the old cached audio (rebuild with scripts\\build_audio_cache.py)
  4. Model cache deletes Hugging Face models the agent does not use (Whisper, Qwen, DeepSeek,
               SpeechBrain, PyTorch e5 ...) and the duplicate copies left by fix_hf_links.py
  5. Packages   uninstalls Python packages nothing uses any more (only if no kept package needs them)
  6. Ollama     stops it, uninstalls it and deletes its models
"""
import os
import re
import sys
import time
import shutil
import argparse
import subprocess
from pathlib import Path
from collections import defaultdict

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if ROOT.name == "_incoming_clean":          # run from the unpacked update: the project is one level up
    ROOT = ROOT.parent
INCOMING = ROOT / "_incoming_clean"

# cleaned file in _incoming_clean -> place in the project
NEW_FILES = {
    "agent/__init__.py": "agent/__init__.py",
    "agent/config.py": "agent/config.py",
    "agent/realtime_pipeline.py": "agent/realtime_pipeline.py",
    "agent/local_speech.py": "agent/local_speech.py",
    "agent/brain_onnx.py": "agent/brain_onnx.py",
    "agent/vector_store.py": "agent/vector_store.py",
    "ws_server.py": "ws_server.py",
    "voice_chat.py": "voice_chat.py",
    "scripts/build_audio_cache.py": "scripts/build_audio_cache.py",
    "scripts/check_agent.py": "scripts/check_agent.py",
    "scripts/get_brain_onnx.py": "scripts/get_brain_onnx.py",
    "requirements.txt": "requirements.txt",
    "env.txt": ".env",
}
OBSOLETE_FILES = [
    "agent/brain.py", "agent/ear.py", "agent/voice.py", "agent/brain_ct2.py",
    "agent/realtime_pipeline.before_ct2.py", "agent/calculator.py",
    "install_brain.ps1", "install_session.ps1", "install_update.ps1", "install_clean.ps1",
    "session_update.zip", "inventory.txt", "scripts/inventory.py", "scripts/convert_brain_ct2.py",
]
OBSOLETE_DIRS = ["_incoming", "_incoming_brain", "_incoming_update", "before_brain", "before_session",
                 "before_switch", "before_ct2"]
EMPTY_DIRS = ["temp_audio", "audio_cache"]          # contents deleted, folder kept

HF_REMOVE = [
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "Systran/faster-whisper-small", "Systran/faster-whisper-base",
    "Systran/faster-whisper-base.en", "Systran/faster-whisper-tiny.en",
    "intfloat/multilingual-e5-small",                       # the agent uses the ONNX copy in models_cache
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "speechbrain/lang-id-voxlingua107-ecapa",               # the agent uses the ONNX copy in models_cache
]
HF_DEDUP = ["ai4bharat/indic-conformer-600m-multilingual", "istupakov/parakeet-tdt-0.6b-v2-onnx"]
HF_KEEP = HF_DEDUP

PIP_REMOVE = ["ctranslate2", "faster-whisper", "av", "sentence-transformers", "scikit-learn", "joblib",
              "threadpoolctl", "HyperPyYAML", "ruamel.yaml", "ruamel.yaml.clib"]


def human(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def folder_size(path: Path) -> int:
    total = 0
    for dp, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


class Plan:
    def __init__(self, apply: bool):
        self.apply = apply
        self.freed = 0

    def say(self, text: str):
        print(("  DONE  " if self.apply else "  WOULD ") + text)

    def remove_path(self, path: Path, label: str = ""):
        if not path.exists():
            return
        size = folder_size(path) if path.is_dir() else path.stat().st_size
        self.freed += size
        self.say(f"delete {label or path}  ({human(size)})")
        if self.apply:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()


def step_backup(plan: Plan):
    print("\n1. Backup")
    target = ROOT.parent / f"{ROOT.name}_backup_{time.strftime('%Y-%m-%d_%H%M')}"
    plan.say(f"copy the whole project to {target}  ({human(folder_size(ROOT))})")
    if plan.apply:
        shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns("__pycache__"))
        dst = sum(len(f) for _, _, f in os.walk(target))
        print(f"        backup check: {dst} files copied")
        if dst == 0:
            raise SystemExit("Backup failed: nothing was copied. Nothing else was changed.")


def step_code(plan: Plan):
    print("\n2. New code")
    missing = [s for s in NEW_FILES if not (INCOMING / s).exists()]
    if missing:
        raise SystemExit(f"Missing in {INCOMING}: {', '.join(missing)}. Run the installer first.")
    for src, dst in NEW_FILES.items():
        plan.say(f"install {dst}")
        if plan.apply:
            (ROOT / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(INCOMING / src, ROOT / dst)
    for rel in OBSOLETE_FILES:
        plan.remove_path(ROOT / rel, rel)


def step_project(plan: Plan):
    print("\n3. Project folder")
    for rel in OBSOLETE_DIRS:
        plan.remove_path(ROOT / rel, rel + "\\")
    for rel in EMPTY_DIRS:
        folder = ROOT / rel
        if folder.exists():
            size = folder_size(folder)
            plan.freed += size
            plan.say(f"empty {rel}\\  ({human(size)})")
            if plan.apply:
                for item in folder.iterdir():
                    shutil.rmtree(item, ignore_errors=True) if item.is_dir() else item.unlink()
    for pyc in [p for p in ROOT.rglob("__pycache__") if p.is_dir()]:
        plan.remove_path(pyc, str(pyc.relative_to(ROOT)))


def step_hf_cache(plan: Plan):
    print("\n4. Hugging Face model cache")
    try:
        from huggingface_hub import scan_cache_dir
        repos = scan_cache_dir().repos
    except Exception as e:
        print(f"  skipped: cannot read the cache ({e})")
        return
    for repo in repos:
        if repo.repo_id in HF_REMOVE:
            plan.remove_path(Path(repo.repo_path), repo.repo_id)
    for repo in repos:
        if repo.repo_id not in HF_DEDUP:
            continue
        base = Path(repo.repo_path)
        linked = {os.path.realpath(p) for p in (base / "snapshots").rglob("*") if p.is_symlink()}
        spare = [b for b in (base / "blobs").glob("*") if b.is_file() and os.path.realpath(b) not in linked]
        size = sum(b.stat().st_size for b in spare)
        if spare:
            plan.freed += size
            plan.say(f"delete {len(spare)} duplicate files of {repo.repo_id}  ({human(size)})")
            if plan.apply:
                for b in spare:
                    b.unlink()
    other = [r.repo_id for r in repos if r.repo_id not in HF_REMOVE + HF_KEEP]
    if other:
        print(f"  kept (not known to this script): {', '.join(other)}")


def step_packages(plan: Plan):
    print("\n5. Python packages")
    from importlib.metadata import distributions

    def norm(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    installed = {norm(d.metadata["Name"]): d.metadata["Name"] for d in distributions()}
    needed_by = defaultdict(set)
    for d in distributions():
        for req in d.requires or []:
            if "extra ==" in req:
                continue
            dep = norm(re.split(r"[ ;<>=!~\[(]", req.strip(), maxsplit=1)[0])
            needed_by[dep].add(norm(d.metadata["Name"]))
    remove = {norm(p) for p in PIP_REMOVE if norm(p) in installed}
    changed = True
    while changed:
        changed = False
        for pkg in sorted(remove):
            users = needed_by[pkg] - remove
            if users:
                remove.discard(pkg)
                changed = True
                print(f"  keep {installed[pkg]} (needed by {', '.join(sorted(users))})")
    if not remove:
        print("  nothing to remove")
        return
    names = [installed[p] for p in sorted(remove)]
    plan.say("pip uninstall " + " ".join(names))
    if plan.apply:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *names], check=False)
        check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
        print("        pip check: " + (check.stdout.strip() or check.stderr.strip() or "OK"))


def step_ollama(plan: Plan):
    print("\n6. Ollama")
    home_models = Path.home() / ".ollama"
    program = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "Ollama"
    uninstaller = program / "unins000.exe"
    if not program.exists() and not home_models.exists():
        print("  not installed")
        return
    plan.say("stop Ollama")
    if plan.apply and sys.platform == "win32":
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-Process ollama* -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
        time.sleep(2)
    if uninstaller.exists():
        plan.say(f"uninstall Ollama ({uninstaller})")
        if plan.apply:
            subprocess.run([str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], check=False)
            time.sleep(3)
    elif program.exists():
        print("  uninstaller not found: remove Ollama in Windows Settings -> Apps after this script")
    plan.remove_path(home_models, str(home_models) + "  (Ollama models)")
    if plan.apply and program.exists():
        shutil.rmtree(program, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Clean the local voice agent")
    parser.add_argument("--apply", action="store_true", help="really do it (default: only show)")
    args = parser.parse_args()
    plan = Plan(args.apply)
    print("=" * 70)
    print(" CLEANUP " + ("(applying)" if args.apply else "(preview only: nothing is changed)"))
    print(f" Project: {ROOT}")
    print("=" * 70)
    if args.apply:
        step_backup(plan)
    step_code(plan)
    step_project(plan)
    step_hf_cache(plan)
    step_packages(plan)
    step_ollama(plan)
    print("\n" + "=" * 70)
    print(f" Space {'freed' if args.apply else 'to free'}: about {human(plan.freed)}")
    if args.apply:
        print(" Next:  python scripts\\build_audio_cache.py   then   python scripts\\check_agent.py")
        print(f" When all works, you can delete {INCOMING.name}\\ and the backup folder.")
    else:
        print(" Nothing was changed. To do it:  python scripts\\cleanup_local_agent.py --apply")
    print("=" * 70)


if __name__ == "__main__":
    main()
