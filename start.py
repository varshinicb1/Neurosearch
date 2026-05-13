#!/usr/bin/env python3
"""
NeuroSearch Launcher — auto-installs deps, checks CUDA, starts server.
Run: python start.py
"""

import subprocess, sys, os, platform

def run(cmd, check=True):
    return subprocess.run(cmd, shell=True, check=check)

def pip_install(pkg):
    run(f"{sys.executable} -m pip install {pkg} --quiet")

print("""
╔═══════════════════════════════════════════════════════╗
║           N E U R O S E A R C H  BRAIN               ║
║      Autonomous Research Intelligence System          ║
╚═══════════════════════════════════════════════════════╝
""")

# ── Check Python version
if sys.version_info < (3, 10):
    print("❌  Python 3.10+ required")
    sys.exit(1)
print(f"✓  Python {sys.version.split()[0]}")

# ── Check CUDA / PyTorch
try:
    import torch
    cuda = torch.cuda.is_available()
    print(f"✓  PyTorch {torch.__version__} | CUDA: {'✓ ' + torch.cuda.get_device_name(0) if cuda else '✗ (CPU mode)'}")
except ImportError:
    print("⚠  PyTorch not found — installing CPU version (for GPU, install manually)")
    run(f"{sys.executable} -m pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet")

# ── Install requirements
print("📦  Checking dependencies…")
reqs = [
    "fastapi==0.110.0",
    "uvicorn[standard]==0.27.1",
    "aiofiles==23.2.1",
    "aiohttp==3.9.3",
    "pymupdf==1.24.0",
    "scikit-learn==1.4.0",
    "numpy==1.26.4",
    "networkx==3.2.1",
    "requests==2.31.0",
    "python-multipart==0.0.9",
]
for r in reqs:
    try:
        pkg = r.split("==")[0].replace("-","_").replace("[standard]","")
        __import__(pkg.replace("-","_"))
    except ImportError:
        print(f"   installing {r}…")
        pip_install(r)

print("✅  All dependencies ready\n")
print("🌐  Starting server at http://localhost:8765")
print("    Opening browser in 2 seconds…\n")

import threading, time, webbrowser
def open_browser():
    time.sleep(2.5)
    webbrowser.open("http://localhost:8765")

threading.Thread(target=open_browser, daemon=True).start()

os.chdir(os.path.dirname(os.path.abspath(__file__)))
run(f"{sys.executable} app.py")
