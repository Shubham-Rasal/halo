"""Modal functions for the Blender task: score scripts in headless Blender (bpy 4.5), sample a model with vLLM,
and train with Halo's SFT script. Deploy once: modal deploy scripts/blender_bpy/modal_app.py"""

import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

HERE = Path(__file__).parent
REPO = HERE.parent.parent
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"

app = modal.App("halo-blender-bpy")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

blender_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libxrender1",
        "libxxf86vm1",
        "libxfixes3",
        "libxi6",
        "libxkbcommon0",
        "libsm6",
        "libgl1",
        "libegl1",
        "libgomp1",
    )
    .pip_install("bpy==4.5.*")
    .add_local_file(HERE / "bl_check.py", "/bl/bl_check.py")
)
# vLLM 0.32 from Halo's rollout image, run as a subprocess beside the trainer image's Python
vllm_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("python3 -m venv --without-pip /opt/vllm-env")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        ]
    )
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file(HERE / "vllm_sample.py", "/bl/vllm_sample.py")
)
train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(REPO, "/work", ignore=[".git", "**/__pycache__", "**/results/**", "*.png"])
)


def _score_one(item):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "task.json").write_text(json.dumps(item["task"]))
        Path(d, "s.py").write_text(item["script"])
        try:
            p = subprocess.run(
                ["python", "/bl/bl_check.py", f"{d}/task.json", f"{d}/s.py", f"{d}/o.json"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=d,
            )
            if Path(d, "o.json").exists():
                return json.loads(Path(d, "o.json").read_text())
            return {"ran": False, "error": f"no result: {p.stderr[-300:]}", "passed": [], "score": 0.0}
        except subprocess.TimeoutExpired:
            return {"ran": False, "error": "timeout", "passed": [], "score": 0.0}


@app.function(image=blender_image, cpu=16, memory=32768, timeout=3600)
def score(items: list[dict]) -> list[dict]:
    """Each item is {task, script}; one fresh Blender process per script, 30 s limit."""
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(_score_one, items))


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": vol}, timeout=3600)
def sample(
    prompts: list[str],
    model: str = BASE_MODEL,
    n: int = 4,
    temperature: float = 1.0,
    max_tokens: int = 1024,
    seed: int = 0,
) -> dict:
    vol.reload()
    Path("/tmp/in.json").write_text(
        json.dumps(
            {
                "prompts": prompts,
                "model": model,
                "n": n,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
            }
        )
    )
    env = {
        **os.environ,
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PYTHONSAFEPATH": "1",
        "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    p = subprocess.run(
        ["/opt/vllm-env/bin/python", "/bl/vllm_sample.py", "/tmp/in.json", "/tmp/out.json"],
        env=env,
        cwd="/",
        capture_output=True,
        text=True,
    )
    vol.commit()
    if p.returncode:
        raise RuntimeError(p.stdout[-3000:] + p.stderr[-5000:])
    return json.loads(Path("/tmp/out.json").read_text())


@app.function(image=train_image, gpu="B200", volumes={"/mnt/halo": vol}, timeout=3 * 3600)
def train(config: str, out_dir: str, merged_dir: str, script: str = "scripts/training/sft.py") -> dict:
    """A Halo training script (SFT by default, or offline GRPO) on one B200 from the mounted checkout, then merge the
    last adapter checkpoint into its base model."""
    subprocess.run(["rm", "-rf", out_dir], check=True)
    t, lines = time.perf_counter(), []

    def run(cmd):
        p = subprocess.Popen(
            cmd,
            cwd="/work",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONPATH": "/work"},
        )
        for line in p.stdout:
            lines.append(f"[{time.perf_counter() - t:7.1f}s] {line}")
            print(lines[-1], end="", flush=True)
        return p.wait()

    code = run(["python", script, config, f"--output_dir={out_dir}", "--report_to=none"])
    merge_code = None
    if code == 0:
        last = max(Path(out_dir).glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
        merge_code = run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(last),
                "--output_dir",
                merged_dir,
            ]
        )
    vol.commit()
    return {"code": code, "merge_code": merge_code, "wall_s": round(time.perf_counter() - t, 1), "log": "".join(lines)}
