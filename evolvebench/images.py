import subprocess
from pathlib import Path

from .harbor_cmd import quote_command


LOCAL_HARNESS_IMAGE = "evolvebench2-harness:local"


def is_remote_image(image: str) -> bool:
    return "/" in image and not image.startswith("localhost/")


def _repo_root() -> Path:
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[1],
    ]
    for candidate in candidates:
        if (candidate / "Dockerfile").is_file():
            return candidate
    return candidates[0]


def _dockerfile_path(task_dir: Path) -> Path:
    return task_dir / "environment" / "Dockerfile"


def get_task_base(task_dir: Path) -> str:
    dockerfile = _dockerfile_path(task_dir)
    if not dockerfile.is_file():
        raise FileNotFoundError(f"missing {dockerfile}")
    for line in dockerfile.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("FROM "):
            return stripped.removeprefix("FROM ").strip()
    raise ValueError(f"{dockerfile} has no FROM line")


def show_task_base(task_dir: Path) -> int:
    task_dir = task_dir.resolve()
    try:
        print(get_task_base(task_dir))
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


def set_task_base(task_dir: Path, image: str) -> int:
    task_dir = task_dir.resolve()
    dockerfile = _dockerfile_path(task_dir)
    if not dockerfile.is_file():
        print(f"ERROR: missing {dockerfile}")
        return 1

    lines = dockerfile.read_text(errors="replace").splitlines()
    updated = []
    replaced = False
    for line in lines:
        if not replaced and line.strip().startswith("FROM "):
            updated.append(f"FROM {image}")
            replaced = True
        else:
            updated.append(line)

    if not replaced:
        print(f"ERROR: {dockerfile} has no FROM line")
        return 1

    dockerfile.write_text("\n".join(updated) + "\n")
    kind = "remote" if is_remote_image(image) else "local"
    print(f"Set {dockerfile} base image to {image} ({kind})")
    return 0


def build_local(tag: str, *, dry_run: bool = False) -> int:
    harness_dir = _repo_root()
    cmd = ["docker", "build", "-t", tag, str(harness_dir)]
    print(quote_command(cmd))
    if dry_run:
        return 0
    return subprocess.run(cmd).returncode
