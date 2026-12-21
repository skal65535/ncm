import os

from huggingface_hub import HfApi, hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def maybe_push(files: list[tuple[str, str]], push_repo: str | None, msg: str) -> None:
    if not push_repo:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[push] HF_TOKEN not set; skipping Hub upload.", flush=True)
        return
    api = HfApi(token=token)
    for local_path, remote_path in files:
        print(f"[push] {local_path} -> {push_repo}/{remote_path}", flush=True)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=remote_path,
            repo_id=push_repo,
            repo_type="model",
            commit_message=msg,
        )


def ensure_file(local_path: str, remote_path: str, data_repo: str | None) -> str:
    if os.path.exists(local_path):
        return local_path
    if not data_repo:
        raise FileNotFoundError(f"Missing {local_path} and --data-repo not provided.")
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    print(f"[fetch] {data_repo}/{remote_path} -> {local_path}", flush=True)
    hf_hub_download(
        repo_id=data_repo,
        filename=remote_path,
        local_dir=os.path.join(ROOT, "artifacts"),
    )
    return local_path
