import os
import shutil
from pathlib import Path

import boto3
import mlflow
import pandas as pd

from src.models import run_experiments
from src.utils import load_config, resolve_path

def sync_s3_to_dir(bucket: str, prefix: str, local_dir: Path) -> None:
    if not bucket:
        return
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            dest_path = local_dir / key[len(prefix) + 1 :]
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(dest_path))

def sync_dir_to_s3(local_dir: Path, bucket: str, prefix: str) -> None:
    if not local_dir.exists() or not bucket:
        return
    s3 = boto3.client("s3")
    for file_path in local_dir.rglob("*"):
        if file_path.is_file():
            rel_key = f"{prefix}/{file_path.relative_to(local_dir).as_posix()}"
            s3.upload_file(str(file_path), bucket, rel_key)

def main():
    cfg = load_config()
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "")
    mlflow_exp = os.getenv("MLFLOW_EXPERIMENT_NAME", "conlang-translator-pos-tagger")
    s3_bucket = os.getenv("S3_BUCKET_NAME", "")
    s3_root = os.getenv("S3_ROOT_PREFIX", "conlang-translator").strip("/")
    sm_model_dir = Path(os.getenv("SM_MODEL_DIR", "/opt/ml/model"))

    artifacts_dir = resolve_path(cfg["paths"]["artifacts_prod"])
    logs_dir = resolve_path(cfg["paths"]["logs"])
    figures_dir = resolve_path(cfg["paths"]["figures"])
    runs_csv_path = resolve_path(cfg["paths"]["runs_csv"])
    epochs_csv_path = resolve_path(cfg["paths"]["epochs_csv"])
    metrics_json_path = artifacts_dir / cfg["runtime"]["metrics_file"]

    if s3_bucket:
        sync_s3_to_dir(s3_bucket, f"{s3_root}/artifacts/production", artifacts_dir)
        sync_s3_to_dir(s3_bucket, f"{s3_root}/logs", logs_dir)

    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(mlflow_exp)

    all_metrics = run_experiments(force_overwrite=False)

    if mlflow_uri:
        runs_df = pd.read_csv(runs_csv_path) if runs_csv_path.exists() else pd.DataFrame()
        epochs_df = pd.read_csv(epochs_csv_path) if epochs_csv_path.exists() else pd.DataFrame()

        if not runs_df.empty:
            for _, row in runs_df.iterrows():
                run_label = f"{row.get('model_family', 'model')}_{row.get('run_name', row.get('run_uuid', 'run'))}"
                with mlflow.start_run(run_name=str(run_label)):
                    for col, val in row.items():
                        if pd.isna(val):
                            continue
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            mlflow.log_metric(str(col), float(val))
                        else:
                            mlflow.log_param(str(col), str(val))

                    run_uuid = row.get("run_uuid")
                    if run_uuid and not epochs_df.empty and "run_uuid" in epochs_df.columns:
                        sub_epochs = epochs_df[epochs_df["run_uuid"] == run_uuid]
                        step_col = next((c for c in ["epoch", "iteration", "step"] if c in sub_epochs.columns), None)
                        for idx, ep_row in sub_epochs.iterrows():
                            step_val = int(ep_row[step_col]) if step_col and pd.notna(ep_row[step_col]) else int(idx)
                            for ep_col, ep_val in ep_row.items():
                                if ep_col not in ("run_uuid", step_col) and isinstance(ep_val, (int, float)) and pd.notna(ep_val):
                                    mlflow.log_metric(f"curve_{ep_col}", float(ep_val), step=step_val)

        for model_key, model_cfg in cfg.get("models", {}).items():
            if not model_cfg.get("enabled", True):
                continue
            display_name = model_cfg["display_name"]
            res = all_metrics.get(display_name, {})
            with mlflow.start_run(run_name=f"CHAMPION_{display_name}"):
                mlflow.log_param("model_key", model_key)
                mlflow.log_param("display_name", display_name)
                mlflow.log_param("data_source", res.get("data_source", "ud_ewt"))
                for k, v in res.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        mlflow.log_metric(str(k), float(v))

                model_file = artifacts_dir / model_cfg.get("artifact_name", "")
                if model_file.exists():
                    mlflow.log_artifact(str(model_file), artifact_path="model")

                log_file = logs_dir / model_cfg.get("log_file", "")
                if log_file.exists():
                    mlflow.log_artifact(str(log_file), artifact_path="logs")

                if runs_csv_path.exists():
                    mlflow.log_artifact(str(runs_csv_path), artifact_path="logs")
                if epochs_csv_path.exists():
                    mlflow.log_artifact(str(epochs_csv_path), artifact_path="logs")
                if metrics_json_path.exists():
                    mlflow.log_artifact(str(metrics_json_path), artifact_path="metrics")

    if os.getenv("SM_MODEL_DIR"):
        shutil.copytree(artifacts_dir, sm_model_dir / "production", dirs_exist_ok=True)
        shutil.copytree(logs_dir, sm_model_dir / "logs", dirs_exist_ok=True)

    if s3_bucket:
        sync_dir_to_s3(artifacts_dir, s3_bucket, f"{s3_root}/artifacts/production")
        sync_dir_to_s3(logs_dir, s3_bucket, f"{s3_root}/logs")
        sync_dir_to_s3(figures_dir, s3_bucket, f"{s3_root}/figures")

if __name__ == "__main__":
    main()
