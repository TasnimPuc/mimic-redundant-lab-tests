from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # --- data: MIMIC-IV hosp.labevents on BigQuery (physionet-data), FULL table ---
    hosp_dataset: str = ""                # "" = auto-detect newest (mimiciv_3_1_hosp, mimiciv_hosp, ...)
    top_k_tests: int = 25                 # most frequent numeric tests with a reference range
    max_gap_hours: float = 168.0          # previous result of the same test must be within 7 days
    split: tuple = (0.8, 0.1, 0.1)        # by patient (subject_id)
    seed: int = 42

    # --- neural model (item embedding + MLP) ---
    emb_dim: int = 16
    hidden: tuple = (256, 256, 128)
    dropout: float = 0.1
    batch_size: int = 16384
    lr: float = 2e-3
    epochs: int = 4
    patience: int = 2
    val_monitor_rows: int = 2_000_000     # validation rows scored after every epoch (all rows are used for thresholds)
    data_on_gpu: bool = True              # float16 features on the GPU (~4 GB for the full table)

    # --- XGBoost baseline (full training set, GPU, resumable) ---
    run_xgb: bool = True
    xgb_rounds: int = 600
    xgb_depth: int = 8
    xgb_lr: float = 0.1
    xgb_save_every: int = 25              # boosting rounds between checkpoints

    # --- evaluation ---
    target_precisions: tuple = (0.95, 0.98, 0.99)   # "skip" only when P(normal) is this reliable on validation
    main_precision: float = 0.98
    n_boot: int = 100

    # --- outputs + checkpoints (private GCS bucket, auto-created) ---
    work_dir: str = "/kaggle/working/labs"
    cache_dir: str = "/tmp/labs_cache"
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "mimic-redundant-lab-tests"
    run_name: str = "main"
    local_store: str = ""
    ckpt_every_min: float = 10.0
    device: str = ""

    def datasets(self) -> dict:
        return {"hosp": (self.hosp_dataset, ["mimiciv_3_1_hosp", "mimiciv_hosp", "mimiciv_2_2_hosp"], "labevents")}

    def to_dict(self):
        return asdict(self)
