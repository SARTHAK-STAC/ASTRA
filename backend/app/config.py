"""Environment-configurable settings and resource limits for the ASTRA backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "datasets" / "raw"


def _env_int(name: str, default: int, *, min_value: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw)
    if value < min_value:
        raise ValueError(f"Environment variable {name} must be >= {min_value}, got {value}.")
    return value


def _env_hosts(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    hosts = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not hosts:
        raise ValueError(f"Environment variable {name} must contain at least one host.")
    return hosts


@dataclass(frozen=True)
class Settings:
    """Backend storage paths and resource protection limits.

    All limits are chosen to support ordinary scientific workloads while
    preventing accidental or malicious memory/response exhaustion.
    """

    data_root: Path = DEFAULT_RAW_DIR
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MiB
    max_total_storage_bytes: int = 1024 * 1024 * 1024  # 1 GiB cumulative quota
    max_preview_samples: int = 10_000
    max_fft_size: int = 1_048_576  # 2^20 points
    max_response_bins: int = 262_144  # max 1D array length returned in JSON
    max_stft_cells: int = 250_000  # max n_freqs * n_times elements returned in JSON
    max_stft_nperseg: int = 16_384
    max_stft_nfft: int = 32_768
    max_welch_nperseg: int = 65_536
    max_welch_nfft: int = 65_536
    max_peaks_limit: int = 200
    max_response_bytes: int = 16 * 1024 * 1024  # 16 MiB estimated JSON payload
    max_observation_upload_bytes: int = 256 * 1024 * 1024  # 256 MiB per observation file
    max_observation_storage_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB cumulative observation quota
    max_observation_block_elements: int = 65_536  # max float elements per JSON block response
    api_prefix: str = "/api/v1"
    app_name: str = "ASTRA Scientific Analysis API"
    app_version: str = "0.3.0"

    @property
    def uploads_dir(self) -> Path:
        return self.data_root / "uploads"

    @property
    def metadata_dir(self) -> Path:
        return self.data_root / "metadata"

    @property
    def analyses_dir(self) -> Path:
        return self.data_root / "analyses"

    @property
    def observations_dir(self) -> Path:
        return self.data_root / "observations"

    @property
    def observations_files_dir(self) -> Path:
        return self.observations_dir / "files"

    @property
    def observations_metadata_dir(self) -> Path:
        return self.observations_dir / "metadata"

    @property
    def observations_provenance_dir(self) -> Path:
        return self.observations_dir / "provenance"

    def ensure_directories(self) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.analyses_dir.mkdir(parents=True, exist_ok=True)
        self.observations_files_dir.mkdir(parents=True, exist_ok=True)
        self.observations_metadata_dir.mkdir(parents=True, exist_ok=True)
        self.observations_provenance_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> Settings:
        raw_root = os.environ.get("ASTRA_DATA_ROOT")
        data_root = Path(raw_root).resolve() if raw_root else DEFAULT_RAW_DIR
        return cls(
            data_root=data_root,
            allowed_hosts=_env_hosts("ASTRA_ALLOWED_HOSTS", cls.allowed_hosts),
            max_upload_bytes=_env_int("ASTRA_MAX_UPLOAD_BYTES", cls.max_upload_bytes),
            max_total_storage_bytes=_env_int(
                "ASTRA_MAX_TOTAL_STORAGE_BYTES", cls.max_total_storage_bytes
            ),
            max_preview_samples=_env_int("ASTRA_MAX_PREVIEW_SAMPLES", cls.max_preview_samples),
            max_fft_size=_env_int("ASTRA_MAX_FFT_SIZE", cls.max_fft_size),
            max_response_bins=_env_int("ASTRA_MAX_RESPONSE_BINS", cls.max_response_bins),
            max_stft_cells=_env_int("ASTRA_MAX_STFT_CELLS", cls.max_stft_cells),
            max_stft_nperseg=_env_int("ASTRA_MAX_STFT_NPERSEG", cls.max_stft_nperseg),
            max_stft_nfft=_env_int("ASTRA_MAX_STFT_NFFT", cls.max_stft_nfft),
            max_welch_nperseg=_env_int("ASTRA_MAX_WELCH_NPERSEG", cls.max_welch_nperseg),
            max_welch_nfft=_env_int("ASTRA_MAX_WELCH_NFFT", cls.max_welch_nfft),
            max_peaks_limit=_env_int("ASTRA_MAX_PEAKS_LIMIT", cls.max_peaks_limit),
            max_response_bytes=_env_int("ASTRA_MAX_RESPONSE_BYTES", cls.max_response_bytes),
            max_observation_upload_bytes=_env_int(
                "ASTRA_MAX_OBSERVATION_UPLOAD_BYTES", cls.max_observation_upload_bytes
            ),
            max_observation_storage_bytes=_env_int(
                "ASTRA_MAX_OBSERVATION_STORAGE_BYTES", cls.max_observation_storage_bytes
            ),
            max_observation_block_elements=_env_int(
                "ASTRA_MAX_OBSERVATION_BLOCK_ELEMENTS", cls.max_observation_block_elements
            ),
        )
