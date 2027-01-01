"""Request and response schemas for scientific analysis endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt


class _BaseAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: StrictInt | str = 0


class PreviewResponse(BaseModel):
    dataset_id: str
    channel_index: int
    channel_name: str
    num_channels: int
    total_samples: int
    offset: int
    returned_samples: int
    sampling_rate_hz: float | None = None
    duration_s: float | None = None
    units: str | None = None
    samples: list[float | None]
    non_finite_indices: list[int] = Field(default_factory=list)
    times: list[float] | None = None
    time_unit: str


class FFTRequest(_BaseAnalysisRequest):
    window: str = "hann"
    n_fft: StrictInt | None = Field(default=None, ge=2)
    remove_mean: StrictBool = False


class FFTResponse(BaseModel):
    analysis_id: str
    dataset_id: str
    channel_index: int
    channel_name: str
    frequencies: list[float]
    amplitudes: list[float]
    frequency_unit: str
    amplitude_unit: str
    sampling_rate_hz: float | None = None
    n_samples: int
    n_fft: int
    zero_padded: bool
    window_name: str
    coherent_gain: float
    frequency_resolution: float
    bin_spacing: float
    effective_parameters: dict[str, Any]
    scientific_notes: list[str] = Field(default_factory=list)


class PeaksRequest(_BaseAnalysisRequest):
    window: str = "hann"
    n_fft: StrictInt | None = Field(default=None, ge=2)
    remove_mean: StrictBool = False
    max_peaks: StrictInt | None = Field(default=5, ge=0)
    min_height: float | None = Field(default=None, ge=0.0)
    min_prominence: float | None = Field(default=None, ge=0.0)
    min_distance: StrictInt = Field(default=1, ge=1)
    exclude_dc: StrictBool = True


class PeakItem(BaseModel):
    frequency: float
    amplitude: float
    bin_index: int
    frequency_unit: str


class PeaksResponse(BaseModel):
    analysis_id: str
    dataset_id: str
    channel_index: int
    channel_name: str
    peaks: list[PeakItem]
    peak_count: int
    frequency_unit: str
    amplitude_unit: str
    sampling_rate_hz: float | None = None
    frequency_resolution: float
    bin_spacing: float
    effective_parameters: dict[str, Any]


class WelchRequest(_BaseAnalysisRequest):
    window: str = "hann"
    nperseg: StrictInt | None = Field(default=None, ge=2)
    noverlap: StrictInt | None = Field(default=None, ge=0)
    n_fft: StrictInt | None = Field(default=None, ge=2)
    detrend: Literal["constant", "linear"] | StrictBool = "constant"


class WelchResponse(BaseModel):
    analysis_id: str
    dataset_id: str
    channel_index: int
    channel_name: str
    frequencies: list[float]
    psd: list[float]
    frequency_unit: str
    psd_unit: str
    sampling_rate_hz: float | None = None
    n_samples: int
    nperseg: int
    noverlap: int
    n_fft: int
    window_name: str
    effective_parameters: dict[str, Any]
    scientific_notes: list[str] = Field(default_factory=list)


class STFTRequest(_BaseAnalysisRequest):
    window: str = "hann"
    nperseg: StrictInt | None = Field(default=None, ge=2)
    noverlap: StrictInt | None = Field(default=None, ge=0)
    n_fft: StrictInt | None = Field(default=None, ge=2)
    detrend: Literal["constant", "linear"] | StrictBool = False
    boundary: Literal["even", "odd", "constant", "zeros"] | None = "zeros"
    padded: StrictBool = True


class STFTResponse(BaseModel):
    analysis_id: str
    dataset_id: str
    channel_index: int
    channel_name: str
    frequencies: list[float]
    times: list[float]
    magnitude: list[list[float]]
    shape: list[int]
    frequency_unit: str
    time_unit: str
    sampling_rate_hz: float | None = None
    n_samples: int
    nperseg: int
    noverlap: int
    hop_size: int
    n_fft: int
    window_name: str
    boundary: str | None = None
    padded: bool
    scaling: Literal["spectrum"] = "spectrum"
    effective_parameters: dict[str, Any]
    scientific_notes: list[str] = Field(default_factory=list)


class FeaturesRequest(_BaseAnalysisRequest):
    window: str = "hann"
    n_fft: StrictInt | None = Field(default=None, ge=2)
    remove_mean: StrictBool = True
    exclude_dc: StrictBool = True


class FeaturesResponse(BaseModel):
    analysis_id: str
    dataset_id: str
    channel_index: int
    channel_name: str
    features: dict[str, Any]
    effective_parameters: dict[str, Any]
    scientific_notes: list[str] = Field(default_factory=list)
