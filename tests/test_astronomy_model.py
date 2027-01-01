"""Unit tests for ASTRA v0.3 Stage 1 core scientific observation model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from astra.astronomy import (
    FOLD_AXIS_NAMES,
    SEARCH_AXIS_NAMES,
    CalibrationMetadata,
    FrequencyAxis,
    FrequencyOrder,
    IngestionProvenance,
    MetadataValidationError,
    ObservationBlock,
    ObservationDataset,
    ObservationMode,
    ObservationReader,
    PolarizationMetadata,
    PolarizationType,
    ReaderRegistry,
    SkyCoordinates,
    SourceFileIdentity,
    StructuralValidationError,
    TimeAxis,
    TimeEpoch,
    UnsupportedObservationFormatError,
    ValidationDiagnostic,
    ValidationSeverity,
    compute_file_sha256,
    validate_metadata,
    validate_observation,
    validate_processing_compatibility,
    validate_structure,
)


def test_search_and_fold_canonical_dataset_construction() -> None:
    # Search mode: (n_time, n_if, n_pol, n_chan)
    search_obs = ObservationDataset(
        observation_id="obs-search-1",
        data_format="sigproc_fil",
        mode=ObservationMode.SEARCH,
        shape=(1000, 2, 1, 64),
        axis_names=SEARCH_AXIS_NAMES,
        n_if=2,
        polarization=PolarizationMetadata(n_pol=1, pol_type=PolarizationType.INTENSITY, labels=("I",)),
        freq_axis=FrequencyAxis(n_chan=64, fch1_mhz=1500.0, foff_mhz=-1.5),
        time_axis=TimeAxis(n_samples=1000, tsamp_s=6.4e-5),
        tstart_mjd=TimeEpoch(imjd=60000, smjd=1234.5, offs=0.0, time_scale="utc", source="header"),
        coordinates=SkyCoordinates(ra_deg=83.633, dec_deg=22.014, frame="ICRS"),
        channel_weights=np.ones(64),
        valid_mask=np.ones(64, dtype=bool),
        calibration=CalibrationMetadata(scale_applied=False),
    )
    assert search_obs.freq_axis.order == FrequencyOrder.DESCENDING
    assert search_obs.freq_axis.channel_bandwidth_mhz == pytest.approx(1.5)
    assert search_obs.time_axis is not None
    assert search_obs.time_axis.duration_s == pytest.approx(1000 * 6.4e-5)
    assert search_obs.tstart_mjd is not None
    assert search_obs.tstart_mjd.mjd_float == pytest.approx(60000.0 + 1234.5 / 86400.0)
    assert search_obs.channel_weights is not None and not search_obs.channel_weights.flags.writeable
    assert search_obs.valid_mask is not None and not search_obs.valid_mask.flags.writeable

    # Fold mode: (n_subint, n_if, n_pol, n_chan, n_bin)
    subint_freqs = np.vstack(
        [
            np.linspace(1400.0, 1490.0, 16),
            np.linspace(1400.5, 1490.5, 16),
        ]
    )
    fold_obs = ObservationDataset(
        observation_id="obs-fold-1",
        data_format="psrfits",
        mode=ObservationMode.FOLD,
        shape=(2, 1, 4, 16, 128),
        axis_names=FOLD_AXIS_NAMES,
        n_if=1,
        polarization=PolarizationMetadata(
            n_pol=4, pol_type=PolarizationType.STOKES, labels=("I", "Q", "U", "V")
        ),
        freq_axis=FrequencyAxis(n_chan=16, centers_mhz=subint_freqs),
        subint_durations_s=np.array([10.0, 10.0]),
    )
    assert fold_obs.freq_axis.is_subint_dependent is True
    assert fold_obs.freq_axis.get_centers(1)[0] == pytest.approx(1400.5)
    with pytest.raises(MetadataValidationError, match="subint_index"):
        fold_obs.freq_axis.get_centers()


def test_invalid_dimensions_and_if_pol_separation() -> None:
    pol = PolarizationMetadata(n_pol=4, pol_type=PolarizationType.STOKES, labels=("I", "Q", "U", "V"))
    freq = FrequencyAxis(n_chan=8, fch1_mhz=1400.0, foff_mhz=1.0)

    # Wrong axis_names for mode
    with pytest.raises(StructuralValidationError, match="axis_names"):
        ObservationDataset(
            observation_id="bad-1",
            data_format="psrfits",
            mode=ObservationMode.FOLD,
            shape=(2, 1, 4, 8, 32),
            axis_names=SEARCH_AXIS_NAMES,
            n_if=1,
            polarization=pol,
            freq_axis=freq,
        )

    # Mismatched IF count vs shape[1]
    with pytest.raises(StructuralValidationError, match="n_if"):
        ObservationDataset(
            observation_id="bad-2",
            data_format="sigproc_fil",
            mode=ObservationMode.SEARCH,
            shape=(16, 2, 4, 8),
            axis_names=SEARCH_AXIS_NAMES,
            n_if=1,
            polarization=pol,
            freq_axis=freq,
        )

    # Mismatched polarization count vs shape[2]
    with pytest.raises(StructuralValidationError, match="n_pol"):
        ObservationDataset(
            observation_id="bad-3",
            data_format="sigproc_fil",
            mode=ObservationMode.SEARCH,
            shape=(16, 1, 2, 8),
            axis_names=SEARCH_AXIS_NAMES,
            n_if=1,
            polarization=pol,
            freq_axis=freq,
        )

    # Mismatched valid_mask dtype
    with pytest.raises(StructuralValidationError, match="bool"):
        ObservationDataset(
            observation_id="bad-4",
            data_format="sigproc_fil",
            mode=ObservationMode.SEARCH,
            shape=(16, 1, 4, 8),
            axis_names=SEARCH_AXIS_NAMES,
            n_if=1,
            polarization=pol,
            freq_axis=freq,
            valid_mask=np.ones(8, dtype=int),
        )


def test_time_scale_and_frequency_validation() -> None:
    # MJD without time_scale stays None (never assumes UTC)
    epoch = TimeEpoch(imjd=60000, smjd=0.0)
    assert epoch.time_scale is None

    # Invalid time scale rejected
    with pytest.raises(MetadataValidationError, match="time_scale"):
        TimeEpoch(imjd=60000, smjd=0.0, time_scale="mars_time")

    # Invalid coordinates rejected
    with pytest.raises(MetadataValidationError, match="ra_deg"):
        SkyCoordinates(ra_deg=400.0, dec_deg=0.0)
    with pytest.raises(MetadataValidationError, match="dec_deg"):
        SkyCoordinates(ra_deg=10.0, dec_deg=-95.0)

    # Zero foff for multi-channel grid rejected
    with pytest.raises(MetadataValidationError, match="foff_mhz"):
        FrequencyAxis(n_chan=4, fch1_mhz=1400.0, foff_mhz=0.0)

    # Non-uniform explicit frequency grid detected
    nonunif = FrequencyAxis(n_chan=4, centers_mhz=np.array([1400.0, 1401.0, 1403.5, 1404.0]))
    assert nonunif.order == FrequencyOrder.NONUNIFORM

    # Duplicate polarization labels and single string rejected
    with pytest.raises(MetadataValidationError, match="unique"):
        PolarizationMetadata(n_pol=2, labels=("I", "I"))
    with pytest.raises(MetadataValidationError, match="single str"):
        PolarizationMetadata(n_pol=2, labels="IQ")  # type: ignore[arg-type]


def test_missing_metadata_and_three_tier_validation() -> None:
    obs = ObservationDataset(
        observation_id="obs-min",
        data_format="sigproc_fil",
        mode=ObservationMode.SEARCH,
        shape=(100, 1, 1, 8),
        axis_names=SEARCH_AXIS_NAMES,
        n_if=1,
        polarization=PolarizationMetadata(n_pol=1),
        freq_axis=FrequencyAxis(n_chan=8),
        channel_weights=np.array([1.0, -0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        dispersion_measure=-2.0,
    )
    struct_codes = {d.code for d in validate_structure(obs)}
    assert "negative_weights" in struct_codes

    meta_codes = {d.code for d in validate_metadata(obs)}
    assert "missing_start_time" in meta_codes
    assert "missing_sampling_interval" in meta_codes
    assert "missing_frequency_axis" in meta_codes
    assert "unknown_polarization_type" in meta_codes
    assert "invalid_dispersion_measure" in meta_codes

    compat_diags = validate_processing_compatibility(
        obs,
        require_search_mode=True,
        require_uniform_freq=True,
        require_sampling_interval=True,
    )
    assert all(d.severity == ValidationSeverity.ERROR for d in compat_diags)
    compat_codes = {d.code for d in compat_diags}
    assert "nonuniform_or_unknown_frequency_grid" in compat_codes
    assert "missing_sampling_interval" in compat_codes

    all_diags = validate_observation(obs)
    assert len(all_diags) == len(validate_structure(obs)) + len(validate_metadata(obs))


def test_observation_block_readonly_and_shape_checks() -> None:
    data = np.ones((10, 1, 1, 8), dtype=np.float32)
    block = ObservationBlock(
        data=data,
        mode=ObservationMode.SEARCH,
        axis_names=SEARCH_AXIS_NAMES,
        start_index=0,
        weights=np.ones(8),
        valid_mask=np.ones(8, dtype=bool),
    )
    data[0, 0, 0, 0] = 99.0
    assert block.data[0, 0, 0, 0] == 1.0
    assert not block.data.flags.writeable

    with pytest.raises(StructuralValidationError, match="4D"):
        ObservationBlock(
            data=np.ones((10, 8)),
            mode=ObservationMode.SEARCH,
            axis_names=SEARCH_AXIS_NAMES,
            start_index=0,
        )


def test_provenance_streaming_sha256_and_canonical_json(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.bin"
    payload = b"ASTRA-TEST-PAYLOAD" * 1024
    sample_file.write_bytes(payload)

    digest, size = compute_file_sha256(sample_file, chunk_bytes=128)
    assert digest == hashlib.sha256(payload).hexdigest()
    assert size == len(payload)

    identity = SourceFileIdentity.from_path(sample_file)
    assert identity.filename == "sample.bin"
    assert identity.sha256 == digest

    prov = IngestionProvenance(
        data_format="sigproc_fil",
        parser_name="test_stub",
        parser_version="0.3.0",
        ingested_at_utc="2027-01-01T00:00:00+00:00",
        source_file=identity,
        raw_header={"b": 2, "a": 1},
        diagnostics=(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="tstart_mjd.time_scale",
                code="missing_time_scale",
                message="Undeclared time scale.",
            ),
        ),
    )
    serialized = prov.canonical_json()
    parsed = json.loads(serialized)
    assert parsed["source_file"]["sha256"] == digest
    assert str(tmp_path) not in serialized
    with pytest.raises(TypeError):
        prov.raw_header["c"] = 3  # type: ignore[index]


def test_reader_protocol_and_registry(tmp_path: Path) -> None:
    class _DummyReader:
        format_name = "dummy"

        @classmethod
        def can_read(cls, path: Path) -> bool:
            return path.suffix == ".dummy"

        def inspect(self) -> ObservationDataset:
            return ObservationDataset(
                observation_id="dummy-1",
                data_format="dummy",
                mode=ObservationMode.SEARCH,
                shape=(4, 1, 1, 2),
                axis_names=SEARCH_AXIS_NAMES,
                n_if=1,
                polarization=PolarizationMetadata(n_pol=1),
                freq_axis=FrequencyAxis(n_chan=2),
            )

        def read_block(
            self,
            *,
            start: int,
            count: int,
            apply_scaling: bool = True,
            apply_weights: bool = False,
            freq_slice: slice | None = None,
            pol_indices: tuple[int, ...] | None = None,
        ) -> ObservationBlock:
            return ObservationBlock(
                data=np.zeros((count, 1, 1, 2), dtype=np.float32),
                mode=ObservationMode.SEARCH,
                axis_names=SEARCH_AXIS_NAMES,
                start_index=start,
            )

        def close(self) -> None:
            return None

    assert isinstance(_DummyReader(), ObservationReader)

    registry = ReaderRegistry()
    registry.register(_DummyReader)
    assert registry.resolve(tmp_path / "obs.dummy") is _DummyReader
    with pytest.raises(UnsupportedObservationFormatError):
        registry.resolve(tmp_path / "obs.unknown")


def test_search_mode_accepts_subint_durations_shorter_than_ntime() -> None:
    """Regression test from real Parkes PDFB4_Search_J0437-4715.sf (40 subints, 163840 samples)."""
    src = np.full(40, 0.393216, dtype=np.float64)
    obs = ObservationDataset(
        observation_id="real-shape-regression",
        data_format="psrfits",
        mode=ObservationMode.SEARCH,
        shape=(163840, 1, 1, 512),
        axis_names=SEARCH_AXIS_NAMES,
        n_if=1,
        polarization=PolarizationMetadata(n_pol=1, pol_type=PolarizationType.INTENSITY, labels=("AA+BB",)),
        freq_axis=FrequencyAxis(n_chan=512, fch1_mhz=1496.5, foff_mhz=-0.5),
        time_axis=TimeAxis(n_samples=163840, tsamp_s=9.6e-5),
        subint_durations_s=src,
    )
    assert obs.subint_durations_s is not None
    assert obs.subint_durations_s.shape == (40,)
    assert not obs.subint_durations_s.flags.writeable
    src[0] = 999.0
    assert obs.subint_durations_s[0] == pytest.approx(0.393216)


def test_subint_durations_validation_rules() -> None:
    pol = PolarizationMetadata(n_pol=1)
    freq = FrequencyAxis(n_chan=4, fch1_mhz=1400.0, foff_mhz=1.0)

    # Fold mode matching count succeeds and is read-only
    fold_ok = ObservationDataset(
        observation_id="fold-ok",
        data_format="psrfits",
        mode=ObservationMode.FOLD,
        shape=(3, 1, 1, 4, 8),
        axis_names=FOLD_AXIS_NAMES,
        n_if=1,
        polarization=pol,
        freq_axis=freq,
        subint_durations_s=np.array([10.0, 10.0, 10.0]),
    )
    assert fold_ok.subint_durations_s is not None
    assert not fold_ok.subint_durations_s.flags.writeable

    # Fold mode mismatched count rejected
    with pytest.raises(StructuralValidationError, match="length 3"):
        ObservationDataset(
            observation_id="fold-mismatch",
            data_format="psrfits",
            mode=ObservationMode.FOLD,
            shape=(3, 1, 1, 4, 8),
            axis_names=FOLD_AXIS_NAMES,
            n_if=1,
            polarization=pol,
            freq_axis=freq,
            subint_durations_s=np.array([10.0, 10.0]),
        )

    # Empty, 2D, NaN, +Inf, -Inf, 0, negative rejected
    for bad_durations in (
        np.array([], dtype=np.float64),
        np.ones((2, 2), dtype=np.float64),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, -np.inf]),
        np.array([1.0, 0.0]),
        np.array([1.0, -0.5]),
    ):
        with pytest.raises(StructuralValidationError):
            ObservationDataset(
                observation_id="bad-dur",
                data_format="psrfits",
                mode=ObservationMode.SEARCH,
                shape=(16, 1, 1, 4),
                axis_names=SEARCH_AXIS_NAMES,
                n_if=1,
                polarization=pol,
                freq_axis=freq,
                subint_durations_s=bad_durations,
            )


