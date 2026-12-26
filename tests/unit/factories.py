from stemsight.schema import (
    CaptureSource,
    Meta,
    NullTestResult,
    Provenance,
    ResidualAudit,
    Scene,
    Track,
    TrackAudit,
)


def minimal_scene() -> Scene:
    return Scene(
        project_id="test-song",
        meta=Meta(original_audio_path="original.wav", original_sha256="0" * 64, duration_sec=2, duration_samples=88200,
                  sample_rate=44100, channels=2, capture_source=CaptureSource(kind="file", name="a.wav"),
                  created_at="2026-12-24T12:00:00Z", refinement_status="locked", locked_until_sample=88200),
        tracks=[Track(name="drums", role="drums", stem_audio_path="stems/drums.wav", stem_method="neural"),
                Track(name="residual", role="residual", stem_audio_path="stems/residual.wav", stem_method="residual")],
        residual_audit=ResidualAudit(
            mix_energy=1.0, named_tracks_pct=98.0, residual_pct=2.0, residual_to_mix_db=-17,
            per_track=[TrackAudit(track="drums", energy=0.9, projection_pct=98.0, event_coverage_pct=90.0)],
            null_test=NullTestResult(peak_error=0, tolerance=2**-22, passed=True), event_coverage_pct=90.0),
        provenance=Provenance(app_version="0", device="cpu", quality="fast"),
    )
