"""
backend/tests/test_hotspot_snapping.py
=======================================
Tests for the road-snapping enrichment added to the DBSCAN hotspot pipeline.

What is tested
--------------
1. snap_point_to_road — distance threshold enforcement
2. snap_point_to_road — original centroid preserved when no road is near
3. snap_point_to_road — road metadata (name, class) returned on success
4. snap_point_to_road — zero max-distance always returns unsnapped
5. snap_hotspots_geojson — all new fields appear in every feature
6. snap_hotspots_geojson — original lat/lon/geometry unchanged
7. snap_hotspots_geojson — handles features with missing coordinates gracefully
8. snap_hotspots_geojson — road_name, road_class propagated correctly
9. snap_hotspots_geojson — cluster_radius_m / snap_radius_m reflect settings
10. snap_hotspots_geojson — multiple features all processed
11. snap_hotspots_geojson — input GeoJSON not mutated
12. GET /api/features/hotspots — new properties present in every feature
13. GET /api/features/hotspots — snapped_lat/lon are valid Bengaluru coordinates
14. GET /api/features/hotspots — original centroid coordinates preserved
15. GET /api/features/hotspots — geometry.coordinates unchanged from on-disk file
16. GET /api/features/hotspots — cluster_radius_m == 300.0
17. GET /api/features/hotspots — snap_distance_m non-negative when present
18. GET /api/features/hotspots — original fields still present
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ── fixtures ──────────────────────────────────────────────────────────────────

HOTSPOTS_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "processed" / "accident_hotspots.geojson"
)


def _load_hotspots() -> dict:
    if not HOTSPOTS_PATH.exists():
        pytest.skip("accident_hotspots.geojson not found — run process_accidents.py first.")
    with open(HOTSPOTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def client():
    from main import app
    # Reset the module-level hotspot cache so each test module gets a fresh load
    import app.api.features as feat_module
    feat_module._HOTSPOTS_CACHE = None
    return TestClient(app)


# ─────────────────────────────────────────────────────────────────────────────
#  1–4:  OSMMatcher.snap_point_to_road  (integration — uses real GeoPackage)
# ─────────────────────────────────────────────────────────────────────────────

class TestSnapPointToRoad:
    """Integration tests against the real OSM road network."""

    @pytest.fixture(scope="class")
    def matcher(self):
        from app.features.osm_matcher import OSMMatcher
        m = OSMMatcher()
        if not m.is_ready:
            pytest.skip("OSMMatcher not ready — GeoPackage missing.")
        return m

    def test_snaps_within_distance(self, matcher):
        """A point on a major road should snap within 100 m."""
        result = matcher.snap_point_to_road(lat=12.9754, lon=77.6094, max_snap_distance_m=100.0)
        assert result["snapped"] is True
        assert result["snap_distance_m"] <= 100.0
        assert result["snap_distance_m"] >= 0.0
        assert 12.7 <= result["snapped_lat"] <= 13.3
        assert 77.3 <= result["snapped_lon"] <= 77.9

    def test_no_snap_when_point_too_far(self, matcher):
        """A point far outside Bengaluru must NOT be snapped with a tiny radius."""
        result = matcher.snap_point_to_road(lat=12.0, lon=77.0, max_snap_distance_m=10.0)
        assert result["snapped"] is False
        assert result["snapped_lat"] == pytest.approx(12.0, abs=1e-6)
        assert result["snapped_lon"] == pytest.approx(77.0, abs=1e-6)
        assert result["snap_distance_m"] == 0.0

    def test_returns_road_metadata(self, matcher):
        """A successful snap must include road_name (possibly empty) and road_class."""
        result = matcher.snap_point_to_road(lat=12.9716, lon=77.5946, max_snap_distance_m=150.0)
        if result["snapped"]:
            assert isinstance(result["road_class"], str)
            assert len(result["road_class"]) > 0
            assert isinstance(result["road_name"], str)

    def test_zero_snap_distance_disables_snapping(self, matcher):
        """max_snap_distance_m=0 should always return snapped=False."""
        result = matcher.snap_point_to_road(lat=12.9716, lon=77.5946, max_snap_distance_m=0.0)
        assert result["snapped"] is False


# ─────────────────────────────────────────────────────────────────────────────
#  5–11:  snap_hotspots_geojson  (unit tests with a mock matcher)
# ─────────────────────────────────────────────────────────────────────────────

def _make_feature(hotspot_id: int, lat: float, lon: float, acc: int = 10) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "hotspot_id": hotspot_id,
            "accident_count": acc,
            "fatal_accident_count": 0,
            "nonfatal_accident_count": acc,
            "latitude": lat,
            "longitude": lon,
        },
    }


def _make_geojson(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def _snap_result(snapped: bool, lat: float, lon: float,
                 road_name: str = "Test Road", road_class: str = "primary",
                 distance: float = 30.0) -> dict:
    return {
        "snapped": snapped,
        "snapped_lat": lat if snapped else lat,
        "snapped_lon": lon if snapped else lon,
        "road_name": road_name if snapped else "",
        "road_class": road_class if snapped else "",
        "snap_distance_m": distance if snapped else 0.0,
    }


# Patch the real get_osm_matcher where it lives so the local-import inside
# snap_hotspots_geojson picks up our mock.
PATCH_TARGET = "app.features.osm_matcher.get_osm_matcher"


class TestSnapHotspotsGeojson:
    """Unit tests for snap_hotspots_geojson using a mocked OSMMatcher."""

    def test_new_fields_present_on_all_features(self):
        """Every feature must have all seven new snapping properties."""
        from app.features.accident_features import snap_hotspots_geojson

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(True, 12.97, 77.59)

        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, 12.97, 77.59)]))

        assert result["type"] == "FeatureCollection"
        props = result["features"][0]["properties"]
        for field in (
            "snapped_latitude", "snapped_longitude",
            "road_name", "road_class",
            "snap_distance_m", "snap_radius_m", "cluster_radius_m",
        ):
            assert field in props, f"Missing field: {field}"

    def test_original_centroid_preserved(self):
        """Original latitude, longitude, and geometry.coordinates must be unchanged."""
        from app.features.accident_features import snap_hotspots_geojson

        orig_lat, orig_lon = 12.9254, 77.6332
        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(
            True, orig_lat + 0.0003, orig_lon + 0.0002
        )
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, orig_lat, orig_lon)]))

        feat = result["features"][0]
        assert feat["properties"]["latitude"] == pytest.approx(orig_lat)
        assert feat["properties"]["longitude"] == pytest.approx(orig_lon)
        assert feat["geometry"]["coordinates"] == pytest.approx([orig_lon, orig_lat])

    def test_snapped_coords_differ_from_original_when_snapped(self):
        """When snapping succeeds, snapped_lat/lon reflect the road position."""
        from app.features.accident_features import snap_hotspots_geojson

        orig_lat, orig_lon = 12.9254, 77.6332
        snap_lat, snap_lon = 12.9257, 77.6329

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(
            True, snap_lat, snap_lon, distance=35.0
        )
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, orig_lat, orig_lon)]))

        props = result["features"][0]["properties"]
        assert props["snapped_latitude"] == pytest.approx(snap_lat)
        assert props["snapped_longitude"] == pytest.approx(snap_lon)
        assert props["snap_distance_m"] == pytest.approx(35.0)

    def test_unsnapped_features_use_null_snap_distance(self):
        """When snapping fails, snap_distance_m must be null (None)."""
        from app.features.accident_features import snap_hotspots_geojson

        lat, lon = 12.9, 77.6
        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(False, lat, lon)
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, lat, lon)]))

        props = result["features"][0]["properties"]
        assert props["snap_distance_m"] is None
        assert props["snapped_latitude"] == pytest.approx(lat)
        assert props["snapped_longitude"] == pytest.approx(lon)

    def test_missing_lat_lon_handled_gracefully(self):
        """A feature with malformed geometry and no lat/lon must not raise."""
        from app.features.accident_features import snap_hotspots_geojson

        bad_feature = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": []},
            "properties": {"hotspot_id": 99, "accident_count": 7},
        }
        mock_matcher = MagicMock()
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([bad_feature]))

        assert len(result["features"]) == 1
        props = result["features"][0]["properties"]
        assert props.get("snapped_latitude") is None
        assert props.get("snap_distance_m") is None
        mock_matcher.snap_point_to_road.assert_not_called()

    def test_road_name_and_class_propagated(self):
        """road_name and road_class from snap result must appear in properties."""
        from app.features.accident_features import snap_hotspots_geojson

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(
            True, 12.97, 77.59, road_name="MG Road", road_class="primary"
        )
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, 12.97, 77.59)]))

        props = result["features"][0]["properties"]
        assert props["road_name"] == "MG Road"
        assert props["road_class"] == "primary"

    def test_cluster_radius_m_reflects_dbscan_eps(self):
        """cluster_radius_m must match DEFAULT_HOTSPOT_EPS_M (300.0)."""
        from app.features.accident_features import snap_hotspots_geojson, _DBSCAN_EPS_M

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(True, 12.97, 77.59)
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson([_make_feature(0, 12.97, 77.59)]))

        props = result["features"][0]["properties"]
        assert props["cluster_radius_m"] == pytest.approx(_DBSCAN_EPS_M)

    def test_snap_radius_m_reflects_argument(self):
        """snap_radius_m in properties must equal the max_snap_distance_m arg."""
        from app.features.accident_features import snap_hotspots_geojson

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(False, 12.9, 77.6)
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(
                _make_geojson([_make_feature(0, 12.9, 77.6)]),
                max_snap_distance_m=200.0,
            )

        assert result["features"][0]["properties"]["snap_radius_m"] == pytest.approx(200.0)

    def test_multiple_features_all_processed(self):
        """All features in a FeatureCollection must be enriched, not just the first."""
        from app.features.accident_features import snap_hotspots_geojson

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(False, 12.9, 77.6)
        features = [_make_feature(i, 12.9 + i * 0.01, 77.6) for i in range(5)]
        with patch(PATCH_TARGET, return_value=mock_matcher):
            result = snap_hotspots_geojson(_make_geojson(features))

        assert len(result["features"]) == 5
        for feat in result["features"]:
            assert "snapped_latitude" in feat["properties"]

    def test_input_geojson_not_mutated(self):
        """snap_hotspots_geojson must NOT mutate the input dict."""
        from app.features.accident_features import snap_hotspots_geojson

        mock_matcher = MagicMock()
        mock_matcher.snap_point_to_road.return_value = _snap_result(True, 12.97, 77.59)
        geojson = _make_geojson([_make_feature(0, 12.97, 77.59)])
        original_keys = set(geojson["features"][0]["properties"].keys())

        with patch(PATCH_TARGET, return_value=mock_matcher):
            snap_hotspots_geojson(geojson)

        assert set(geojson["features"][0]["properties"].keys()) == original_keys


# ─────────────────────────────────────────────────────────────────────────────
#  12–18: API endpoint integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHotspotsEndpointSnapping:
    """Integration tests for GET /api/features/hotspots with snapping enrichment."""

    def test_snapping_fields_present(self, client):
        """Every feature in the API response must carry the new snapping fields."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("type") == "FeatureCollection"

        required_fields = {
            "snapped_latitude", "snapped_longitude",
            "road_name", "road_class",
            "snap_distance_m", "snap_radius_m", "cluster_radius_m",
        }
        for feature in data["features"]:
            props = feature.get("properties", {})
            for field in required_fields:
                assert field in props, (
                    f"Hotspot #{props.get('hotspot_id')} missing field '{field}'"
                )

    def test_snapped_coordinates_within_bengaluru(self, client):
        """All snapped_lat/lon values (when not None) must lie within Bengaluru bbox."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        for feature in resp.json()["features"]:
            props = feature.get("properties", {})
            snap_lat = props.get("snapped_latitude")
            snap_lon = props.get("snapped_longitude")
            if snap_lat is not None and snap_lon is not None:
                assert 12.5 <= snap_lat <= 13.5, (
                    f"snapped_latitude={snap_lat} out of range for hotspot #{props.get('hotspot_id')}"
                )
                assert 77.0 <= snap_lon <= 78.5, (
                    f"snapped_longitude={snap_lon} out of range for hotspot #{props.get('hotspot_id')}"
                )

    def test_original_centroid_preserved_in_response(self, client):
        """latitude/longitude properties must still hold the original DBSCAN centroid."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        for feature in resp.json()["features"]:
            props = feature.get("properties", {})
            orig_lat = props.get("latitude")
            orig_lon = props.get("longitude")
            assert orig_lat is not None, f"Hotspot #{props.get('hotspot_id')} missing 'latitude'"
            assert orig_lon is not None, f"Hotspot #{props.get('hotspot_id')} missing 'longitude'"
            assert 12.5 <= orig_lat <= 13.5
            assert 77.0 <= orig_lon <= 78.5

    def test_geometry_coordinates_unchanged(self, client):
        """geometry.coordinates must still match the on-disk DBSCAN centroid."""
        if not HOTSPOTS_PATH.exists():
            pytest.skip("On-disk GeoJSON unavailable.")

        raw = _load_hotspots()
        raw_by_id = {
            f["properties"]["hotspot_id"]: f["geometry"]["coordinates"]
            for f in raw["features"]
        }

        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        for feature in resp.json()["features"]:
            hid = feature["properties"]["hotspot_id"]
            if hid in raw_by_id:
                assert feature["geometry"]["coordinates"] == pytest.approx(
                    raw_by_id[hid], abs=1e-7
                ), f"Geometry mutated for hotspot #{hid}"

    def test_cluster_radius_m_is_300(self, client):
        """cluster_radius_m must equal 300.0 (DEFAULT_HOTSPOT_EPS_M) for all features."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        for feature in resp.json()["features"]:
            assert feature["properties"]["cluster_radius_m"] == pytest.approx(300.0)

    def test_snap_distance_non_negative_when_present(self, client):
        """snap_distance_m, when not null, must be a non-negative number."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        for feature in resp.json()["features"]:
            d = feature["properties"].get("snap_distance_m")
            if d is not None:
                assert d >= 0.0, f"Negative snap_distance_m={d}"

    def test_existing_fields_still_present(self, client):
        """Snapping must not remove any of the original GeoJSON fields."""
        resp = client.get("/api/features/hotspots")
        assert resp.status_code == 200
        original_fields = {
            "hotspot_id", "accident_count",
            "fatal_accident_count", "nonfatal_accident_count",
            "latitude", "longitude",
        }
        for feature in resp.json()["features"]:
            props = set(feature.get("properties", {}).keys())
            for field in original_fields:
                assert field in props, f"Original field '{field}' removed from hotspot response."


