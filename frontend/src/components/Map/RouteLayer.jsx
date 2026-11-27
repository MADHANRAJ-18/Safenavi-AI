/**
 * RouteLayer.jsx
 * Renders all candidate route polylines on the Leaflet map.
 *
 * Props:
 *  routes    — Array<RouteResponse>
 *  selectedRoute — RouteResponse | null
 *  onSelectRoute — (route) => void
 *  onSegmentSelect — (segmentInfo) => void | null
 *
 * Each route.geometry is a GeoJSON LineString:
 *  { type: "LineString", coordinates: [[lon, lat], ...] }
 *
 * Leaflet uses [lat, lon] — this component handles the conversion.
 *
 * Module 3+ will add safety-coloured segments on top of these base polylines.
 */

import { Fragment, useEffect } from 'react';
import { Polyline, Tooltip, useMap } from 'react-leaflet';
import L from 'leaflet';

/**
 * FitRouteBounds — child component that fits the map to all route geometries.
 * Rendered inside <MapContainer> so it has access to the Leaflet map instance.
 */
function FitRouteBounds({ routes }) {
  const map = useMap();

  useEffect(() => {
    if (!routes || routes.length === 0) return;

    // Collect all [lat, lon] points across all route geometries
    const allPoints = routes.flatMap((route) =>
      (route.geometry?.coordinates ?? []).map(([lon, lat]) => [lat, lon]),
    );

    if (allPoints.length === 0) return;

    const bounds = L.latLngBounds(allPoints);
    map.fitBounds(bounds, { padding: [60, 60], maxZoom: 16, animate: true });
  }, [routes, map]);

  return null;
}

/**
 * GeoJSON LineString coordinates are [longitude, latitude].
 * Leaflet expects [latitude, longitude].
 */
function toLeafletPositions(coordinates) {
  return coordinates.map(([lon, lat]) => [lat, lon]);
}

function formatDistance(meters) {
  if (meters >= 1000) return `${(meters / 1000).toFixed(1)} km`;
  return `${Math.round(meters)} m`;
}

function formatDuration(seconds) {
  const mins = Math.round(seconds / 60);
  if (mins < 60) return `${mins} min`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m > 0 ? `${h} h ${m} min` : `${h} h`;
}

function getScoreColor(score, category) {
  const cat = category?.toLowerCase();
  if (cat === 'low'  || score >= 70) return '#16A34A';
  if (cat === 'medium' || score >= 40) return '#D97706';
  if (cat === 'high'  || score >= 0) return '#DC2626';
  return '#6B7280';
}

export default function RouteLayer({
  routes = [],
  selectedRoute,
  onSelectRoute,
  closureMap = {},
  featuresData = {},
  onSegmentSelect = null,
}) {
  if (!routes.length) return null;

  const hasSelection = selectedRoute !== null && selectedRoute !== undefined;

  return (
    <>
      {/* Fit map to all routes whenever they change */}
      <FitRouteBounds routes={routes} />

      {routes.map((route, idx) => {
        const positions = toLeafletPositions(route.geometry?.coordinates ?? []);
        if (positions.length < 2) return null;

        const isSelected = selectedRoute?.id === route.id;
        const hasClosure = closureMap?.[route.id]?.hasClosure ?? false;
        const routeFeature = featuresData?.[route.id];
        const safetyScore = routeFeature?.route_safety_score ?? null;
        const riskCategory = routeFeature?.route_risk_category ?? null;

        // Vivid Blue Palette for crystal-clear navigation visibility
        const mainColor = isSelected
          ? '#2563EB' // Solid royal navigation blue
          : (idx === 0 ? '#3B82F6' : '#60A5FA'); // Sky blue for alternatives

        const mainWeight = isSelected ? 6.5 : 4.5;
        const mainOpacity = isSelected ? 1.0 : (hasSelection ? 0.65 : 0.85);

        return (
          <Fragment key={route.id}>
            {/* White halo casing under the selected route for crisp contrast against any background */}
            {isSelected && (
              <Polyline
                key={`${route.id}-halo`}
                positions={positions}
                pathOptions={{
                  color: '#1146A6', // Dark blue casing like Google Maps
                  weight: 10.5,
                  opacity: 0.90,
                  lineCap: 'round',
                  lineJoin: 'round',
                }}
              />
            )}

            {/* Primary Navigation Polyline — Bold, crisp, vivid BLUE */}
            <Polyline
              key={`${route.id}-main`}
              positions={positions}
              pathOptions={{
                color: mainColor,
                weight: mainWeight,
                opacity: mainOpacity,
                lineCap: 'round',
                lineJoin: 'round',
                dashArray: hasClosure ? '8, 8' : undefined,
              }}
              eventHandlers={{
                click: () => {
                  onSelectRoute?.(route);
                  if (onSegmentSelect) {
                    onSegmentSelect({ routeId: route.id, edge: null, segment: null });
                  }
                },
                mouseover: (e) => {
                  if (!isSelected) e.target.setStyle({ opacity: 0.95, weight: 6 });
                },
                mouseout: (e) => {
                  if (!isSelected) e.target.setStyle({ opacity: mainOpacity, weight: mainWeight });
                },
              }}
            >
              <Tooltip sticky direction="top" opacity={0.96}>
                <div style={{ padding: '3px 6px', fontSize: '11px', fontFamily: 'sans-serif' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 'bold' }}>
                    <span>{`Route ${idx + 1}`}</span>
                    {safetyScore != null ? (
                      <span
                        style={{
                          backgroundColor: getScoreColor(safetyScore, riskCategory),
                          color: '#ffffff',
                          padding: '1px 6px',
                          borderRadius: '4px',
                          fontSize: '10px',
                          fontWeight: 'bold',
                        }}
                      >
                        Safety Score: {safetyScore}/100
                      </span>
                    ) : (
                      <span style={{ color: '#94a3b8', fontSize: '10px' }}>Analyzing safety score…</span>
                    )}
                  </div>
                  <div style={{ color: '#64748b', fontSize: '10px', marginTop: '2px' }}>
                    {formatDistance(route.distance_meters)} · {formatDuration(route.duration_seconds)}
                    {hasClosure && <span style={{ color: '#ef4444', marginLeft: '6px', fontWeight: 'bold' }}>⛔ Closed</span>}
                  </div>
                </div>
              </Tooltip>
            </Polyline>
          </Fragment>
        );
      })}
    </>
  );
}
