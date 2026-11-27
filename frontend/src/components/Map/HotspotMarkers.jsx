/**
 * frontend/src/components/Map/HotspotMarkers.jsx
 * ===============================================
 * Renders Leaflet CircleMarkers for historical accident hotspots (DBSCAN clusters).
 *
 * Props:
 *  hotspotsData — GeoJSON FeatureCollection | null
 *  visible      — boolean (whether layer toggle is active)
 *
 * Marker placement:
 *  Each marker is placed at the road-snapped coordinate (snapped_latitude /
 *  snapped_longitude) when available. If no suitable road was found within the
 *  snap radius, the original DBSCAN centroid (latitude / longitude) is used.
 *  The original centroid is always preserved in the GeoJSON properties and is
 *  never modified by the snapping step.
 */

import { memo } from 'react';
import { CircleMarker, Popup } from 'react-leaflet';
import { Flame, MapPin, Route } from 'lucide-react';

function getHotspotStyle(accidentCount, fatalCount) {
  // Scaling radius between 5px and 22px
  const radius = Math.min(22, Math.max(5, Math.round(Math.sqrt(accidentCount) * 2.2)));
  const hasFatal = fatalCount > 0;

  return {
    radius,
    pathOptions: {
      color: hasFatal ? '#dc2626' : '#ea580c',
      fillColor: hasFatal ? '#ef4444' : '#f97316',
      fillOpacity: hasFatal ? 0.72 : 0.65,
      weight: 1.5,
    },
    hasFatal,
  };
}

/** Format a road class string (OSM highway type) for human display. */
function formatRoadClass(cls) {
  if (!cls) return '';
  return cls
    .replace(/_link$/, ' (link)')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function HotspotMarkers({ hotspotsData, visible = true }) {
  if (!visible || !hotspotsData?.features || hotspotsData.features.length === 0) {
    return null;
  }

  return (
    <>
      {hotspotsData.features.map((feature) => {
        const {
          hotspot_id,
          accident_count,
          fatal_accident_count = 0,
          nonfatal_accident_count = 0,
          // Original DBSCAN centroid — always present
          latitude,
          longitude,
          // Road-snapping fields — added by the backend enrichment step
          snapped_latitude,
          snapped_longitude,
          road_name,
          road_class,
          snap_distance_m,
          snap_radius_m,
          cluster_radius_m,
        } = feature.properties || {};

        const coords = feature.geometry?.coordinates;
        const origLat = latitude ?? coords?.[1];
        const origLon = longitude ?? coords?.[0];

        if (origLat == null || origLon == null) return null;

        // Use snapped position for the visual marker when it was successfully snapped.
        // Fall back to original DBSCAN centroid when snapping was not possible.
        const isSnapped =
          snapped_latitude != null &&
          snapped_longitude != null &&
          snap_distance_m != null;
        const markerLat = isSnapped ? snapped_latitude : origLat;
        const markerLon = isSnapped ? snapped_longitude : origLon;

        const { radius, pathOptions, hasFatal } = getHotspotStyle(accident_count, fatal_accident_count);

        // Derive corridor label: prefer named road; fall back to road class.
        const corridorLabel = road_name || (road_class ? formatRoadClass(road_class) : null);

        // Coverage / cluster radius for display (metres → round to nearest 10)
        const displayRadius = cluster_radius_m != null
          ? Math.round(cluster_radius_m / 10) * 10
          : null;

        return (
          <CircleMarker
            key={`hotspot-${hotspot_id}`}
            center={[markerLat, markerLon]}
            radius={radius}
            pathOptions={pathOptions}
          >
            <Popup className="saferoute-popup">
              <div className="p-1 space-y-2 text-xs w-56 select-text font-sans">
                {/* ── Header ────────────────────────────────────────────── */}
                <div className="flex items-center justify-between pb-1.5 border-b border-slate-200 dark:border-slate-700">
                  <div className="flex items-center gap-1.5 font-bold text-slate-800 dark:text-slate-100">
                    <Flame size={14} className={hasFatal ? 'text-red-500' : 'text-orange-500'} />
                    <span>Accident Hotspot</span>
                  </div>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-500 font-semibold">
                    #{hotspot_id}
                  </span>
                </div>

                {/* ── Corridor / road name ──────────────────────────────── */}
                {corridorLabel && (
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-700 dark:text-slate-200 font-medium">
                    <Route size={12} className="shrink-0 text-blue-500" />
                    <span className="truncate" title={corridorLabel}>{corridorLabel}</span>
                  </div>
                )}

                {/* ── Counts ───────────────────────────────────────────── */}
                <div className="grid grid-cols-2 gap-1.5 text-center">
                  <div className="bg-slate-50 dark:bg-slate-800/80 p-1.5 rounded border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500 dark:text-slate-400 font-medium">Total Crashes</div>
                    <div className="text-sm font-bold text-slate-800 dark:text-slate-100">{accident_count?.toLocaleString()}</div>
                  </div>
                  <div className={`p-1.5 rounded border ${
                    hasFatal
                      ? 'bg-red-50 dark:bg-red-950/40 border-red-200 dark:border-red-900/60 text-red-700 dark:text-red-300'
                      : 'bg-slate-50 dark:bg-slate-800/80 border-slate-100 dark:border-slate-800 text-slate-700 dark:text-slate-300'
                  }`}>
                    <div className="text-[10px] font-medium opacity-80">Fatalities</div>
                    <div className="text-sm font-bold">{fatal_accident_count}</div>
                  </div>
                </div>

                {nonfatal_accident_count > 0 && (
                  <div className="text-[11px] text-slate-600 dark:text-slate-300 flex justify-between px-0.5">
                    <span>Non-fatal injuries:</span>
                    <span className="font-semibold">{nonfatal_accident_count?.toLocaleString()}</span>
                  </div>
                )}

                {/* ── Snapping context (only when snapped) ─────────────── */}
                {isSnapped && snap_distance_m > 5 && (
                  <div className="flex items-center gap-1 text-[10px] text-slate-400 dark:text-slate-500">
                    <MapPin size={10} className="shrink-0" />
                    <span>Marker placed on road · cluster centroid {Math.round(snap_distance_m)}m away</span>
                  </div>
                )}

                {/* ── Metadata note ─────────────────────────────────────── */}
                <div className="pt-1 border-t border-slate-100 dark:border-slate-800 text-[10px] text-slate-400 dark:text-slate-500 leading-tight space-y-0.5">
                  <div>
                    DBSCAN cluster
                    {displayRadius != null ? ` · ${displayRadius}m coverage radius` : ''}
                    {' · ≥5 crashes · Historical police records.'}
                  </div>
                  <div className="italic">
                    Marker represents a spatial cluster, not the exact location of every accident.
                  </div>
                </div>
              </div>
            </Popup>
          </CircleMarker>
        );
      })}
    </>
  );
}

export default memo(HotspotMarkers);
