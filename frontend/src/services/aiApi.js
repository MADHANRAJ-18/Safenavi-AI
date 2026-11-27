/**
 * frontend/src/services/aiApi.js
 * ===============================
 * API client for the SafeRoute AI Safety Assistant (FastAPI backend).
 * Calls the backend /api/ai endpoints.
 *
 * CRITICAL SECURITY RULE:
 * The Groq API key is NEVER stored or referenced here.
 * All calls are proxied through the FastAPI backend.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

/**
 * Fetch "Why This Section?" explanation from the backend.
 *
 * @param {Object} params
 * @param {number} [params.osm_edge_id]
 * @param {string} [params.segment_id]
 * @param {string} [params.route_id]
 * @param {Array<Array<number>>} [params.segment_coords]
 * @param {string} [params.question]
 * @returns {Promise<Object>} ExplainSectionResponse
 */
export async function explainSection({
  osm_edge_id = null,
  segment_id = null,
  route_id = null,
  segment_coords = null,
  question = null,
  source = null,
  destination = null,
} = {}) {
  const payload = {};
  if (osm_edge_id != null) payload.osm_edge_id = Number(osm_edge_id);
  if (segment_id) payload.segment_id = segment_id;
  if (route_id) payload.route_id = route_id;
  if (segment_coords) payload.segment_coords = segment_coords;
  if (question) payload.question = question;
  if (source) payload.source = source;
  if (destination) payload.destination = destination;

  const response = await fetch(`${API_BASE}/api/ai/explain-section`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail?.message || `AI Section Explanation failed (${response.status})`);
  }

  return response.json();
}

/**
 * Fetch AI Route Summary.
 *
 * @param {Object} params
 * @param {string} params.route_id
 * @param {number} [params.distance_km]
 * @param {number} [params.duration_minutes]
 * @param {number} [params.safety_score]
 * @param {number} [params.calibrated_historical_risk]
 * @param {Array<Object>} [params.alternative_routes]
 * @param {string} [params.question]
 * @returns {Promise<Object>} ExplainRouteResponse
 */
export async function explainRoute({
  route_id,
  source = null,
  destination = null,
  distance_km = null,
  duration_minutes = null,
  safety_score = null,
  calibrated_historical_risk = null,
  risk_category = null,
  alternative_routes = null,
  live_traffic = null,
  live_incidents = null,
  live_weather = null,
  question = null,
} = {}) {
  const payload = { route_id };
  if (source) payload.source = source;
  if (destination) payload.destination = destination;
  if (distance_km != null) payload.distance_km = distance_km;
  if (duration_minutes != null) payload.duration_minutes = duration_minutes;
  if (safety_score != null) payload.safety_score = safety_score;
  if (calibrated_historical_risk != null) payload.calibrated_historical_risk = calibrated_historical_risk;
  if (risk_category) payload.risk_category = risk_category;
  if (alternative_routes != null) payload.alternative_routes = alternative_routes;
  if (live_traffic) payload.live_traffic = live_traffic;
  if (live_incidents != null) payload.live_incidents = live_incidents;
  if (live_weather != null) payload.live_weather = live_weather;
  if (question) payload.question = question;

  const response = await fetch(`${API_BASE}/api/ai/explain-route`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail?.message || `AI Route Summary failed (${response.status})`);
  }

  return response.json();
}

/**
 * Ask a custom question to the AI Safety Assistant.
 *
 * @param {Object} params
 * @param {string} params.question
 * @param {string} [params.source]
 * @param {string} [params.destination]
 * @param {string} [params.route_id]
 * @param {number} [params.distance_km]
 * @param {number} [params.duration_minutes]
 * @param {number} [params.safety_score]
 * @param {number} [params.calibrated_historical_risk]
 * @param {string} [params.risk_category]
 * @param {number} [params.osm_edge_id]
 * @param {string} [params.segment_id]
 * @param {Object} [params.selected_section]
 * @param {Array<Object>} [params.alternative_routes]
 * @param {string} [params.live_traffic]
 * @param {Array<Object>} [params.live_incidents]
 * @param {Object} [params.live_weather]
 * @returns {Promise<Object>} AskQuestionResponse
 */
export async function askAiAssistant({
  question,
  source = null,
  destination = null,
  route_id = null,
  distance_km = null,
  duration_minutes = null,
  safety_score = null,
  calibrated_historical_risk = null,
  risk_category = null,
  osm_edge_id = null,
  segment_id = null,
  selected_section = null,
  alternative_routes = null,
  top_factors = null,
  live_traffic = null,
  live_incidents = null,
  live_weather = null,
}) {
  const payload = { question };
  if (source) payload.source = source;
  if (destination) payload.destination = destination;
  if (route_id) payload.route_id = route_id;
  if (distance_km != null) payload.distance_km = distance_km;
  if (duration_minutes != null) payload.duration_minutes = duration_minutes;
  if (safety_score != null) payload.safety_score = safety_score;
  if (calibrated_historical_risk != null) payload.calibrated_historical_risk = calibrated_historical_risk;
  if (risk_category) payload.risk_category = risk_category;
  if (osm_edge_id != null) payload.osm_edge_id = Number(osm_edge_id);
  if (segment_id) payload.segment_id = segment_id;
  if (selected_section) payload.selected_section = selected_section;
  if (alternative_routes != null) payload.alternative_routes = alternative_routes;
  if (top_factors != null) payload.top_factors = top_factors;
  if (live_traffic) payload.live_traffic = live_traffic;
  if (live_incidents != null) payload.live_incidents = live_incidents;
  if (live_weather != null) payload.live_weather = live_weather;

  const response = await fetch(`${API_BASE}/api/ai/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail?.message || `AI query failed (${response.status})`);
  }

  return response.json();
}
