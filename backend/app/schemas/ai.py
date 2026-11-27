"""
backend/app/schemas/ai.py
=========================
Pydantic schemas for the LLM-powered AI Safety Assistant (Groq / GPT-OSS 120B).
Defines structured input/output validation for enterprise-grade safety explanations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ShapFactorSummary(BaseModel):
    """Summarized SHAP factor for explanation and UI display."""
    feature: str = Field(..., description="Feature display label (e.g. 'Road type')")
    raw_feature: Optional[str] = Field(default=None, description="Underlying model feature name")
    direction: str = Field(..., description="'higher_risk' | 'lower_risk' | 'neutral'")
    shap_value: float = Field(..., description="SHAP value in model log-odds space")
    statement: str = Field(..., description="Human-readable non-percentage explanation statement")


class LiveConditionsSummary(BaseModel):
    """Summary of live road conditions separate from historical score."""
    traffic: str = Field(default="Normal flowing traffic", description="Traffic condition summary")
    incidents: List[Dict[str, Any]] = Field(default_factory=list, description="Active verified incidents or closures near route/section")
    weather: Dict[str, Any] = Field(default_factory=dict, description="Live weather conditions")
    freshness: str = Field(default="live", description="'live' | 'stale' | 'unavailable'")


class ExplainSectionRequest(BaseModel):
    """
    Request body for POST /api/ai/explain-section.
    Backend gathers authoritative data using osm_edge_id or segment_id/coords.
    """
    osm_edge_id: Optional[int] = Field(default=None, description="Unique OSM road edge ID")
    segment_id: Optional[str] = Field(default=None, description="UI segment ID (e.g. route_1_seg_002)")
    route_id: Optional[str] = Field(default=None, description="Route identifier")
    segment_coords: Optional[List[List[float]]] = Field(default=None, description="Coordinates [[lon, lat], ...] of segment")
    question: Optional[str] = Field(default=None, description="Optional user question about this section")
    source: Optional[str] = Field(default=None, description="Source location name or coordinates")
    destination: Optional[str] = Field(default=None, description="Destination location name or coordinates")


class ExplainSectionResponse(BaseModel):
    """
    Response body for POST /api/ai/explain-section.
    Safety Score and SHAP values come directly from backend models.
    """
    answer: str = Field(..., description="Natural-language explanation from GPT-OSS 120B")
    safety_score: Optional[int] = Field(None, description="Authoritative historical Safety Score [0, 100]")
    calibrated_historical_risk: Optional[float] = Field(None, description="Bayes-calibrated historical risk probability")
    raw_risk_prob: Optional[float] = Field(None, description="Raw XGBoost risk probability")
    road_type: Optional[str] = Field(None, description="Road functional classification")
    top_factors: List[ShapFactorSummary] = Field(default_factory=list, description="Top SHAP model factors")
    live_conditions: LiveConditionsSummary = Field(default_factory=LiveConditionsSummary, description="Live conditions (traffic/incidents/weather)")
    osm_edge_id: Optional[int] = Field(None, description="Matched OSM edge ID")
    status: str = Field(default="ok", description="'ok' | 'fallback'")


class ExplainRouteRequest(BaseModel):
    """Request body for POST /api/ai/explain-route."""
    route_id: str = Field(..., description="Route identifier (e.g. 'route_1')")
    source: Optional[str] = Field(default=None, description="Source location name or coordinates")
    destination: Optional[str] = Field(default=None, description="Destination location name or coordinates")
    distance_km: Optional[float] = Field(default=None, description="Distance in km")
    duration_minutes: Optional[float] = Field(default=None, description="Duration in minutes")
    safety_score: Optional[int] = Field(default=None, description="Route safety score if already calculated")
    calibrated_historical_risk: Optional[float] = Field(default=None, description="Route calibrated risk probability")
    risk_category: Optional[str] = Field(default=None, description="'low' | 'medium' | 'high'")
    alternative_routes: Optional[List[Dict[str, Any]]] = Field(default=None, description="Other candidate routes for comparison")
    top_factors: Optional[List[ShapFactorSummary]] = Field(default=None, description="Precomputed top factors if available")
    notable_segments: Optional[List[Dict[str, Any]]] = Field(default=None, description="High-risk or notable road segments")
    live_traffic: Optional[str] = Field(default=None, description="Live traffic condition description")
    live_incidents: Optional[List[Dict[str, Any]]] = Field(default=None, description="Live verified incidents")
    live_weather: Optional[Dict[str, Any]] = Field(default=None, description="Live weather condition")
    question: Optional[str] = Field(default=None, description="Optional user question about the route")


class ExplainRouteResponse(BaseModel):
    """Response body for POST /api/ai/explain-route."""
    answer: str = Field(..., description="Natural-language route summary from GPT-OSS 120B")
    route_id: str = Field(..., description="Route identifier")
    safety_score: Optional[int] = Field(None, description="Route historical Safety Score")
    calibrated_historical_risk: Optional[float] = Field(None, description="Route calibrated risk probability")
    top_factors: List[ShapFactorSummary] = Field(default_factory=list, description="Dominant model factors along route")
    live_conditions: LiveConditionsSummary = Field(default_factory=LiveConditionsSummary, description="Live route conditions")
    notable_segments: List[Dict[str, Any]] = Field(default_factory=list, description="Notable high-risk sections")
    status: str = Field(default="ok", description="'ok' | 'fallback'")


class AskQuestionRequest(BaseModel):
    """Request body for POST /api/ai/ask."""
    question: str = Field(..., description="User's query about the route, risk factors, or conditions")
    source: Optional[str] = Field(default=None, description="Source location name or coordinates")
    destination: Optional[str] = Field(default=None, description="Destination location name or coordinates")
    route_id: Optional[str] = Field(default=None, description="Active route context")
    distance_km: Optional[float] = Field(default=None, description="Active route distance in km")
    duration_minutes: Optional[float] = Field(default=None, description="Active route duration in minutes")
    safety_score: Optional[int] = Field(default=None, description="Active route Safety Score [0, 100]")
    calibrated_historical_risk: Optional[float] = Field(default=None, description="Active route calibrated risk")
    risk_category: Optional[str] = Field(default=None, description="'low' | 'medium' | 'high'")
    osm_edge_id: Optional[int] = Field(default=None, description="Selected OSM edge ID context")
    segment_id: Optional[str] = Field(default=None, description="Selected segment context")
    selected_section: Optional[Dict[str, Any]] = Field(default=None, description="Detailed selected section data")
    alternative_routes: Optional[List[Dict[str, Any]]] = Field(default=None, description="Candidate routes for comparison")
    top_factors: Optional[List[ShapFactorSummary]] = Field(default=None, description="Active route or section SHAP factors")
    live_traffic: Optional[str] = Field(default=None, description="Current live traffic condition")
    live_incidents: Optional[List[Dict[str, Any]]] = Field(default=None, description="Active verified incidents")
    live_weather: Optional[Dict[str, Any]] = Field(default=None, description="Current weather data")


class AskQuestionResponse(BaseModel):
    """Response body for POST /api/ai/ask."""
    answer: str = Field(..., description="Answer grounded strictly in SafeRoute evidence")
    safety_score: Optional[int] = Field(None, description="Referenced Safety Score")
    status: str = Field(default="ok", description="'ok' | 'fallback'")
