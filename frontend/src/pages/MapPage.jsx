/**
 * MapPage.jsx — redesigned three-column layout
 * Left sidebar | Central map | Right route panel
 */

import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { Route as RouteIcon, Sparkles, ChevronRight, ChevronLeft, Menu } from 'lucide-react';
import { useLocation }  from '../hooks/useLocation';
import { useRoute }    from '../hooks/useRoute';
import useTraffic     from '../hooks/useTraffic';
import useIncidents    from '../hooks/useIncidents';
import useWeather     from '../hooks/useWeather';
import useFeatures    from '../hooks/useFeatures';
import MapView      from '../components/Map/MapView';
import Sidebar      from '../components/Layout/Sidebar';
import RouteDetailsPanel from '../components/Layout/RouteDetailsPanel';
import AiAssistantDrawer from '../components/Safety/AiAssistantDrawer';
import WhyThisSection  from '../components/Safety/WhyThisSection';
import { getHistoricalRiskHeatmap, getAccidentHotspots } from '../services/featuresApi';
import { getRouteRecommendation }  from '../utils/routeRecommendation';
import { loadMapSession, saveMapSession } from '../utils/sessionStorage';

export default function MapPage() {
  const initialSession = useMemo(() => loadMapSession(), []);

  // ── Location ──────────────────────────────────────────────────────────────
  const [source,        setSource]        = useState(() => initialSession?.source ?? null);
  const [destination,     setDestination]     = useState(() => initialSession?.destination ?? null);
  const [selectedLocationType, setSelectedLocationType] = useState(() => initialSession?.selectedLocationType ?? 'destination');
  const [mapViewState, setMapViewState] = useState(() => initialSession?.mapView ?? null);

  const handleMapMove = useCallback((view) => { setMapViewState(view); }, []);

  const {
    location: gpsLocation,
    loading: locationLoading,
    error:  locationError,
    getLocation,
  } = useLocation();

  useEffect(() => {
    if (gpsLocation && !source && !initialSession?.source) setSource(gpsLocation);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gpsLocation]);

  // ── Routing ───────────────────────────────────────────────────────────────
  const {
    routes,
    selectedRoute,
    loading: routeLoading,
    error:  routeError,
    noRoute,
    fetchRoutes,
    selectRoute,
    clearRoutes,
  } = useRoute(
    initialSession?.routes ?? [],
    initialSession?.selectedRoute ?? null
  );

  // ── Traffic ───────────────────────────────────────────────────────────────
  const {
    trafficData,
    loading: trafficLoading,
    analyzeTrafficForRoutes,
  } = useTraffic();

  // ── Incidents ─────────────────────────────────────────────────────────────
  const {
    incidentData,
    loading: incidentLoading,
    analyzeIncidentsForRoutes,
    refreshIncidents,
  } = useIncidents();

  // ── Weather ───────────────────────────────────────────────────────────────
  const {
    weather,
    loading: weatherLoading,
    fetchWeather,
  } = useWeather();

  // ── Features + Safety Score ───────────────────────────────────────────────
  const {
    featuresData,
    featuresLoading,
    featuresError,
    analyzeFeatures,
    retryFeatures,
    clearFeatures,
  } = useFeatures();

  const getRouteMidpoint = useCallback((route) => {
    const coords = route?.geometry?.coordinates;
    if (!coords || coords.length === 0) return null;
    const mid = coords[Math.floor(coords.length / 2)];
    return { latitude: mid[1], longitude: mid[0] };
  }, []);

  // ── Simulated Closures ────────────────────────────────────────────────────
  const [simulatedClosures, setSimulatedClosures] = useState(() => new Set());

  const handleToggleSimulatedClosure = useCallback((routeId) => {
    setSimulatedClosures((prev) => {
      const next = new Set(prev);
      if (next.has(routeId)) { next.delete(routeId); } else { next.add(routeId); }
      return next;
    });
  }, []);

  // ── Recommendation Engine ─────────────────────────────────────────────────
  const recommendation = useMemo(() => {
    return getRouteRecommendation({ routes, featuresData, incidentData, trafficData, simulatedClosures });
  }, [routes, featuresData, incidentData, trafficData, simulatedClosures]);

  const {
    theoreticallySafestRoute,
    recommendedRoute,
    recommendedScore,
    isAlternativeRecommendation,
    closureMap,
  } = recommendation;

  const [userSelectedManually, setUserSelectedManually] = useState(false);

  useEffect(() => {
    setUserSelectedManually(false);
    setSimulatedClosures(new Set());
  }, [source, destination, routes]);

  useEffect(() => {
    if (userSelectedManually || !recommendedRoute) return;
    if (recommendedRoute.id !== selectedRoute?.id) {
      console.info(
        `[SafeRoute AI] Auto-recommending route: ${recommendedRoute.id} ` +
        `(Score: ${recommendedScore ?? '—'}/100, isAlternative: ${isAlternativeRecommendation})`
      );
      selectRoute(recommendedRoute);
    }
  }, [recommendedRoute, recommendedScore, isAlternativeRecommendation, userSelectedManually, selectRoute, selectedRoute?.id]);

  const selectedRouteIndex = routes.findIndex((r) => r.id === selectedRoute?.id);

  // ── Clear routes on location change ──────────────────────────────────────
  const isFirstMount = useRef(true);
  const prevSourceRef = useRef(source);
  const prevDestRef = useRef(destination);

  useEffect(() => {
    if (isFirstMount.current) {
      isFirstMount.current = false;
      prevSourceRef.current = source;
      prevDestRef.current = destination;
      return;
    }
    const sChanged = JSON.stringify(prevSourceRef.current) !== JSON.stringify(source);
    const dChanged = JSON.stringify(prevDestRef.current) !== JSON.stringify(destination);
    if (sChanged || dChanged) {
      clearRoutes();
      clearFeatures();
      prevSourceRef.current = source;
      prevDestRef.current = destination;
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, destination, clearRoutes, clearFeatures]);

  // ── Module handoffs ───────────────────────────────────────────────────────
  useEffect(() => {
    if (source && destination) {
      window.__saferoute_input = {
        source:   { name: source.name, latitude: source.latitude, longitude: source.longitude },
        destination: { name: destination.name, latitude: destination.latitude, longitude: destination.longitude },
      };
    }
    if (routes.length > 0) {
      window.__saferoute_routes = routes;
      console.info('[SafeRoute AI] Routes ready for Modules 3, 4, 5 & 8:', routes);
      analyzeTrafficForRoutes(routes);
      analyzeIncidentsForRoutes(routes);
      analyzeFeatures(routes);  // Module 7 + 8: features & safety scores
      const midpoint = getRouteMidpoint(routes[0]);
      if (midpoint) fetchWeather(midpoint.latitude, midpoint.longitude);
    }
  }, [source, destination, routes, analyzeTrafficForRoutes, analyzeIncidentsForRoutes, analyzeFeatures, fetchWeather, getRouteMidpoint]);

  // ── Layer Visibility ──────────────────────────────────────────────────────
  const [layerVisibility, setLayerVisibility] = useState(
    () => initialSession?.layerVisibility ?? {
      historicalRisk: true,
      traffic: true,
      incidents: true,
      weather: true,
      hotspots: false,
    }
  );

  const handleToggleLayer = useCallback((layerKey) => {
    setLayerVisibility((prev) => ({ ...prev, [layerKey]: !prev[layerKey] }));
  }, []);

  // ── Session save ──────────────────────────────────────────────────────────
  useEffect(() => {
    saveMapSession({
      source,
      destination,
      selectedLocationType,
      routes,
      selectedRoute,
      layerVisibility,
      mapView: mapViewState,
    });
  }, [source, destination, selectedLocationType, routes, selectedRoute, layerVisibility, mapViewState]);

  // ── Heatmap edges ─────────────────────────────────────────────────────────
  const [standaloneHeatmapEdges, setStandaloneHeatmapEdges] = useState([]);

  useEffect(() => {
    let isMounted = true;
    if (layerVisibility.historicalRisk && standaloneHeatmapEdges.length === 0) {
      getHistoricalRiskHeatmap({ limit: 1200 })
        .then((edges) => { if (isMounted) setStandaloneHeatmapEdges(edges); })
        .catch((err) => console.warn('Could not fetch standalone heatmap:', err));
    }
    return () => { isMounted = false; };
  }, [layerVisibility.historicalRisk, standaloneHeatmapEdges.length]);

  // ── Hotspots ──────────────────────────────────────────────────────────────
  const [hotspotsData, setHotspotsData] = useState(null);

  useEffect(() => {
    let isMounted = true;
    if (layerVisibility.hotspots && !hotspotsData) {
      getAccidentHotspots()
        .then((data) => { if (isMounted && data) setHotspotsData(data); })
        .catch((err) => console.warn('Could not fetch accident hotspots:', err));
    }
    return () => { isMounted = false; };
  }, [layerVisibility.hotspots, hotspotsData]);

  const activeRouteHeatmapEdges = useMemo(() => {
    if (!routes || routes.length === 0) return [];
    if (selectedRoute && featuresData[selectedRoute.id]?.heatmap_edges?.length > 0) {
      return featuresData[selectedRoute.id].heatmap_edges;
    }
    const edgeMap = new Map();
    for (const r of routes) {
      const edges = featuresData[r.id]?.heatmap_edges || [];
      for (const e of edges) { if (!edgeMap.has(e.edge_id)) edgeMap.set(e.edge_id, e); }
    }
    return Array.from(edgeMap.values());
  }, [selectedRoute, routes, featuresData]);

  const displayedHeatmapEdges = useMemo(() => {
    const edgeMap = new Map();
    for (const e of standaloneHeatmapEdges) { if (e && e.edge_id != null) edgeMap.set(e.edge_id, e); }
    for (const e of activeRouteHeatmapEdges) { if (e && e.edge_id != null) edgeMap.set(e.edge_id, e); }
    return Array.from(edgeMap.values());
  }, [standaloneHeatmapEdges, activeRouteHeatmapEdges]);

  // ── Handlers ──────────────────────────────────────────────────────────────
  const handleSourceChange = useCallback((place) => setSource(place), []);
  const handleDestChange  = useCallback((place) => setDestination(place), []);
  const handleTypeChange  = useCallback((type) => setSelectedLocationType(type), []);

  // ── UI State ──────────────────────────────────────────────────────────────
  const [aiDrawerOpen, setAiDrawerOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [routePanelOpen, setRoutePanelOpen] = useState(false);

  // Map size invalidation ref
  const mapRef = useRef(null);

  const handleToggleRoutePanel = useCallback((open) => {
    setRoutePanelOpen(open);
    setTimeout(() => {
      if (mapRef.current) mapRef.current.invalidateSize();
    }, 300);
  }, []);

  const handleSelectRoute = useCallback((route) => {
    setUserSelectedManually(true);
    selectRoute(route);
    handleToggleRoutePanel(true);
  }, [selectRoute, handleToggleRoutePanel]);

  const handleFindRoutes = useCallback(() => {
    if (source && destination) {
      handleToggleRoutePanel(true);
      fetchRoutes(source, destination);
    }
  }, [source, destination, fetchRoutes, handleToggleRoutePanel]);

  // Open route panel when routes arrive
  useEffect(() => {
    if (routes.length > 0) setRoutePanelOpen(true);
  }, [routes.length]);

  // ── Selected segment (for WhyThisSection) ────────────────────────────────
  const [selectedSegment, setSelectedSegment] = useState(null);

  const handleSegmentSelect = useCallback((segment) => {
    setSelectedSegment(segment);
  }, []);

  const handleCloseWhyThisSection = useCallback(() => {
    setSelectedSegment(null);
  }, []);

  // ── Sidebar collapse toggle ─────────────────────────────────────────────
  const handleSidebarToggle = useCallback(() => {
    setSidebarCollapsed((c) => !c);
    // Invalidate map after CSS transition
    setTimeout(() => {
      if (mapRef.current) mapRef.current.invalidateSize();
    }, 300);
  }, []);

  const isRefreshing = incidentLoading || featuresLoading;

  const handleRefreshLive = useCallback(() => {
    refreshIncidents();
    if (routes.length > 0) analyzeFeatures(routes, true);
  }, [refreshIncidents, analyzeFeatures, routes]);

  return (
    <div className="app-layout">
      {/* ── Mobile overlay backdrop ── */}
      {mobileSidebarOpen && (
        <div
          className="fixed inset-0 bg-black/40 z-[1100] md:hidden"
          onClick={() => setMobileSidebarOpen(false)}
        />
      )}

      {/* ── LEFT SIDEBAR ── */}
      <Sidebar
        source={source}
        destination={destination}
        selectedLocationType={selectedLocationType}
        onSourceChange={handleSourceChange}
        onDestinationChange={handleDestChange}
        onTypeChange={handleTypeChange}
        userCoords={gpsLocation}
        locationLoading={locationLoading}
        locationError={locationError}
        onRequestLocation={getLocation}
        onFindRoutes={handleFindRoutes}
        routeLoading={routeLoading}
        canFetch={!!(source && destination)}
        layerVisibility={layerVisibility}
        onToggleLayer={handleToggleLayer}
        collapsed={sidebarCollapsed}
        onToggleCollapse={handleSidebarToggle}
        mobileOpen={mobileSidebarOpen}
        onMobileClose={() => setMobileSidebarOpen(false)}
      />

      {/* ── SIDEBAR EXPAND BUTTON (when collapsed on desktop) ── */}
      {sidebarCollapsed && (
        <button
          type="button"
          onClick={handleSidebarToggle}
          className="absolute left-0 top-1/2 -translate-y-1/2 z-20 bg-white border border-slate-200 border-l-0 rounded-r-lg p-2 shadow-md hover:bg-slate-50 text-slate-500 hover:text-slate-700 transition-colors hidden md:flex"
          aria-label="Expand sidebar"
        >
          <ChevronRight size={16} />
        </button>
      )}

      {/* ── CENTRAL MAP ── */}
      <div className="map-area">
        <MapView
          source={source}
          destination={destination}
          currentLocation={gpsLocation}
          routes={routes}
          selectedRoute={selectedRoute}
          onSelectRoute={handleSelectRoute}
          trafficData={trafficData}
          incidentData={incidentData}
          featuresData={featuresData}
          heatmapEdges={displayedHeatmapEdges}
          hotspotsData={hotspotsData}
          showHotspots={layerVisibility.hotspots}
          showHistoricalRisk={layerVisibility.historicalRisk}
          showTraffic={layerVisibility.traffic}
          showIncidents={layerVisibility.incidents}
          closureMap={closureMap}
          initialCenter={mapViewState?.center}
          initialZoom={mapViewState?.zoom}
          onMapMove={handleMapMove}
          onSegmentSelect={handleSegmentSelect}
          mapRef={mapRef}
        />

        {/* ── Mobile top bar (hamburger + AI button) ── */}
        <div className="absolute top-3 left-3 z-[900] flex items-center gap-2 md:hidden">
          <button
            type="button"
            onClick={() => setMobileSidebarOpen(true)}
            className="bg-white border border-slate-200 rounded-xl p-2.5 shadow-md text-slate-600 hover:text-slate-800"
          >
            <Menu size={18} />
          </button>
        </div>

        {/* ── Floating AI Assistant button ── */}
        <button
          type="button"
          onClick={() => setAiDrawerOpen(true)}
          className="absolute top-3 right-3 z-[900] flex items-center gap-1.5 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-3 py-2 rounded-xl shadow-lg transition-colors"
        >
          <Sparkles size={14} className="text-blue-200" />
          <span className="hidden sm:inline">AI Assistant</span>
          <span className="sm:hidden">AI</span>
        </button>

        {/* ── Reopen route panel trigger (shown when panel is closed and routes exist) ── */}
        {routes.length > 0 && !routePanelOpen && (
          <button
            type="button"
            onClick={() => handleToggleRoutePanel(true)}
            className="absolute bottom-6 left-1/2 -translate-x-1/2 z-[900] bg-blue-600 hover:bg-blue-700 active:bg-blue-800 text-white text-xs font-semibold px-4 py-2.5 rounded-full shadow-xl flex items-center gap-2 transition-all hover:scale-105 active:scale-95"
            title="View Routes"
          >
            <RouteIcon size={14} />
            View Routes ({routes.length})
          </button>
        )}

        {/* ── WhyThisSection — only when a segment is selected ── */}
        {selectedSegment && (
          <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-[900] w-full max-w-sm px-3">
            <WhyThisSection
              edge={selectedSegment?.edge}
              segment={selectedSegment?.segment}
              routeId={selectedSegment?.routeId}
              onClose={handleCloseWhyThisSection}
            />
          </div>
        )}
      </div>

      {/* ── ROUTE PANEL EXPAND BUTTON (when closed on desktop and routes exist) ── */}
      {!routePanelOpen && routes.length > 0 && (
        <button
          type="button"
          onClick={() => handleToggleRoutePanel(true)}
          className="absolute right-0 top-1/2 -translate-y-1/2 z-20 bg-white border border-slate-200 border-r-0 rounded-l-lg p-2 shadow-md hover:bg-slate-50 text-slate-500 hover:text-slate-700 transition-colors hidden md:flex items-center"
          aria-label="Expand route details"
          title="Show Routes"
        >
          <ChevronLeft size={16} />
        </button>
      )}

      {/* ── RIGHT ROUTE DETAILS PANEL ── */}
      {(source && destination) && (
        <div className={`route-panel${routePanelOpen ? ' panel-open' : ''}`}>
          <RouteDetailsPanel
            routes={routes}
            selectedRoute={selectedRoute}
            selectedRouteIndex={selectedRouteIndex}
            loading={routeLoading}
            error={routeError}
            noRoute={noRoute}
            onSelectRoute={handleSelectRoute}
            onFindRoutes={handleFindRoutes}
            source={source}
            destination={destination}
            trafficData={trafficData}
            incidentData={incidentData}
            featuresData={featuresData}
            featuresLoading={featuresLoading}
            featuresError={featuresError}
            weather={weather}
            weatherLoading={weatherLoading}
            trafficLoading={trafficLoading}
            incidentLoading={incidentLoading}
            recommendation={recommendation}
            simulatedClosures={simulatedClosures}
            onToggleSimulatedClosure={handleToggleSimulatedClosure}
            onRetryFeatures={retryFeatures}
            onOpenAiAssistant={() => setAiDrawerOpen(true)}
            onRefreshLive={handleRefreshLive}
            isRefreshing={isRefreshing}
            onClose={() => handleToggleRoutePanel(false)}
          />
        </div>
      )}

      {/* ── AI Assistant Drawer ── */}
      <AiAssistantDrawer
        isOpen={aiDrawerOpen}
        onClose={() => setAiDrawerOpen(false)}
        selectedRoute={selectedRoute}
        featureData={featuresData[selectedRoute?.id] ?? null}
        allRoutes={routes}
        allFeaturesData={featuresData}
        source={source?.name || source?.label || (source ? (source.lat?.toFixed(4) + ', ' + source.lon?.toFixed(4)) : null)}
        destination={destination?.name || destination?.label || (destination ? (destination.lat?.toFixed(4) + ', ' + destination.lon?.toFixed(4)) : null)}
        trafficData={trafficData}
        incidentData={incidentData}
        weather={weather}
      />
    </div>
  );
}
