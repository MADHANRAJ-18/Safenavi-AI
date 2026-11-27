/**
 * RouteDetailsPanel.jsx
 * Right panel — route list, selected route details, AI summary.
 * Visible when source + destination are set.
 */
import { useState } from 'react';
import { X, RefreshCw } from 'lucide-react';
import RouteAlternatives from '../Routes/RouteAlternatives';
import RouteDetails from '../Routes/RouteDetails';

export default function RouteDetailsPanel({
  routes,
  selectedRoute,
  selectedRouteIndex,
  loading,
  error,
  noRoute,
  onSelectRoute,
  onFindRoutes,
  source,
  destination,
  trafficData,
  incidentData,
  featuresData,
  featuresLoading,
  featuresError,
  weather,
  weatherLoading,
  trafficLoading,
  incidentLoading,
  recommendation,
  simulatedClosures,
  onToggleSimulatedClosure,
  onRetryFeatures,
  onOpenAiAssistant,
  onRefreshLive,
  isRefreshing,
  onClose,
}) {
  const [activeTab, setActiveTab] = useState('routes'); // 'routes' | 'details'

  // When a route is selected, auto-switch to details tab
  const handleSelectRoute = (route) => {
    onSelectRoute(route);
    setActiveTab('details');
  };

  const hasRoutes = routes && routes.length > 0;
  const canFetch = !!(source && destination);

  if (!canFetch) return null;

  const recommendedRoute = recommendation?.recommendedRoute;

  return (
    <aside className="flex flex-col h-full w-[360px] max-w-full bg-white">
      {/* ── Panel header ── */}
      <div className="flex items-center gap-2 px-4 py-3 border-b border-slate-100 flex-shrink-0">
        <h2 className="text-sm font-bold text-slate-800 flex-1">Routes</h2>
        {hasRoutes && (
          <button
            type="button"
            onClick={onRefreshLive}
            disabled={isRefreshing}
            title="Refresh live data"
            className="p-1.5 rounded-md hover:bg-slate-100 text-slate-400 hover:text-slate-600 transition-colors"
          >
            <RefreshCw size={14} className={isRefreshing ? 'animate-spin' : ''} />
          </button>
        )}
        {onClose && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onClose();
            }}
            title="Close routes panel"
            aria-label="Close routes panel"
            className="p-1.5 rounded-md hover:bg-slate-100 text-slate-400 hover:text-slate-600 transition-colors"
          >
            <X size={14} />
          </button>
        )}
      </div>

      {/* ── Tabs (only when routes exist and a route is selected) ── */}
      {hasRoutes && selectedRoute && (
        <div className="flex border-b border-slate-100 flex-shrink-0">
          <button
            type="button"
            onClick={() => setActiveTab('routes')}
            className={`flex-1 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'routes'
                ? 'text-blue-600 border-b-2 border-blue-600'
                : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            All Routes ({routes.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('details')}
            className={`flex-1 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'details'
                ? 'text-blue-600 border-b-2 border-blue-600'
                : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            Route {selectedRouteIndex + 1} Details
          </button>
        </div>
      )}

      {/* ── Content ── */}
      <div className="flex-1 overflow-y-auto">
        {/* Routes tab */}
        {(!hasRoutes || !selectedRoute || activeTab === 'routes') && (
          <div className="p-3">
            <RouteAlternatives
              routes={routes}
              selectedRoute={selectedRoute}
              loading={loading}
              error={error}
              noRoute={noRoute}
              onSelectRoute={handleSelectRoute}
              onFindRoutes={onFindRoutes}
              canFetch={canFetch}
              trafficData={trafficData}
              incidentData={incidentData}
              featuresData={featuresData}
              featuresLoading={featuresLoading}
              recommendation={recommendation}
              onToggleSimulatedClosure={onToggleSimulatedClosure}
              simulatedClosures={simulatedClosures}
            />
          </div>
        )}

        {/* Details tab */}
        {hasRoutes && selectedRoute && activeTab === 'details' && (
          <div className="p-3">
            <RouteDetails
              route={selectedRoute}
              index={selectedRouteIndex >= 0 ? selectedRouteIndex : 0}
              incidentAnalysis={incidentData[selectedRoute?.id]}
              incidentError={null}
              trafficSummary={trafficData[selectedRoute?.id]?.route_summary}
              featureData={featuresData[selectedRoute?.id] ?? null}
              allRoutes={routes}
              allFeaturesData={featuresData}
              featuresLoading={featuresLoading}
              featuresError={featuresError}
              onRetryFeatures={onRetryFeatures}
              weather={weather}
              weatherLoading={weatherLoading}
              trafficLoading={trafficLoading}
              incidentLoading={incidentLoading}
              recommendation={recommendation}
              onSelectRecommended={() => {
                if (recommendedRoute) handleSelectRoute(recommendedRoute);
              }}
              onToggleSimulatedClosure={() => onToggleSimulatedClosure(selectedRoute.id)}
              isSimulatedClosed={simulatedClosures.has(selectedRoute?.id)}
              onOpenAiAssistant={onOpenAiAssistant}
            />
          </div>
        )}
      </div>
    </aside>
  );
}
