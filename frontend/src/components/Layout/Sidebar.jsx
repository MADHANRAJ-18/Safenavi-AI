/**
 * Sidebar.jsx
 * Left panel — branding, search, find routes, layer controls, risk legend.
 * Light mode only. 320px fixed width on desktop.
 */
import { Route as RouteIcon, Navigation2, ChevronLeft, ChevronRight } from 'lucide-react';
import SearchBar from '../Search/SearchBar';
import LayerControls from '../Map/LayerControls';

export default function Sidebar({
  // Search props
  source,
  destination,
  selectedLocationType,
  onSourceChange,
  onDestinationChange,
  onTypeChange,
  userCoords,
  locationLoading,
  locationError,
  onRequestLocation,
  // Route props
  onFindRoutes,
  routeLoading,
  canFetch,
  // Layer props
  layerVisibility,
  onToggleLayer,
  // Collapse props
  collapsed,
  onToggleCollapse,
  // Mobile props
  mobileOpen,
  onMobileClose,
}) {
  return (
    <aside
      className={`sidebar flex flex-col h-full${mobileOpen ? ' sidebar-open' : ''}`}
      style={{ width: collapsed ? '0' : undefined, transition: 'width 0.25s ease', overflow: 'hidden' }}
    >
      {/* ── Brand Header ── */}
      <div className="flex items-center gap-2.5 px-4 py-3.5 border-b border-slate-100 flex-shrink-0">
        <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center flex-shrink-0">
          <Navigation2 size={16} className="text-white" strokeWidth={2.5} />
        </div>
        <div className="min-w-0">
          <h1 className="text-sm font-bold text-slate-800 leading-tight">SafeRoute AI</h1>
          <p className="text-[11px] text-slate-400 leading-tight">Bengaluru Navigation</p>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          className="ml-auto p-1.5 rounded-md hover:bg-slate-100 text-slate-400 hover:text-slate-600 transition-colors flex-shrink-0 hidden md:flex items-center justify-center"
          aria-label="Collapse sidebar"
        >
          <ChevronLeft size={16} />
        </button>
        {/* Mobile close button */}
        {onMobileClose && (
          <button
            type="button"
            onClick={onMobileClose}
            className="ml-auto p-1.5 rounded-md hover:bg-slate-100 text-slate-400 hover:text-slate-600 transition-colors flex-shrink-0 md:hidden"
            aria-label="Close sidebar"
          >
            <ChevronLeft size={16} />
          </button>
        )}
      </div>

      {/* ── Scrollable content ── */}
      <div className="flex-1 overflow-y-auto overflow-x-hidden">
        {/* Search section */}
        <div className="px-3 pt-3 pb-2">
          <p className="panel-section-header mb-2">Route Search</p>
          <SearchBar
            source={source}
            destination={destination}
            selectedType={selectedLocationType}
            onSourceChange={onSourceChange}
            onDestinationChange={onDestinationChange}
            onTypeChange={onTypeChange}
            userCoords={userCoords}
            locationLoading={locationLoading}
            locationError={locationError}
            onRequestLocation={onRequestLocation}
            embedded={true}
          />
        </div>

        {/* Find Routes button */}
        {canFetch && (
          <div className="px-3 pb-3">
            <button
              type="button"
              onClick={onFindRoutes}
              disabled={routeLoading}
              className="w-full flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 active:bg-blue-800 disabled:bg-blue-400 text-white text-sm font-semibold py-2.5 px-4 rounded-xl transition-colors shadow-sm"
            >
              <RouteIcon size={15} />
              {routeLoading ? 'Finding routes…' : 'Find Routes'}
            </button>
          </div>
        )}

        {/* Divider */}
        <div className="h-px bg-slate-100 mx-3 my-1" />

        {/* Map Layers section */}
        <div className="px-3 py-3">
          <p className="panel-section-header mb-2">Map Layers</p>
          <LayerControls
            layers={layerVisibility}
            onToggleLayer={onToggleLayer}
            embedded={true}
          />
        </div>
      </div>
    </aside>
  );
}
