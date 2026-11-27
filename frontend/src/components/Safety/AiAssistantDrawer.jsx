/**
 * frontend/src/components/Safety/AiAssistantDrawer.jsx
 * ====================================================
 * Enterprise AI Safety Assistant side drawer.
 * Powered by Groq API + openai/gpt-oss-120b.
 *
 * Responsibilities:
 *  - Interactive Q&A grounded strictly in SafeRoute AI's structured evidence
 *  - Complete contextual awareness of origin, destination, route metrics, and live conditions
 *  - Rich markdown formatting (paragraphs, headings, bold emphasis, and bullets)
 *  - Quick suggested queries for rapid user interaction
 *  - Clear disclaimer that scores are produced by backend XGBoost, not the LLM
 */

import { useState, useRef, useEffect } from 'react';
import {
  Sparkles,
  Send,
  X,
  Bot,
  User,
  Shield,
  Loader2,
  Trash2,
  AlertCircle,
} from 'lucide-react';
import { askAiAssistant } from '../../services/aiApi';

const SUGGESTED_QUERIES = [
  'Why is this route scored this way?',
  'Compare my candidate routes.',
  'What are the key risk factors on this route?',
  'Are there any closures or accidents ahead?',
  'What are the current traffic and weather conditions?',
];

function renderInlineFormatting(text) {
  if (!text) return null;
  // Clean up escaped asterisks and backslashes
  const unescaped = text.replace(/\\\*/g, '*');
  // Splits by **bold** text
  const parts = unescaped.split(/(\**[^*]+\**)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={i} className="font-semibold text-slate-900 dark:text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

function isTableLine(line) {
  const trimmed = line.trim();
  return trimmed.startsWith('|') && trimmed.endsWith('|') && trimmed.length > 2;
}

function isTableDelimiter(line) {
  const trimmed = line.trim();
  return isTableLine(trimmed) && /^\|?(\s*:?-{2,}:?\s*\|)+\s*$/.test(trimmed);
}

function parseTableRow(line) {
  const cells = line.trim().split('|');
  if (cells.length >= 2 && cells[0].trim() === '' && cells[cells.length - 1].trim() === '') {
    return cells.slice(1, -1).map((c) => c.trim());
  }
  return cells.map((c) => c.trim()).filter((c) => c.length > 0);
}

function MarkdownTable({ headers, rows }) {
  if (!headers || headers.length === 0) return null;

  return (
    <div className="my-2.5 overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-xs">
      <table className="min-w-full divide-y divide-slate-200 dark:divide-slate-700 text-[11px] text-left">
        <thead className="bg-slate-100/90 dark:bg-slate-800/90 text-slate-700 dark:text-slate-200 font-bold text-[10px] uppercase tracking-wider">
          <tr>
            {headers.map((h, i) => (
              <th key={i} className="px-3 py-2 whitespace-nowrap">
                {renderInlineFormatting(h)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {rows.map((row, rowIdx) => (
            <tr
              key={rowIdx}
              className={`transition-colors ${
                rowIdx % 2 === 0
                  ? 'bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800/40'
                  : 'bg-slate-50/60 dark:bg-slate-800/25 hover:bg-slate-50 dark:hover:bg-slate-800/40'
              }`}
            >
              {row.map((cell, colIdx) => {
                const trimmedCell = cell.trim();
                const isFirstCol = colIdx === 0;
                const headerName = (headers[colIdx] || '').toLowerCase();
                const isScoreCol = headerName.includes('score');
                const isRiskCol = headerName.includes('risk category') || headerName.includes('category');

                // Render Route cell with Active or Candidate pill
                if (isFirstCol) {
                  const isActive = trimmedCell.toLowerCase().includes('(active)');
                  const isCandidate = trimmedCell.toLowerCase().includes('(candidate)');
                  const cleanName = trimmedCell.replace(/\((?:active|candidate)\)/gi, '').trim();

                  return (
                    <td key={colIdx} className="px-3 py-2 text-slate-800 dark:text-slate-200 font-semibold whitespace-nowrap">
                      <span>{renderInlineFormatting(cleanName)}</span>
                      {isActive && (
                        <span className="ml-1.5 inline-flex items-center px-1.5 py-0.2 rounded-full text-[9px] font-bold bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">
                          Active
                        </span>
                      )}
                      {isCandidate && (
                        <span className="ml-1.5 inline-flex items-center px-1.5 py-0.2 rounded text-[9px] font-medium bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                          Candidate
                        </span>
                      )}
                    </td>
                  );
                }

                // Render Safety Score pill
                if (isScoreCol && !isNaN(Number(trimmedCell)) && trimmedCell !== '') {
                  const numScore = Number(trimmedCell);
                  const badgeColor =
                    numScore >= 70 ? '#16a34a' : numScore >= 40 ? '#d97706' : '#dc2626';

                  return (
                    <td key={colIdx} className="px-3 py-2 whitespace-nowrap">
                      <span
                        className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold text-white shadow-2xs"
                        style={{ backgroundColor: badgeColor }}
                      >
                        {trimmedCell}
                      </span>
                    </td>
                  );
                }

                // Render Risk Category pill
                if (isRiskCol && trimmedCell && trimmedCell !== '-' && trimmedCell !== '—') {
                  const lower = trimmedCell.toLowerCase();
                  const isLow = lower.includes('low');
                  const isMed = lower.includes('medium') || lower.includes('mod');

                  return (
                    <td key={colIdx} className="px-3 py-2 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold ${
                          isLow
                            ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/80 dark:text-emerald-300'
                            : isMed
                            ? 'bg-amber-100 text-amber-800 dark:bg-amber-950/80 dark:text-amber-300'
                            : 'bg-rose-100 text-rose-800 dark:bg-rose-950/80 dark:text-rose-300'
                        }`}
                      >
                        {trimmedCell}
                      </span>
                    </td>
                  );
                }

                // Render Empty / Dash cell
                if (trimmedCell === '-' || trimmedCell === '—') {
                  return (
                    <td key={colIdx} className="px-3 py-2 text-slate-400 dark:text-slate-500 font-mono whitespace-nowrap">
                      —
                    </td>
                  );
                }

                return (
                  <td key={colIdx} className="px-3 py-2 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                    {renderInlineFormatting(trimmedCell)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function FormattedAssistantMessage({ content }) {
  if (!content) return null;

  const lines = content.split('\n');
  const elements = [];
  let currentList = [];

  const flushList = (key) => {
    if (currentList.length > 0) {
      elements.push(
        <ul key={`ul-${key}`} className="space-y-1.5 my-1.5 pl-0.5">
          {currentList.map((item, idx) => (
            <li key={idx} className="flex items-start gap-1.5 leading-relaxed">
              <span className="w-1.5 h-1.5 rounded-full bg-indigo-500 dark:bg-indigo-400 mt-1.5 shrink-0" />
              <span className="flex-1">{renderInlineFormatting(item)}</span>
            </li>
          ))}
        </ul>
      );
      currentList = [];
    }
  };

  let i = 0;
  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      flushList(i);
      i++;
      continue;
    }

    // 1. Table Detection
    if (isTableLine(trimmed)) {
      flushList(i);
      const tableLines = [];
      const startIdx = i;
      while (i < lines.length && isTableLine(lines[i])) {
        tableLines.push(lines[i]);
        i++;
      }

      if (tableLines.length >= 2 && isTableDelimiter(tableLines[1])) {
        const headers = parseTableRow(tableLines[0]);
        const rows = tableLines.slice(2).map(parseTableRow);
        elements.push(<MarkdownTable key={`table-${startIdx}`} headers={headers} rows={rows} />);
      } else {
        // Fallback: if not a valid delimiter table, render as individual lines
        tableLines.forEach((tl, tlIdx) => {
          elements.push(
            <p key={`p-${startIdx}-${tlIdx}`} className="leading-relaxed my-1 font-mono text-[11px]">
              {renderInlineFormatting(tl)}
            </p>
          );
        });
      }
      continue;
    }

    // 2. Markdown Section Headings (### Title or ## Title)
    if (trimmed.startsWith('###') || trimmed.startsWith('##')) {
      flushList(i);
      const headingText = trimmed.replace(/^#+\s*/, '');
      elements.push(
        <h4 key={`h-${i}`} className="font-bold text-slate-900 dark:text-slate-100 mt-2.5 mb-1 text-xs tracking-tight">
          {headingText}
        </h4>
      );
      i++;
      continue;
    }

    // 3. Bullet lines (- or * or •)
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ') || trimmed.startsWith('• ')) {
      const bulletText = trimmed.replace(/^[-*•]\s+/, '');
      currentList.push(bulletText);
      i++;
      continue;
    }

    // 4. Section titles without markdown hashes (e.g. "Evidence & Findings" or "Live conditions (same for all routes)")
    const isSectionHeader =
      trimmed === 'Evidence & Findings' ||
      trimmed === 'Direct Answer' ||
      trimmed === 'Practical Recommendation' ||
      trimmed === 'Why It Matters' ||
      trimmed === 'Key Risk Factors' ||
      trimmed.endsWith(':') ||
      (trimmed.length < 40 &&
        !trimmed.includes('.') &&
        /^[A-Z]/.test(trimmed) &&
        i + 1 < lines.length &&
        (isTableLine(lines[i + 1]) ||
          lines[i + 1].trim().startsWith('•') ||
          lines[i + 1].trim().startsWith('-')));

    if (isSectionHeader) {
      flushList(i);
      elements.push(
        <h4 key={`subh-${i}`} className="font-bold text-slate-900 dark:text-slate-100 mt-2.5 mb-1 text-xs tracking-tight">
          {trimmed.replace(/:$/, '')}
        </h4>
      );
      i++;
      continue;
    }

    // 5. Footnote text (e.g. \*Safety scores and calibrated risk come from...)
    const isFootnote = trimmed.startsWith('\\*') || (trimmed.startsWith('*') && !trimmed.startsWith('* '));
    if (isFootnote) {
      flushList(i);
      elements.push(
        <p key={`fn-${i}`} className="text-[10px] text-slate-500 dark:text-slate-400 italic my-1 leading-snug">
          {renderInlineFormatting(trimmed)}
        </p>
      );
      i++;
      continue;
    }

    // 6. Regular paragraph
    flushList(i);
    elements.push(
      <p key={`p-${i}`} className="leading-relaxed my-1">
        {renderInlineFormatting(trimmed)}
      </p>
    );
    i++;
  }

  flushList(lines.length);
  return <div className="space-y-1 text-xs">{elements}</div>;
}

export default function AiAssistantDrawer({
  isOpen,
  onClose,
  selectedRoute = null,
  featureData = null,
  selectedSection = null,
  allRoutes = [],
  allFeaturesData = {},
  source = null,
  destination = null,
  trafficData = null,
  incidentData = null,
  weather = null,
}) {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        'Hello! How can I help you with your route, safety score, or live travel conditions today?',
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    if (isOpen) scrollToBottom();
  }, [messages, isOpen]);

  const handleSend = async (customText = null) => {
    const textToSend = customText || input;
    if (!textToSend.trim() || loading) return;

    const userMsg = { role: 'user', content: textToSend };
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const alternative_routes = allRoutes
        .filter((r) => r.id !== selectedRoute?.id)
        .map((r) => ({
          route_id: r.id,
          distance_km: r.distance_meters ? r.distance_meters / 1000.0 : null,
          duration_minutes: r.duration_seconds ? r.duration_seconds / 60.0 : null,
          safety_score: allFeaturesData[r.id]?.route_safety_score ?? null,
        }));

      let liveTrafficStr = null;
      if (trafficData) {
        liveTrafficStr = trafficData.overall_condition || trafficData.summary || 'Normal city traffic';
      }

      let liveIncidentsList = null;
      if (incidentData?.incidents && Array.isArray(incidentData.incidents)) {
        liveIncidentsList = incidentData.incidents.slice(0, 5).map((inc) => ({
          type: inc.type || inc.incident_type || 'Incident',
          description: inc.description || '',
          distance_m: inc.distance_m || 0,
          is_closure: Boolean(inc.is_closure),
        }));
      }

      let liveWeatherDict = null;
      if (weather) {
        const wCondition =
          weather.condition ||
          weather.weather_main ||
          weather.weather?.weather?.main ||
          'Clear';
        const wDesc =
          weather.description ||
          weather.weather_description ||
          weather.weather?.weather?.description ||
          'clear conditions';
        const wTemp =
          weather.temp_c ??
          weather.temperature_c ??
          weather.weather?.temperature_c ??
          weather.features?.temperature_c ??
          26.0;
        const wRain =
          weather.rain_1h_mm ??
          weather.weather?.rain_1h_mm ??
          weather.features?.rain_1h_mm ??
          0.0;
        const wVis =
          weather.visibility_m ??
          weather.weather?.visibility_m ??
          weather.features?.visibility_m ??
          10000;

        liveWeatherDict = {
          condition: wCondition,
          description: wDesc,
          temp_c: wTemp != null ? Math.round(Number(wTemp) * 10) / 10 : 26.0,
          rain_mm: Number(wRain) || 0.0,
          visibility_m: Number(wVis) || 10000,
        };
      }

      const resp = await askAiAssistant({
        question: textToSend,
        source: source || null,
        destination: destination || null,
        route_id: selectedRoute?.id,
        distance_km: selectedRoute?.distance_meters ? selectedRoute.distance_meters / 1000.0 : null,
        duration_minutes: selectedRoute?.duration_seconds ? selectedRoute.duration_seconds / 60.0 : null,
        safety_score: featureData?.route_safety_score ?? null,
        calibrated_historical_risk: featureData?.route_calibrated_risk_prob ?? null,
        risk_category: featureData?.route_risk_category ?? null,
        osm_edge_id: selectedSection?.edge_id ?? selectedSection?.unique_edge_id ?? null,
        segment_id: selectedSection?.segment_id ?? null,
        alternative_routes: alternative_routes.length > 0 ? alternative_routes : null,
        top_factors: featureData?.top_factors ?? selectedSection?.top_factors ?? null,
        live_traffic: liveTrafficStr,
        live_incidents: liveIncidentsList,
        live_weather: liveWeatherDict,
      });

      const assistantMsg = {
        role: 'assistant',
        content: resp.answer || 'I could not generate an explanation for that query.',
        status: resp.status,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: 'AI explanation temporarily unavailable. The core routing and Safety Scores remain operational.',
          status: 'fallback',
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleClearChat = () => {
    setMessages([
      {
        role: 'assistant',
        content:
          'Chat reset. How can I help you with your route today?',
      },
    ]);
  };

  if (!isOpen) return null;

  const score = featureData?.route_safety_score ?? null;

  return (
    <div
      className="fixed inset-y-0 right-0 z-[2000] w-full max-w-md bg-white dark:bg-slate-900 border-l border-slate-200 dark:border-slate-800 shadow-2xl flex flex-col transition-all duration-300"
      role="dialog"
      aria-label="AI Safety Assistant"
    >
      {/* ── Top Bar ── */}
      <div className="p-4 bg-gradient-to-r from-slate-950 via-indigo-950 to-slate-900 text-white flex items-center justify-between border-b border-indigo-900/40">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-indigo-600/30 border border-indigo-500/40 flex items-center justify-center text-indigo-300 shadow-xs">
            <Sparkles size={17} className="animate-pulse" />
          </div>
          <div>
            <div className="font-bold text-sm tracking-tight text-white flex items-center gap-1.5">
              <span>SafeRoute AI Assistant</span>
            </div>
            <div className="text-[11px] text-slate-400">
              Authoritative road-safety and route intelligence
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleClearChat}
            title="Clear chat"
            className="p-1.5 text-slate-400 hover:text-slate-200 rounded-lg hover:bg-slate-800/60 transition-colors"
          >
            <Trash2 size={15} />
          </button>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 text-slate-400 hover:text-white rounded-lg hover:bg-slate-800/60 transition-colors"
          >
            <X size={17} />
          </button>
        </div>
      </div>

      {/* ── Active Route / Section Context Banner ── */}
      <div className="px-4 py-2 bg-indigo-50/70 dark:bg-indigo-950/30 border-b border-indigo-100 dark:border-indigo-900/40 flex items-center justify-between text-xs">
        <div className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300 truncate mr-2">
          <Shield size={13} className="text-indigo-600 dark:text-indigo-400 shrink-0" />
          <span className="shrink-0 font-medium">Context:</span>
          <span className="font-semibold text-slate-800 dark:text-slate-100 truncate">
            {source && destination
              ? `${source} → ${destination}`
              : selectedRoute
              ? `Route ${selectedRoute.id.replace('route_', '')}`
              : 'Bengaluru Map'}
          </span>
          {selectedSection && (
            <span className="text-[11px] text-slate-500 shrink-0">
              · Section #{selectedSection.segment_index != null ? selectedSection.segment_index + 1 : ''}
            </span>
          )}
        </div>
        {score !== null && (
          <span className="font-bold text-indigo-700 dark:text-indigo-300 bg-indigo-100/80 dark:bg-indigo-900/60 px-2 py-0.5 rounded-full text-[10px] shrink-0">
            Score: {score}/100
          </span>
        )}
      </div>

      {/* ── Chat Messages ── */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3.5 text-xs">
        {messages.map((msg, i) => {
          const isUser = msg.role === 'user';
          return (
            <div
              key={i}
              className={`flex gap-2.5 ${isUser ? 'justify-end' : 'justify-start'}`}
            >
              {!isUser && (
                <div className="w-6 h-6 rounded-full bg-indigo-100 dark:bg-indigo-900/60 text-indigo-600 dark:text-indigo-300 flex items-center justify-center shrink-0 mt-0.5 shadow-xs">
                  <Bot size={13} />
                </div>
              )}
              <div
                className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 leading-relaxed text-xs shadow-xs ${
                  isUser
                    ? 'bg-indigo-600 text-white rounded-tr-xs'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-800 dark:text-slate-100 border border-slate-200/60 dark:border-slate-700/60 rounded-tl-xs'
                }`}
              >
                {isUser ? (
                  msg.content
                ) : (
                  <FormattedAssistantMessage content={msg.content} />
                )}
              </div>
              {isUser && (
                <div className="w-6 h-6 rounded-full bg-slate-200 dark:bg-slate-700 text-slate-600 dark:text-slate-300 flex items-center justify-center shrink-0 mt-0.5">
                  <User size={13} />
                </div>
              )}
            </div>
          );
        })}

        {loading && (
          <div className="flex gap-2.5 items-center text-slate-400 italic">
            <div className="w-6 h-6 rounded-full bg-indigo-100 dark:bg-indigo-900/60 text-indigo-600 dark:text-indigo-300 flex items-center justify-center shrink-0">
              <Bot size={13} />
            </div>
            <div className="bg-slate-100 dark:bg-slate-800 rounded-2xl px-3.5 py-2 flex items-center gap-2 border border-slate-200/50 dark:border-slate-700/50">
              <Loader2 size={13} className="animate-spin text-indigo-500" />
              <span>Analyzing safety evidence & live conditions…</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* ── Suggested Questions ── */}
      <div className="px-4 py-2 border-t border-slate-200/60 dark:border-slate-800/60 bg-slate-50/50 dark:bg-slate-900/50 flex flex-wrap gap-1.5">
        {SUGGESTED_QUERIES.map((q, i) => (
          <button
            key={i}
            type="button"
            onClick={() => handleSend(q)}
            disabled={loading}
            className="text-[11px] bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500 text-slate-700 dark:text-slate-300 px-2.5 py-1 rounded-full transition-colors truncate max-w-full disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {/* ── Input Box ── */}
      <div className="p-3 bg-white dark:bg-slate-900 border-t border-slate-200 dark:border-slate-800">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about this route, hazards, weather, or risk scores…"
            disabled={loading}
            className="flex-1 bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-800 dark:text-slate-100 placeholder:text-slate-400 focus:outline-hidden focus:ring-2 focus:ring-indigo-500 disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={!input.trim() || loading}
            className="w-8 h-8 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white flex items-center justify-center transition-colors shrink-0 shadow-xs"
          >
            <Send size={14} />
          </button>
        </form>
        <p className="mt-1.5 text-[10px] text-slate-400 dark:text-slate-500 text-center flex items-center justify-center gap-1">
          <AlertCircle size={10} />
          Safety scores are calculated from historical road data; AI provides route analysis.
        </p>
      </div>
    </div>
  );
}
