import React, { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import {
  roadmapNodes,
  roadmapEdges,
  TOPIC_ENRICHMENTS,
  getUpstreamPrerequisites,
  getDownstreamNextSteps,
  getStagesForChapter,
  searchRoadmap,
} from './data';
import {
  computeOverviewLayout,
  computeOverviewEdgePath,
  computeCompactLayout,
  computeFocusEdgePath,
} from './layout';
import type { PathScope, PathDirection, RoadmapViewMode } from './types';
import {
  buildRoadmapExportSvg,
  getExportFilename,
  svgToPngBlob,
  triggerBlobDownload,
  type ExportFormat,
  type ExportTarget,
  type ExportTheme,
} from './export';
import { levels, tracks, trackDetails, chapters, chapterNotebookUrl } from '../content';
import { SITE_COPY } from '../copy';
import '../theme/roadmap.css';

interface RoadmapPageProps {
  base?: string;
  initialChapterId?: number;
}

/** Splits a title cleanly into up to 2 lines for compact SVG node cards. */
function wrapTitleLines(title: string, maxChars = 16): [string, string] {
  if (title.length <= maxChars) return [title, ''];
  const words = title.split(/\s+/);
  let line1 = '';
  let line2 = '';
  for (const w of words) {
    if ((line1 + ' ' + w).trim().length <= maxChars && line2 === '') {
      line1 = (line1 + ' ' + w).trim();
    } else {
      line2 = (line2 + ' ' + w).trim();
    }
  }
  if (!line1) {
    line1 = title.slice(0, maxChars - 1) + '…';
    line2 = '';
  } else if (line2.length > maxChars) {
    line2 = line2.slice(0, maxChars - 1) + '…';
  }
  return [line1, line2];
}

export function RoadmapPage({ base = import.meta.env.BASE_URL, initialChapterId }: RoadmapPageProps) {
  // Top-level View Mode: Visual DAG vs Accessible Tree/List
  const [viewMode, setViewMode] = useState<'graph' | 'tree'>('graph');

  // Search & Filter states
  const [searchQuery, setSearchQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState('all');
  const [trackFilter, setTrackFilter] = useState('all');
  const [selectedTopicId, setSelectedTopicId] = useState<string | null>(null);

  // Focus & Hover states
  const [selectedChapterId, setSelectedChapterId] = useState<number | null>(initialChapterId || null);
  const [hoveredChapterId, setHoveredChapterId] = useState<number | null>(null);
  const [scope, setScope] = useState<PathScope>('main');
  const [direction, setDirection] = useState<PathDirection>('both');
  const [focusViewMode, setFocusViewMode] = useState<RoadmapViewMode>('staged');

  // Unified SVG Pan & Zoom state
  const [zoomLevel, setZoomLevel] = useState(1);
  const [panOffset, setPanOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const didDragRef = useRef(false);
  const touchStartRef = useRef<{ x: number; y: number } | null>(null);
  const focusRef = useRef<HTMLDivElement>(null);

  // Roadmap Export state
  const [exportScopeChoice, setExportScopeChoice] = useState<string>('auto');
  const [exportThemeChoice, setExportThemeChoice] = useState<'auto' | ExportTheme>('auto');
  const [isExporting, setIsExporting] = useState(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  const isFocusMode = selectedChapterId !== null;
  const isHoverPreview = !isFocusMode && hoveredChapterId !== null;

  // Keyboard navigation: Escape exits focus mode or clears hover
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        if (selectedChapterId !== null) {
          setSelectedChapterId(null);
          setZoomLevel(1);
          setPanOffset({ x: 0, y: 0 });
        } else if (hoveredChapterId !== null) {
          setHoveredChapterId(null);
        }
      }
    }
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [selectedChapterId, hoveredChapterId]);

  // Reset pan/zoom when entering Focus Mode or toggling Focus Graph
  const selectChapter = useCallback((id: number | null) => {
    setSelectedChapterId(id);
    setHoveredChapterId(null);
    setZoomLevel(1);
    setPanOffset({ x: 0, y: 0 });
  }, []);

  const resolveExportTarget = useCallback((): ExportTarget => {
    if (exportScopeChoice === 'full') return { kind: 'full' };
    if (exportScopeChoice.startsWith('level-')) {
      return { kind: 'level', levelId: Number(exportScopeChoice.replace('level-', '')) || 1 };
    }
    if (exportScopeChoice.startsWith('track-')) {
      return { kind: 'track', trackId: exportScopeChoice.replace('track-', '') };
    }
    if (exportScopeChoice === 'learning-path') {
      return {
        kind: 'learning-path',
        chapterId: selectedChapterId ?? 1,
        scope,
        direction,
      };
    }
    if (exportScopeChoice === 'detailed-graph') {
      return {
        kind: 'detailed-graph',
        chapterId: selectedChapterId ?? 1,
        scope,
        direction,
      };
    }

    // Auto: match active UI state
    if (selectedChapterId !== null) {
      return {
        kind: focusViewMode === 'staged' ? 'learning-path' : 'detailed-graph',
        chapterId: selectedChapterId,
        scope,
        direction,
      };
    }
    if (levelFilter !== 'all') {
      return { kind: 'level', levelId: Number(levelFilter) || 1 };
    }
    if (trackFilter !== 'all') {
      return { kind: 'track', trackId: trackFilter };
    }
    return { kind: 'full' };
  }, [exportScopeChoice, selectedChapterId, focusViewMode, scope, direction, levelFilter, trackFilter]);

  const resolveExportTheme = useCallback((): ExportTheme => {
    if (exportThemeChoice === 'light' || exportThemeChoice === 'dark') return exportThemeChoice;
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'dark') return 'dark';
    if (attr === 'light') return 'light';
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }, [exportThemeChoice]);

  const handleExportRoadmap = useCallback(
    async (format: ExportFormat) => {
      if (isExporting) return;
      setIsExporting(true);
      setExportStatus(null);
      try {
        const target = resolveExportTarget();
        const theme = resolveExportTheme();
        const result = buildRoadmapExportSvg(target, theme);
        const filename = getExportFilename(target, theme, format);

        if (format === 'svg') {
          const blob = new Blob([result.svg], { type: 'image/svg+xml;charset=utf-8' });
          triggerBlobDownload(blob, filename);
        } else {
          const pngBlob = await svgToPngBlob(result.svg, result.width, result.height, 2);
          triggerBlobDownload(pngBlob, filename);
        }
        setExportStatus(`Diekspor: ${filename}`);
      } catch (err) {
        setExportStatus(err instanceof Error ? err.message : 'Ekspor gagal.');
      } finally {
        setIsExporting(false);
      }
    },
    [isExporting, resolveExportTarget, resolveExportTheme]
  );

  // Filtered nodes
  const filteredNodes = useMemo(() => {
    let result = searchRoadmap(searchQuery, levelFilter, trackFilter);
    if (selectedTopicId) {
      const topic = TOPIC_ENRICHMENTS.find(t => t.id === selectedTopicId);
      if (topic) {
        result = result.filter(n => topic.chapters.includes(n.id));
      }
    }
    return result;
  }, [searchQuery, levelFilter, trackFilter, selectedTopicId]);

  const filteredNodeIdSet = useMemo(() => new Set(filteredNodes.map(n => n.id)), [filteredNodes]);
  const hasActiveFilter =
    searchQuery.trim() !== '' ||
    levelFilter !== 'all' ||
    trackFilter !== 'all' ||
    selectedTopicId !== null;

  // Overview deterministic layout (40 nodes across 4 horizontal level zones)
  const overviewLayout = useMemo(() => computeOverviewLayout(roadmapNodes), []);

  // Hover traversal & isolation sets for Overview
  const hoverState = useMemo(() => {
    if (!isHoverPreview || hoveredChapterId === null) return null;
    const up =
      direction === 'next' ? { nodeIds: new Set<number>(), edges: [] } : getUpstreamPrerequisites(hoveredChapterId, 'main');
    const down =
      direction === 'prereq' ? { nodeIds: new Set<number>(), edges: [] } : getDownstreamNextSteps(hoveredChapterId, 'main');

    const activeNodeIds = new Set<number>([hoveredChapterId, ...up.nodeIds, ...down.nodeIds]);
    const activeEdgeKeys = new Set<string>();
    for (const e of [...up.edges, ...down.edges]) {
      activeEdgeKeys.add(`${e.source}->${e.target}`);
    }

    return {
      hoveredId: hoveredChapterId,
      upstreamIds: up.nodeIds,
      downstreamIds: down.nodeIds,
      activeNodeIds,
      activeEdgeKeys,
    };
  }, [isHoverPreview, hoveredChapterId, direction]);

  // Partition Overview edges into inactive vs active layers
  const { overviewInactiveEdges, overviewActiveEdges } = useMemo(() => {
    if (!hoverState) {
      return { overviewInactiveEdges: roadmapEdges, overviewActiveEdges: [] as typeof roadmapEdges };
    }
    const inactive: typeof roadmapEdges = [];
    const active: typeof roadmapEdges = [];
    for (const e of roadmapEdges) {
      if (hoverState.activeEdgeKeys.has(`${e.source}->${e.target}`)) {
        active.push(e);
      } else {
        inactive.push(e);
      }
    }
    return { overviewInactiveEdges: inactive, overviewActiveEdges: active };
  }, [hoverState]);

  // Selected chapter & canonical metadata
  const selectedChapter = useMemo(() => {
    if (selectedChapterId === null) return null;
    return roadmapNodes.find(n => n.id === selectedChapterId) || null;
  }, [selectedChapterId]);

  const selectedCanonicalChapter = useMemo(() => {
    if (selectedChapterId === null) return null;
    return chapters.find(c => c.id === selectedChapterId) || null;
  }, [selectedChapterId]);

  // Structured Stages for Focus Mode (respects scope and direction)
  const stages = useMemo(() => {
    if (selectedChapterId === null) return [];
    const allStages = getStagesForChapter(selectedChapterId, scope);
    return allStages.filter(s => {
      if (direction === 'prereq' && s.stage === 4) return false;
      if (direction === 'next' && (s.stage === 1 || s.stage === 2)) return false;
      return true;
    });
  }, [selectedChapterId, scope, direction]);

  // Focus Mode Compact DAG Subgraph
  const focusSubgraph = useMemo(() => {
    if (selectedChapterId === null) return null;
    const up =
      direction === 'next' ? { nodeIds: new Set<number>() } : getUpstreamPrerequisites(selectedChapterId, scope);
    const down =
      direction === 'prereq' ? { nodeIds: new Set<number>() } : getDownstreamNextSteps(selectedChapterId, scope);

    const activeSet = new Set<number>([selectedChapterId, ...up.nodeIds, ...down.nodeIds]);
    const activeIds = Array.from(activeSet).sort((a, b) => a - b);
    const activeEdges = roadmapEdges.filter(e => activeSet.has(e.source) && activeSet.has(e.target));
    const layout = computeCompactLayout(activeIds, activeEdges, selectedChapterId, roadmapNodes);

    return {
      activeIds,
      activeEdges,
      upstreamIds: up.nodeIds,
      downstreamIds: down.nodeIds,
      layout,
    };
  }, [selectedChapterId, scope, direction]);

  const activeTrackDetail = useMemo(() => {
    if (trackFilter === 'all') return null;
    return trackDetails[trackFilter] || null;
  }, [trackFilter]);

  // Unified Zoom & Pan handlers
  const handleZoom = useCallback((delta: number) => {
    setZoomLevel(prev => Math.min(2.0, Math.max(0.5, Math.round((prev + delta) * 100) / 100)));
  }, []);

  const handleResetCanvasTransform = useCallback(() => {
    setZoomLevel(1);
    setPanOffset({ x: 0, y: 0 });
  }, []);

  const handleResetAll = useCallback(() => {
    setSearchQuery('');
    setLevelFilter('all');
    setTrackFilter('all');
    setSelectedTopicId(null);
    setSelectedChapterId(null);
    setHoveredChapterId(null);
    setScope('main');
    setDirection('both');
    setZoomLevel(1);
    setPanOffset({ x: 0, y: 0 });
  }, []);

  const isSvgCanvasInteractive =
    viewMode === 'graph' && (!isFocusMode || focusViewMode === 'graph');

  const handleMouseDown = (e: React.MouseEvent) => {
    if (!isSvgCanvasInteractive) return;
    // Do not start pan if clicking interactive button or node
    const target = e.target as HTMLElement;
    if (target.closest('button') || target.closest('.roadmap-svg-node')) return;
    setIsDragging(true);
    didDragRef.current = false;
    dragStartRef.current = { x: e.clientX - panOffset.x, y: e.clientY - panOffset.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isDragging || !isSvgCanvasInteractive) return;
    didDragRef.current = true;
    setPanOffset({
      x: e.clientX - dragStartRef.current.x,
      y: e.clientY - dragStartRef.current.y,
    });
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  const handleTouchStart = (e: React.TouchEvent) => {
    if (!isSvgCanvasInteractive || e.touches.length !== 1) return;
    const target = e.target as HTMLElement;
    if (target.closest('button')) return;
    const t = e.touches[0];
    touchStartRef.current = { x: t.clientX - panOffset.x, y: t.clientY - panOffset.y };
  };

  const handleTouchMove = (e: React.TouchEvent) => {
    if (!isSvgCanvasInteractive || !touchStartRef.current || e.touches.length !== 1) return;
    const t = e.touches[0];
    setPanOffset({
      x: t.clientX - touchStartRef.current.x,
      y: t.clientY - touchStartRef.current.y,
    });
  };

  const handleTouchEnd = () => {
    touchStartRef.current = null;
  };

  const handleTopicClick = (topicId: string) => {
    if (selectedTopicId === topicId) {
      setSelectedTopicId(null);
    } else {
      setSelectedTopicId(topicId);
      const topic = TOPIC_ENRICHMENTS.find(t => t.id === topicId);
      if (topic?.trackId) {
        setTrackFilter(topic.trackId);
      }
    }
  };

  const copy = SITE_COPY.roadmap;
  const hoveredNodeObj = hoveredChapterId ? roadmapNodes.find(n => n.id === hoveredChapterId) : null;

  return (
    <div className="roadmap-page">
      {/* 1. Header & Top View Mode Controls */}
      <header className="roadmap-header">
        <div className="roadmap-header-main">
          <span className="eyebrow">{copy.eyebrow}</span>
          <h1>{copy.title}</h1>
          <p className="lead">{copy.subtitle} {copy.lead}</p>
        </div>

        <div className="roadmap-controls-top">
          <div className="roadmap-view-toggle" role="group" aria-label="Mode Tampilan Peta">
            <button
              type="button"
              className={`roadmap-toggle-btn ${viewMode === 'graph' ? 'active' : ''}`}
              onClick={() => setViewMode('graph')}
              aria-pressed={viewMode === 'graph'}
            >
              Grafik Visual (DAG)
            </button>
            <button
              type="button"
              className={`roadmap-toggle-btn ${viewMode === 'tree' ? 'active' : ''}`}
              onClick={() => setViewMode('tree')}
              aria-pressed={viewMode === 'tree'}
            >
              {copy.viewList}
            </button>
          </div>

          <button
            type="button"
            className="roadmap-btn-reset"
            onClick={handleResetAll}
            title="Reset seluruh filter, fokus, dan posisi kanvas (Esc)"
          >
            Reset Tampilan
          </button>
        </div>
      </header>

      {/* 2. Compact Filter & Topic Toolbar */}
      <section className="roadmap-toolbar" aria-label="Filter dan Kontrol Peta Pembelajaran">
        <div className="roadmap-filter-row">
          <div className="roadmap-search-box">
            <input
              id="roadmap-search"
              type="search"
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              placeholder={copy.searchPlaceholder}
              aria-label="Cari nomor chapter, topik, atau kata kunci"
            />
            {searchQuery && (
              <button
                type="button"
                className="roadmap-search-clear"
                onClick={() => setSearchQuery('')}
                aria-label="Bersihkan pencarian"
              >
                ×
              </button>
            )}
          </div>

          <div className="roadmap-level-chips" role="group" aria-label="Filter Level Kurikulum">
            <button
              type="button"
              className={`roadmap-filter-chip ${levelFilter === 'all' ? 'active' : ''}`}
              onClick={() => setLevelFilter('all')}
            >
              Semua (40)
            </button>
            {levels.map(l => (
              <button
                key={l.id}
                type="button"
                className={`roadmap-filter-chip ${levelFilter === String(l.id) ? 'active' : ''}`}
                onClick={() => setLevelFilter(String(l.id))}
              >
                Level {l.id}
              </button>
            ))}
          </div>

          <select
            id="roadmap-track-select"
            className="roadmap-select-inline"
            value={trackFilter}
            onChange={e => setTrackFilter(e.target.value)}
            aria-label={copy.trackFilter}
          >
            <option value="all">{copy.allTracks}</option>
            {tracks.map((t, idx) => {
              const code = (t as { code?: string }).code || String.fromCharCode(65 + idx);
              return (
                <option key={t.id} value={t.id}>
                  Track {code} · {t.title}
                </option>
              );
            })}
          </select>

          {hasActiveFilter && (
            <button
              type="button"
              className="roadmap-btn-reset"
              onClick={() => {
                setSearchQuery('');
                setLevelFilter('all');
                setTrackFilter('all');
                setSelectedTopicId(null);
              }}
            >
              {copy.resetFilters}
            </button>
          )}
        </div>

        <div className="roadmap-subtoolbar">
          <div className="roadmap-topics-group">
            <span className="roadmap-topics-label">Topik Pengayaan:</span>
            {TOPIC_ENRICHMENTS.map(t => (
              <button
                key={t.id}
                type="button"
                className={`roadmap-topic-chip ${selectedTopicId === t.id ? 'active' : ''}`}
                onClick={() => handleTopicClick(t.id)}
                title={t.description}
                aria-pressed={selectedTopicId === t.id}
              >
                {t.title}
              </button>
            ))}
          </div>

          <div className="roadmap-status-bar" aria-live="polite">
            <b>{filteredNodes.length}</b> / 40 chapter ditampilkan · 66 relasi DAG
          </div>
        </div>

        <div className="roadmap-export-bar" aria-label="Ekspor Peta Pembelajaran">
          <div className="roadmap-export-controls">
            <span className="roadmap-topics-label">Ekspor Peta:</span>
            <select
              id="roadmap-export-scope"
              className="roadmap-select-inline"
              value={exportScopeChoice}
              onChange={e => setExportScopeChoice(e.target.value)}
              aria-label="Pilih cakupan diagram untuk diekspor"
            >
              <option value="auto">Sesuai Tampilan Aktif</option>
              <option value="full">Peta Lengkap (40 Chapter)</option>
              <optgroup label="Per Level">
                {levels.map(l => (
                  <option key={l.id} value={`level-${l.id}`}>
                    Level {l.id} · {l.title}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Per Jalur Spesialisasi">
                {tracks.map((t, idx) => {
                  const code = (t as { code?: string }).code || String.fromCharCode(65 + idx);
                  return (
                    <option key={t.id} value={`track-${t.id}`}>
                      Track {code} · {t.title}
                    </option>
                  );
                })}
              </optgroup>
              <optgroup label="Mode Fokus (Chapter Terpilih)">
                <option value="learning-path" disabled={selectedChapterId === null}>
                  {selectedChapterId !== null
                    ? `Alur Belajar (CH ${String(selectedChapterId).padStart(2, '0')})`
                    : 'Alur Belajar (Pilih chapter dulu)'}
                </option>
                <option value="detailed-graph" disabled={selectedChapterId === null}>
                  {selectedChapterId !== null
                    ? `Graf Detail DAG (CH ${String(selectedChapterId).padStart(2, '0')})`
                    : 'Graf Detail DAG (Pilih chapter dulu)'}
                </option>
              </optgroup>
            </select>

            <select
              id="roadmap-export-theme"
              className="roadmap-select-inline"
              value={exportThemeChoice}
              onChange={e => setExportThemeChoice(e.target.value as 'auto' | ExportTheme)}
              aria-label="Pilih tema latar belakang ekspor"
            >
              <option value="auto">Latar: Ikuti Tema</option>
              <option value="light">Latar: Terang (Light)</option>
              <option value="dark">Latar: Gelap (Dark)</option>
            </select>

            <button
              id="roadmap-export-svg-btn"
              type="button"
              className="roadmap-btn-reset"
              disabled={isExporting}
              onClick={() => handleExportRoadmap('svg')}
              title="Unduh diagram vektor SVG lengkap"
            >
              Unduh SVG
            </button>
            <button
              id="roadmap-export-png-btn"
              type="button"
              className="roadmap-btn-reset roadmap-btn-export-primary"
              disabled={isExporting}
              onClick={() => handleExportRoadmap('png')}
              title="Unduh gambar PNG resolusi tinggi (2x)"
            >
              Unduh PNG
            </button>
          </div>
          {exportStatus && (
            <span className="roadmap-export-status" role="status" aria-live="polite">
              {exportStatus}
            </span>
          )}
        </div>
      </section>

      {/* Active Track Info Banner */}
      {activeTrackDetail && (
        <aside className="notice" style={{ margin: 0 }} aria-label="Informasi Jalur Spesialisasi">
          <strong>Track {activeTrackDetail.code}: {activeTrackDetail.title}</strong> — {activeTrackDetail.shortDescription}{' '}
          <a href={`#track/${activeTrackDetail.id}`}>Buka Halaman Track →</a>
        </aside>
      )}

      {/* 3. Main Content Area */}
      {viewMode === 'tree' ? (
        /* Accessible Hierarchical List / Tree View */
        <section className="roadmap-tree-view" aria-label="Daftar Kurikulum Aksesibel">
          {filteredNodes.length === 0 ? (
            <div className="notice" style={{ margin: 0 }}>
              <strong>{copy.emptySearch}</strong>{' '}
              <button
                type="button"
                className="roadmap-btn-reset"
                onClick={() => {
                  setSearchQuery('');
                  setLevelFilter('all');
                  setTrackFilter('all');
                  setSelectedTopicId(null);
                }}
                style={{ marginLeft: '12px' }}
              >
                {copy.resetFilters}
              </button>
            </div>
          ) : (
            levels.map(l => {
              const lvlNodes = filteredNodes.filter(n => n.levelId === l.id);
              if (lvlNodes.length === 0) return null;
              return (
                <div key={l.id} className="roadmap-tree-level">
                  <h3>Level {l.id} · {l.title} ({l.progression})</h3>
                  <ol className="roadmap-tree-list">
                    {lvlNodes.map(n => (
                      <li key={n.id} className="roadmap-tree-item">
                        <div className="roadmap-tree-item-main">
                          <a href={`#chapter/${n.id}`} className="roadmap-tree-item-title">
                            CH {String(n.id).padStart(2, '0')} · {n.title}
                          </a>
                          <div className="roadmap-tree-item-meta">
                            Prasyarat:{' '}
                            {n.prerequisiteIds.length > 0
                              ? n.prerequisiteIds.map(p => `CH ${String(p).padStart(2, '0')}`).join(', ')
                              : 'Fondasi Awal'}{' '}
                            · Jalur:{' '}
                            {n.relatedTrackIds.length > 0
                              ? n.relatedTrackIds
                                  .map(tid => {
                                    const tr = tracks.find(t => t.id === tid);
                                    return tr ? `Track ${(tr as { code?: string }).code || ''}` : tid;
                                  })
                                  .join(', ')
                              : 'Umum'}
                          </div>
                        </div>
                        <div className="roadmap-tree-item-actions">
                          <button
                            type="button"
                            className="roadmap-btn-reset"
                            onClick={() => {
                              setViewMode('graph');
                              setFocusViewMode('staged');
                              selectChapter(n.id);
                            }}
                          >
                            Fokuskan Alur
                          </button>
                          <a className="button primary" href={`#chapter/${n.id}/read`} style={{ padding: '6px 12px', fontSize: '0.82rem' }}>
                            Baca Modul
                          </a>
                        </div>
                      </li>
                    ))}
                  </ol>
                </div>
              );
            })
          )}
        </section>
      ) : (
        /* Visual Graph Canvas Wrapper (Overview DAG or Focus Mode) */
        <div
          ref={focusRef}
          className={`roadmap-canvas-wrapper ${isFocusMode && focusViewMode === 'staged' ? 'staged-mode' : ''}`}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onTouchStart={handleTouchStart}
          onTouchMove={handleTouchMove}
          onTouchEnd={handleTouchEnd}
          style={{
            cursor: isSvgCanvasInteractive ? (isDragging ? 'grabbing' : 'grab') : 'default',
          }}
        >
          {/* Focus Mode Top Banner */}
          {isFocusMode && selectedChapter && (
            <div className="roadmap-focus-banner">
              <div className="roadmap-focus-banner-left">
                <button
                  type="button"
                  className="roadmap-btn-back"
                  onClick={() => selectChapter(null)}
                  title="Kembali ke seluruh peta kurikulum (Esc)"
                >
                  {copy.backToOverview}
                </button>
                <div className="roadmap-focus-node-badge">
                  <span className="badge-code">CH {String(selectedChapter.id).padStart(2, '0')}</span>
                  <span className="badge-title">{selectedChapter.title}</span>
                </div>
              </div>

              <div className="roadmap-focus-banner-controls">
                {/* Staged vs Graph Mode Switcher */}
                <div className="roadmap-scope-control" role="group" aria-label="Tampilan Mode Fokus">
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${focusViewMode === 'staged' ? 'active' : ''}`}
                    onClick={() => {
                      setFocusViewMode('staged');
                      handleResetCanvasTransform();
                    }}
                  >
                    {copy.viewStructured}
                  </button>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${focusViewMode === 'graph' ? 'active' : ''}`}
                    onClick={() => {
                      setFocusViewMode('graph');
                      handleResetCanvasTransform();
                    }}
                  >
                    {copy.viewGraph}
                  </button>
                </div>

                {/* Scope Switcher */}
                <div className="roadmap-scope-control" role="group" aria-label={copy.scopeLabel}>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${scope === 'main' ? 'active' : ''}`}
                    onClick={() => setScope('main')}
                  >
                    {copy.scopeMain}
                  </button>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${scope === 'all' ? 'active' : ''}`}
                    onClick={() => setScope('all')}
                  >
                    {copy.scopeAll}
                  </button>
                </div>

                {/* Direction Switcher */}
                <div className="roadmap-scope-control" role="group" aria-label={copy.directionLabel}>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${direction === 'prereq' ? 'active' : ''}`}
                    onClick={() => setDirection('prereq')}
                  >
                    {copy.directionPrereq}
                  </button>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${direction === 'next' ? 'active' : ''}`}
                    onClick={() => setDirection('next')}
                  >
                    {copy.directionNext}
                  </button>
                  <button
                    type="button"
                    className={`roadmap-scope-btn ${direction === 'both' ? 'active' : ''}`}
                    onClick={() => setDirection('both')}
                  >
                    {copy.directionBoth}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Overview Interaction Hint Bar */}
          {!isFocusMode && (
            <div className={`roadmap-interaction-hint ${isHoverPreview ? 'active-isolation' : ''}`}>
              {isHoverPreview && hoveredNodeObj ? (
                <span className="roadmap-isolation-status">
                  <strong>Pratinjau Kursor:</strong> CH {String(hoveredNodeObj.id).padStart(2, '0')} — {hoveredNodeObj.title} (
                  {hoverState?.activeNodeIds.size || 1} node terhubung) · <em>Klik untuk Mode Fokus</em>
                </span>
              ) : (
                <span>
                  <strong>Arahkan kursor</strong> untuk pratinjau jalur · <strong>Klik node</strong> untuk Mode Fokus · <strong>Seret</strong> untuk menggeser kanvas
                </span>
              )}
            </div>
          )}

          {/* Floating Viewport Zoom & Reset Controls */}
          {isSvgCanvasInteractive && (
            <div className="roadmap-viewport-controls" role="group" aria-label="Kontrol Zoom dan Reset Kanvas">
              <button
                type="button"
                className="roadmap-viewport-btn"
                onClick={() => handleZoom(0.15)}
                title={copy.graphZoomIn}
                aria-label="Perbesar kanvas"
              >
                +
              </button>
              <span className="roadmap-zoom-label" aria-live="polite">
                {Math.round(zoomLevel * 100)}%
              </span>
              <button
                type="button"
                className="roadmap-viewport-btn"
                onClick={() => handleZoom(-0.15)}
                title={copy.graphZoomOut}
                aria-label="Perkecil kanvas"
              >
                −
              </button>
              <button
                type="button"
                className="roadmap-viewport-btn"
                onClick={handleResetCanvasTransform}
                title={copy.graphReset}
                aria-label="Reset posisi dan zoom kanvas"
              >
                Reset
              </button>
            </div>
          )}

          {/* CASE A: Focus Mode -> Structured Learning Path (Horizontal 4-Stage Pipeline) */}
          {isFocusMode && focusViewMode === 'staged' && selectedChapter ? (
            <div className="roadmap-focus-staged-view">
              <div className="staged-view-intro">
                <div className="staged-view-intro-title">
                  Alur Pembelajaran Berjenjang — Chapter {String(selectedChapter.id).padStart(2, '0')}
                </div>
                <p className="staged-view-intro-desc">
                  {scope === 'main'
                    ? 'Menampilkan Jalur Utama (prasyarat langsung dan kelanjutan terdekat) untuk penguasaan materi terarah.'
                    : 'Menampilkan Semua Ketergantungan Transitif lengkap dari fondasi awal hingga proyek terapan.'}
                </p>
              </div>

              <div className="staged-path-container">
                {stages.map((stage, idx) => {
                  const isFocal = stage.stage === 3;
                  return (
                    <React.Fragment key={stage.stage}>
                      {idx > 0 && (
                        <div className="staged-connector-wrapper" aria-hidden="true">
                          →
                        </div>
                      )}

                      {isFocal ? (
                        <article className="staged-column stage-3-destination" aria-label="Chapter Terpilih">
                          <div className="staged-column-header">
                            <div className="staged-header-badge hero-badge">3</div>
                            <div className="staged-header-text">
                              <h4>Chapter Terpilih</h4>
                              <span className="staged-header-sub">
                                Level {selectedChapter.levelId} · {selectedChapter.levelTitle}
                              </span>
                            </div>
                          </div>

                          <div className="staged-card-top">
                            <span className="staged-card-code">
                              CHAPTER {String(selectedChapter.id).padStart(2, '0')}
                            </span>
                            <span className="status-pill">Tersedia</span>
                          </div>

                          <h3 className="destination-hero-title">{selectedChapter.title}</h3>
                          <p className="destination-hero-desc">{selectedChapter.description}</p>

                          <div className="destination-actions">
                            <a className="button primary" href={`#chapter/${selectedChapter.id}/read`}>
                              {copy.actionRead} →
                            </a>
                            <a className="button subtle" href={`#chapter/${selectedChapter.id}/slides`}>
                              {copy.actionSlides}
                            </a>
                            <a className="button subtle" href={`#chapter/${selectedChapter.id}/practice`}>
                              {copy.actionPractice}
                            </a>
                            {selectedCanonicalChapter && (
                              <a
                                className="button subtle"
                                href={chapterNotebookUrl(selectedCanonicalChapter, base)}
                                download
                              >
                                {copy.actionNotebook}
                              </a>
                            )}
                          </div>

                          {selectedChapter.highlights.length > 0 && (
                            <>
                              <div className="destination-section-title">Sorotan Materi</div>
                              <ul className="destination-list">
                                {selectedChapter.highlights.slice(0, 4).map((h, i) => (
                                  <li key={i}>{h}</li>
                                ))}
                              </ul>
                            </>
                          )}

                          {selectedChapter.relatedTrackIds.length > 0 && (
                            <>
                              <div className="destination-section-title">Jalur Spesialisasi Terkait</div>
                              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                                {selectedChapter.relatedTrackIds.map(tid => {
                                  const t = tracks.find(tr => tr.id === tid);
                                  const code = (t as { code?: string })?.code || '';
                                  return (
                                    <a key={tid} href={`#track/${tid}`} className="roadmap-topic-chip">
                                      Track {code} · {t?.title}
                                    </a>
                                  );
                                })}
                              </div>
                            </>
                          )}
                        </article>
                      ) : (
                        <div className="staged-column">
                          <div className="staged-column-header">
                            <div className="staged-header-badge">{stage.stage}</div>
                            <div className="staged-header-text">
                              <h4>{stage.title.replace(/^Tahap \d+ · /, '')}</h4>
                              <span className="staged-header-sub">{stage.chapters.length} Chapter</span>
                            </div>
                          </div>

                          <div className="staged-cards-list">
                            {stage.chapters.map(ch => (
                              <div
                                key={ch.id}
                                className="staged-node-card"
                                role="button"
                                tabIndex={0}
                                onClick={() => selectChapter(ch.id)}
                                onKeyDown={e => {
                                  if (e.key === 'Enter' || e.key === ' ') {
                                    e.preventDefault();
                                    selectChapter(ch.id);
                                  }
                                }}
                              >
                                <div className="staged-card-top">
                                  <span className="staged-card-code">
                                    CH {String(ch.id).padStart(2, '0')} · L{ch.levelId}
                                  </span>
                                  <span
                                    className={`staged-card-badge ${
                                      stage.stage === 4 ? 'next' : 'required'
                                    }`}
                                  >
                                    {stage.stage === 4 ? 'Lanjutan' : 'Prasyarat'}
                                  </span>
                                </div>
                                <h5 className="staged-card-title">{ch.title}</h5>
                                <p className="staged-card-desc">{ch.description}</p>
                                <div className="staged-card-footer">
                                  <a
                                    href={`#chapter/${ch.id}/read`}
                                    className="staged-card-link"
                                    onClick={e => e.stopPropagation()}
                                  >
                                    Buka Modul →
                                  </a>
                                  <span style={{ color: 'var(--muted)' }}>Klik untuk fokus</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </React.Fragment>
                  );
                })}
              </div>
            </div>
          ) : isFocusMode && focusViewMode === 'graph' && focusSubgraph && selectedChapter ? (
            /* CASE B: Focus Mode -> Detailed Compact SVG DAG */
            <svg
              className="roadmap-svg roadmap-focus-svg"
              viewBox={`0 0 ${focusSubgraph.layout.width} ${focusSubgraph.layout.height}`}
              style={{
                transform: `translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})`,
                transformOrigin: '50% 50%',
                transition: isDragging ? 'none' : 'transform 0.12s ease-out',
              }}
            >
              <defs>
                <marker
                  id="arrow-focus"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="7"
                  markerHeight="7"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--primary)" />
                </marker>
              </defs>

              {/* Layer Stage Columns */}
              <g className="roadmap-focus-stages">
                {focusSubgraph.layout.layers.map(layer => {
                  const layerPositions = layer.nodeIds
                    .map(nid => focusSubgraph.layout.positions.get(nid))
                    .filter((p): p is NonNullable<typeof p> => Boolean(p));
                  if (layerPositions.length === 0) return null;
                  const minX = Math.min(...layerPositions.map(p => p.x));
                  const maxX = Math.max(...layerPositions.map(p => p.x + p.width));
                  const colW = maxX - minX;
                  return (
                    <g key={layer.layerIndex}>
                      <rect
                        x={minX - 12}
                        y={68}
                        width={colW + 24}
                        height={focusSubgraph.layout.height - 88}
                        rx="10"
                        className="roadmap-focus-col-rect"
                      />
                      <text
                        x={minX + colW / 2}
                        y={56}
                        textAnchor="middle"
                        className="roadmap-focus-col-label"
                      >
                        {layer.label.toUpperCase()} ({layer.nodeIds.length})
                      </text>
                    </g>
                  );
                })}
              </g>

              {/* Obstacle-Aware Edges Layer (rendered strictly before nodes) */}
              <g className="roadmap-edges-layer">
                {focusSubgraph.activeEdges.map((edge, idx) => {
                  const srcPos = focusSubgraph.layout.positions.get(edge.source);
                  const tgtPos = focusSubgraph.layout.positions.get(edge.target);
                  if (!srcPos || !tgtPos) return null;
                  const routing = computeFocusEdgePath(
                    srcPos,
                    tgtPos,
                    focusSubgraph.layout.positions,
                    focusSubgraph.layout.height,
                    idx
                  );
                  return (
                    <path
                      key={`${edge.source}-${edge.target}`}
                      d={routing.d}
                      className="roadmap-edge active"
                      markerEnd="url(#arrow-focus)"
                    />
                  );
                })}
              </g>

              {/* Compact Focus Nodes Layer (rendered after edges with opaque background) */}
              <g className="roadmap-nodes-layer">
                {focusSubgraph.activeIds.map(id => {
                  const node = roadmapNodes.find(n => n.id === id);
                  const p = focusSubgraph.layout.positions.get(id);
                  if (!node || !p) return null;

                  const isTarget = id === selectedChapterId;
                  const isUp = focusSubgraph.upstreamIds.has(id);
                  const isDown = focusSubgraph.downstreamIds.has(id);
                  const [line1, line2] = wrapTitleLines(node.title, 24);

                  let cls = 'roadmap-svg-node';
                  if (isTarget) cls += ' target-node';
                  else if (isUp) cls += ' upstream';
                  else if (isDown) cls += ' downstream';

                  return (
                    <g
                      key={id}
                      className={cls}
                      transform={`translate(${p.x}, ${p.y})`}
                      onClick={() => selectChapter(id)}
                      tabIndex={0}
                      role="button"
                      aria-label={`CH ${String(id).padStart(2, '0')}: ${node.title}`}
                      onKeyDown={e => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          selectChapter(id);
                        }
                      }}
                    >
                      <rect width={p.width} height={p.height} rx="8" className="roadmap-node-bg-rect" />
                      <rect width={p.width} height={p.height} rx="8" className="roadmap-node-rect" />
                      <text x="12" y="20" className="roadmap-node-code">
                        CH {String(id).padStart(2, '0')} · L{node.levelId}
                      </text>
                      <text x="12" y="38" className="roadmap-node-title">
                        {line1}
                      </text>
                      {line2 && (
                        <text x="12" y="53" className="roadmap-node-title">
                          {line2}
                        </text>
                      )}
                      <text x="12" y="66" className="roadmap-node-meta">
                        {isTarget ? '★ Target Terpilih' : isUp ? '↑ Prasyarat' : '↓ Lanjutan'}
                      </text>
                    </g>
                  );
                })}
              </g>
            </svg>
          ) : (
            /* CASE C: Main Overview SVG DAG (40 Nodes across 4 Level Zones) */
            <svg
              className="roadmap-svg"
              viewBox={`0 0 ${overviewLayout.width} ${overviewLayout.height}`}
              style={{
                transform: `translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})`,
                transformOrigin: '50% 50%',
                transition: isDragging ? 'none' : 'transform 0.12s ease-out',
              }}
            >
              <defs>
                <marker
                  id="arrow-default"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5.5"
                  markerHeight="5.5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--line-strong)" />
                </marker>
                <marker
                  id="arrow-active"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--primary)" />
                </marker>
              </defs>

              {/* Layer 1: 4 Level Background Zones */}
              <g className="roadmap-tier-zones">
                {overviewLayout.zones.map(z => (
                  <g key={z.levelId}>
                    <rect
                      x={z.x}
                      y={z.y}
                      width={z.width}
                      height={z.height}
                      rx="10"
                      className="roadmap-zone-rect"
                    />
                    <text x={z.x + 18} y={z.labelY} className="roadmap-zone-label">
                      {z.label}
                    </text>
                  </g>
                ))}
              </g>

              {/* Layer 2: Edges strictly behind nodes */}
              <g className="roadmap-edges-layer">
                {overviewInactiveEdges.map((edge, idx) => {
                  const srcPos = overviewLayout.positions.get(edge.source);
                  const tgtPos = overviewLayout.positions.get(edge.target);
                  if (!srcPos || !tgtPos) return null;
                  const d = computeOverviewEdgePath(srcPos, tgtPos, idx);
                  return (
                    <path
                      key={`in-${edge.source}-${edge.target}-${idx}`}
                      d={d}
                      className={`roadmap-edge ${isHoverPreview || hasActiveFilter ? 'dimmed' : ''}`}
                      markerEnd="url(#arrow-default)"
                    />
                  );
                })}

                {overviewActiveEdges.map((edge, idx) => {
                  const srcPos = overviewLayout.positions.get(edge.source);
                  const tgtPos = overviewLayout.positions.get(edge.target);
                  if (!srcPos || !tgtPos) return null;
                  const d = computeOverviewEdgePath(srcPos, tgtPos, idx);
                  return (
                    <path
                      key={`act-${edge.source}-${edge.target}-${idx}`}
                      d={d}
                      className="roadmap-edge active"
                      markerEnd="url(#arrow-active)"
                    />
                  );
                })}
              </g>

              {/* Layer 3: 40 Opaque Node Cards */}
              <g className="roadmap-nodes-layer">
                {roadmapNodes.map(node => {
                  const p = overviewLayout.positions.get(node.id);
                  if (!p) return null;

                  const isHovered = hoverState?.hoveredId === node.id;
                  const isUp = hoverState?.upstreamIds.has(node.id);
                  const isDown = hoverState?.downstreamIds.has(node.id);
                  const isMatch = filteredNodeIdSet.has(node.id);
                  const isDimmed =
                    (isHoverPreview && !hoverState?.activeNodeIds.has(node.id)) ||
                    (!isHoverPreview && hasActiveFilter && !isMatch);

                  let cls = 'roadmap-svg-node';
                  if (isHovered) cls += ' hovered';
                  if (isUp) cls += ' upstream';
                  if (isDown) cls += ' downstream';
                  if (isDimmed) cls += ' dimmed';

                  const [line1, line2] = wrapTitleLines(node.title, 15);

                  return (
                    <g
                      key={node.id}
                      className={cls}
                      data-chapter-id={node.id}
                      transform={`translate(${p.x}, ${p.y})`}
                      onClick={() => {
                        if (!didDragRef.current) selectChapter(node.id);
                      }}
                      onMouseEnter={() => setHoveredChapterId(node.id)}
                      onMouseLeave={() => setHoveredChapterId(null)}
                      onFocus={() => setHoveredChapterId(node.id)}
                      onBlur={() => setHoveredChapterId(null)}
                      tabIndex={0}
                      role="button"
                      aria-label={`CH ${String(node.id).padStart(2, '0')}: ${node.title}. Level ${node.levelId}. Klik untuk membuka Mode Fokus.`}
                      onKeyDown={e => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          selectChapter(node.id);
                        }
                      }}
                    >
                      {/* Opaque base rectangle prevents edge bleed-through */}
                      <rect width={p.width} height={p.height} rx="8" className="roadmap-node-bg-rect" />
                      <rect width={p.width} height={p.height} rx="8" className="roadmap-node-rect" />

                      <text x="10" y="19" className="roadmap-node-code">
                        CH {String(node.id).padStart(2, '0')}
                      </text>
                      <text x={p.width - 10} y="19" textAnchor="end" className="roadmap-node-level-tag">
                        L{node.levelId}
                      </text>

                      <text x="10" y="36" className="roadmap-node-title">
                        {line1}
                      </text>
                      {line2 && (
                        <text x="10" y="50" className="roadmap-node-title">
                          {line2}
                        </text>
                      )}

                      <text x="10" y="68" className="roadmap-node-meta">
                        {isUp
                          ? '↑ Prasyarat'
                          : isDown
                          ? '↓ Lanjutan'
                          : node.prerequisiteIds.length > 0
                          ? `${node.prerequisiteIds.length} Prasyarat`
                          : 'Fondasi'}
                      </text>
                    </g>
                  );
                })}
              </g>
            </svg>
          )}
        </div>
      )}
    </div>
  );
}
export default RoadmapPage;
