import {
  roadmapNodes,
  roadmapEdges,
  getStagesForChapter,
  getUpstreamPrerequisites,
  getDownstreamNextSteps,
} from './data';
import {
  computeOverviewLayout,
  computeOverviewEdgePath,
  computeCompactLayout,
  computeFocusEdgePath,
} from './layout';
import type { PathDirection, PathScope, RoadmapEdge, RoadmapNode } from './types';
import { levels, tracks } from '../content';

export type ExportTheme = 'light' | 'dark';
export type ExportFormat = 'svg' | 'png';

export type ExportTarget =
  | { kind: 'full' }
  | { kind: 'level'; levelId: number }
  | { kind: 'track'; trackId: string }
  | { kind: 'learning-path'; chapterId: number; scope: PathScope; direction: PathDirection }
  | { kind: 'detailed-graph'; chapterId: number; scope: PathScope; direction: PathDirection };

export interface ExportSvgResult {
  svg: string;
  width: number;
  height: number;
  filenameBase: string;
  title: string;
  subtitle: string;
}

interface Palette {
  bg: string;
  headerBg: string;
  zoneBg: string;
  zoneBorder: string;
  cardBg: string;
  cardBorder: string;
  cardMutedBg: string;
  cardMutedBorder: string;
  ink: string;
  inkSecondary: string;
  inkMuted: string;
  primary: string;
  primarySoft: string;
  primaryBorder: string;
  upstream: string;
  upstreamSoft: string;
  downstream: string;
  downstreamSoft: string;
  edgeDefault: string;
  edgeDim: string;
}

const PALETTES: Record<ExportTheme, Palette> = {
  light: {
    bg: '#ffffff',
    headerBg: '#f8fafc',
    zoneBg: '#f8fafc',
    zoneBorder: '#cbd5e1',
    cardBg: '#ffffff',
    cardBorder: '#94a3b8',
    cardMutedBg: '#f1f5f9',
    cardMutedBorder: '#cbd5e1',
    ink: '#0f172a',
    inkSecondary: '#334155',
    inkMuted: '#64748b',
    primary: '#1d4ed8',
    primarySoft: '#eff6ff',
    primaryBorder: '#2563eb',
    upstream: '#0369a1',
    upstreamSoft: '#f0f9ff',
    downstream: '#0f766e',
    downstreamSoft: '#f0fdfa',
    edgeDefault: '#94a3b8',
    edgeDim: '#e2e8f0',
  },
  dark: {
    bg: '#0b1120',
    headerBg: '#111827',
    zoneBg: '#111827',
    zoneBorder: '#334155',
    cardBg: '#1e293b',
    cardBorder: '#475569',
    cardMutedBg: '#0f172a',
    cardMutedBorder: '#1e293b',
    ink: '#f8fafc',
    inkSecondary: '#cbd5e1',
    inkMuted: '#94a3b8',
    primary: '#60a5fa',
    primarySoft: '#172554',
    primaryBorder: '#3b82f6',
    upstream: '#38bdf8',
    upstreamSoft: '#0c4a6e',
    downstream: '#34d399',
    downstreamSoft: '#064e3b',
    edgeDefault: '#64748b',
    edgeDim: '#1e293b',
  },
};

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function wrapLines(text: string, maxChars: number, maxLines = 2): string[] {
  const words = text.trim().split(/\s+/);
  const lines: string[] = [];
  let current = '';

  for (const w of words) {
    const candidate = current ? `${current} ${w}` : w;
    if (candidate.length <= maxChars) {
      current = candidate;
    } else {
      if (current) lines.push(current);
      current = w;
      if (lines.length === maxLines - 1) break;
    }
  }
  if (current && lines.length < maxLines) {
    const remainingIdx = words.join(' ').indexOf(current);
    const tail = remainingIdx >= 0 ? words.join(' ').slice(remainingIdx) : current;
    if (lines.length === maxLines - 1 && tail.length > maxChars) {
      lines.push(`${tail.slice(0, Math.max(1, maxChars - 1))}…`);
    } else {
      lines.push(current.length > maxChars ? `${current.slice(0, maxChars - 1)}…` : current);
    }
  }
  return lines.length > 0 ? lines : [text.slice(0, maxChars)];
}

function slugify(input: string): string {
  return input
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export function getExportFilename(
  target: ExportTarget,
  theme: ExportTheme,
  format: ExportFormat
): string {
  const base = buildFilenameBase(target);
  return `${base}-${theme}.${format}`;
}

function buildFilenameBase(target: ExportTarget): string {
  switch (target.kind) {
    case 'full':
      return 'ai-roadmap-full-40ch';
    case 'level':
      return `ai-roadmap-level-${target.levelId}`;
    case 'track': {
      const tr = tracks.find(t => t.id === target.trackId);
      const code = (tr as { code?: string } | undefined)?.code?.toLowerCase() || '';
      const suffix = code ? `${code}-${slugify(target.trackId)}` : slugify(target.trackId);
      return `ai-roadmap-track-${suffix}`;
    }
    case 'learning-path':
      return `ai-roadmap-ch${String(target.chapterId).padStart(2, '0')}-learning-path`;
    case 'detailed-graph':
      return `ai-roadmap-ch${String(target.chapterId).padStart(2, '0')}-detailed-graph`;
  }
}

function wrapSvgDocument(
  width: number,
  height: number,
  theme: ExportTheme,
  title: string,
  subtitle: string,
  bodySvg: string
): string {
  const p = PALETTES[theme];
  const headerH = 74;
  const footerH = 34;
  const totalH = headerH + height + footerH;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${totalH}" viewBox="0 0 ${width} ${totalH}" role="img" aria-label="${escapeXml(title)}">
  <style>
    .exp-sans { font-family: 'Google Sans Flex', 'Segoe UI', system-ui, -apple-system, Arial, sans-serif; }
    .exp-mono { font-family: 'Google Sans Code', 'Cascadia Code', Consolas, 'Courier New', monospace; }
  </style>
  <rect x="0" y="0" width="${width}" height="${totalH}" fill="${p.bg}" />
  <rect x="0" y="0" width="${width}" height="${headerH}" fill="${p.headerBg}" />
  <line x1="0" y1="${headerH}" x2="${width}" y2="${headerH}" stroke="${p.zoneBorder}" stroke-width="1" />
  <text x="24" y="24" class="exp-mono" font-size="11" font-weight="700" letter-spacing="1" fill="${p.primary}">ARTIFICIAL INTELLIGENCE LEARNING HUB · PETA PEMBELAJARAN</text>
  <text x="24" y="47" class="exp-sans" font-size="20" font-weight="800" fill="${p.ink}">${escapeXml(title)}</text>
  <text x="24" y="64" class="exp-sans" font-size="12" fill="${p.inkSecondary}">${escapeXml(subtitle)}</text>

  <g transform="translate(0, ${headerH})">
    ${bodySvg}
  </g>

  <line x1="0" y1="${headerH + height}" x2="${width}" y2="${headerH + height}" stroke="${p.zoneBorder}" stroke-width="1" />
  <text x="24" y="${headerH + height + 21}" class="exp-mono" font-size="10.5" fill="${p.inkMuted}">40 Chapters · 4 Levels · 5 Specialization Tracks · 66 DAG Prerequisite Relations</text>
  <text x="${width - 24}" y="${headerH + height + 21}" text-anchor="end" class="exp-mono" font-size="10.5" fill="${p.inkMuted}">Theme: ${theme.toUpperCase()} · Academic Navigation Export</text>
</svg>`;
}

function renderOverviewSvgBody(
  p: Palette,
  highlightIds: Set<number> | null,
  levelFilterId: number | null
): { body: string; width: number; height: number } {
  const layout = computeOverviewLayout(roadmapNodes);
  const zones = levelFilterId
    ? layout.zones.filter(z => z.levelId === levelFilterId)
    : layout.zones;

  const yOffset = levelFilterId && zones[0] ? zones[0].y - 24 : 0;
  const outHeight = levelFilterId && zones[0] ? zones[0].height + 48 : layout.height;
  const visibleNodes = levelFilterId
    ? roadmapNodes.filter(n => n.levelId === levelFilterId)
    : roadmapNodes;
  const visibleIdSet = new Set(visibleNodes.map(n => n.id));

  const visibleEdges = roadmapEdges.filter(
    e => visibleIdSet.has(e.source) && visibleIdSet.has(e.target)
  );

  const defs = `
    <defs>
      <marker id="exp-arrow-default" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${p.edgeDefault}" />
      </marker>
      <marker id="exp-arrow-dim" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${p.edgeDim}" />
      </marker>
      <marker id="exp-arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${p.primary}" />
      </marker>
    </defs>`;

  const zonesSvg = zones
    .map(
      z => `
      <g>
        <rect x="${z.x}" y="${z.y - yOffset}" width="${z.width}" height="${z.height}" rx="10" fill="${p.zoneBg}" stroke="${p.zoneBorder}" stroke-width="1" />
        <text x="${z.x + 18}" y="${z.labelY - yOffset}" class="exp-mono" font-size="11.5" font-weight="700" letter-spacing="0.6" fill="${p.inkSecondary}">${escapeXml(z.label)}</text>
      </g>`
    )
    .join('\n');

  const edgesSvg = visibleEdges
    .map((edge, idx) => {
      const src = layout.positions.get(edge.source);
      const tgt = layout.positions.get(edge.target);
      if (!src || !tgt) return '';
      const srcAdj = { ...src, y: src.y - yOffset };
      const tgtAdj = { ...tgt, y: tgt.y - yOffset };
      const d = computeOverviewEdgePath(srcAdj, tgtAdj, idx);
      const isHighlighted =
        highlightIds !== null && highlightIds.has(edge.source) && highlightIds.has(edge.target);
      const isDimmed = highlightIds !== null && !isHighlighted;
      const stroke = isHighlighted ? p.primary : isDimmed ? p.edgeDim : p.edgeDefault;
      const strokeWidth = isHighlighted ? 2.1 : 1.3;
      const marker = isHighlighted
        ? 'url(#exp-arrow-active)'
        : isDimmed
          ? 'url(#exp-arrow-dim)'
          : 'url(#exp-arrow-default)';
      const dash = edge.relation === 'recommended-prerequisite' && !isHighlighted ? '4 3' : '';
      return `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${strokeWidth}"${dash ? ` stroke-dasharray="${dash}"` : ''} marker-end="${marker}" />`;
    })
    .join('\n');

  const nodesSvg = visibleNodes
    .map(node => {
      const pos = layout.positions.get(node.id);
      if (!pos) return '';
      const x = pos.x;
      const y = pos.y - yOffset;
      const isHighlighted = highlightIds !== null && highlightIds.has(node.id);
      const isDimmed = highlightIds !== null && !isHighlighted;
      const fill = isHighlighted ? p.primarySoft : isDimmed ? p.cardMutedBg : p.cardBg;
      const stroke = isHighlighted ? p.primaryBorder : isDimmed ? p.cardMutedBorder : p.cardBorder;
      const strokeW = isHighlighted ? 2 : 1.2;
      const opacity = isDimmed ? 0.45 : 1;
      const [line1, line2] = wrapLines(node.title, 16, 2);
      const trackBadge =
        node.relatedTrackIds.length > 0
          ? node.relatedTrackIds
              .map(tid => (tracks.find(t => t.id === tid) as { code?: string } | undefined)?.code || '')
              .filter(Boolean)
              .join('/')
          : '';

      return `
      <g transform="translate(${x}, ${y})" opacity="${opacity}">
        <rect width="${pos.width}" height="${pos.height}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${strokeW}" />
        <text x="10" y="18" class="exp-mono" font-size="10" font-weight="700" fill="${isHighlighted ? p.primary : p.inkMuted}">CH ${String(node.id).padStart(2, '0')}</text>
        ${trackBadge ? `<text x="${pos.width - 10}" y="18" text-anchor="end" class="exp-mono" font-size="9.5" font-weight="700" fill="${p.primary}">T:${escapeXml(trackBadge)}</text>` : ''}
        <text x="10" y="37" class="exp-sans" font-size="11.5" font-weight="700" fill="${p.ink}">${escapeXml(line1)}</text>
        ${line2 ? `<text x="10" y="52" class="exp-sans" font-size="11.5" font-weight="700" fill="${p.ink}">${escapeXml(line2)}</text>` : ''}
        <text x="10" y="68" class="exp-mono" font-size="9" fill="${p.inkMuted}">L${node.levelId} · ${node.prerequisiteIds.length} prasyarat</text>
      </g>`;
    })
    .join('\n');

  return {
    body: `${defs}\n${zonesSvg}\n${edgesSvg}\n${nodesSvg}`,
    width: layout.width,
    height: outHeight,
  };
}

function getFocusSubgraph(chapterId: number, scope: PathScope, direction: PathDirection) {
  const up =
    direction === 'next' ? { nodeIds: new Set<number>() } : getUpstreamPrerequisites(chapterId, scope);
  const down =
    direction === 'prereq' ? { nodeIds: new Set<number>() } : getDownstreamNextSteps(chapterId, scope);

  const upstreamIds = up.nodeIds;
  const downstreamIds = down.nodeIds;

  const activeSet = new Set<number>([chapterId, ...upstreamIds, ...downstreamIds]);
  const activeIds = Array.from(activeSet).sort((a, b) => a - b);
  const activeEdges: RoadmapEdge[] = roadmapEdges.filter(
    e => activeSet.has(e.source) && activeSet.has(e.target)
  );
  const layout = computeCompactLayout(activeIds, activeEdges, chapterId, roadmapNodes);
  return { activeIds, upstreamIds, downstreamIds, activeEdges, layout };
}

function renderDetailedGraphSvgBody(
  p: Palette,
  chapterId: number,
  scope: PathScope,
  direction: PathDirection
): { body: string; width: number; height: number } {
  const sub = getFocusSubgraph(chapterId, scope, direction);
  const { layout } = sub;

  const defs = `
    <defs>
      <marker id="exp-arrow-focus" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="${p.primary}" />
      </marker>
    </defs>`;

  const zonesSvg = layout.layers
    .map(layer => {
      const xs = layer.nodeIds.map(id => layout.positions.get(id)?.x ?? 0);
      const minX = Math.min(...xs) - 16;
      const colW = 216;
      return `
      <g>
        <rect x="${minX}" y="30" width="${colW}" height="${layout.height - 54}" rx="10" fill="${p.zoneBg}" stroke="${p.zoneBorder}" stroke-width="1" />
        <text x="${minX + colW / 2}" y="54" text-anchor="middle" class="exp-mono" font-size="11" font-weight="700" fill="${p.inkSecondary}">${escapeXml(layer.label.toUpperCase())} (${layer.nodeIds.length})</text>
      </g>`;
    })
    .join('\n');

  const edgesSvg = sub.activeEdges
    .map((edge, idx) => {
      const srcPos = layout.positions.get(edge.source);
      const tgtPos = layout.positions.get(edge.target);
      if (!srcPos || !tgtPos) return '';
      const routing = computeFocusEdgePath(srcPos, tgtPos, layout.positions, layout.height, idx);
      return `<path d="${routing.d}" fill="none" stroke="${p.primary}" stroke-width="2" marker-end="url(#exp-arrow-focus)" />`;
    })
    .join('\n');

  const nodesSvg = sub.activeIds
    .map(id => {
      const node = roadmapNodes.find(n => n.id === id);
      const pos = layout.positions.get(id);
      if (!node || !pos) return '';
      const isTarget = id === chapterId;
      const isUp = sub.upstreamIds.has(id);
      const fill = isTarget ? p.primarySoft : isUp ? p.upstreamSoft : p.downstreamSoft;
      const stroke = isTarget ? p.primaryBorder : isUp ? p.upstream : p.downstream;
      const badgeText = isTarget ? '★ Target Terpilih' : isUp ? '↑ Prasyarat' : '↓ Lanjutan';
      const [line1, line2] = wrapLines(node.title, 24, 2);

      return `
      <g transform="translate(${pos.x}, ${pos.y})">
        <rect width="${pos.width}" height="${pos.height}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isTarget ? 2.2 : 1.4}" />
        <text x="12" y="20" class="exp-mono" font-size="10.5" font-weight="700" fill="${stroke}">CH ${String(id).padStart(2, '0')} · L${node.levelId}</text>
        <text x="12" y="38" class="exp-sans" font-size="12" font-weight="700" fill="${p.ink}">${escapeXml(line1)}</text>
        ${line2 ? `<text x="12" y="53" class="exp-sans" font-size="12" font-weight="700" fill="${p.ink}">${escapeXml(line2)}</text>` : ''}
        <text x="12" y="67" class="exp-mono" font-size="9.5" font-weight="600" fill="${p.inkSecondary}">${escapeXml(badgeText)}</text>
      </g>`;
    })
    .join('\n');

  return {
    body: `${defs}\n${zonesSvg}\n${edgesSvg}\n${nodesSvg}`,
    width: layout.width,
    height: layout.height,
  };
}

function renderLearningPathSvgBody(
  p: Palette,
  chapterId: number,
  scope: PathScope,
  direction: PathDirection
): { body: string; width: number; height: number } {
  const stages = getStagesForChapter(chapterId, scope).filter(s => {
    if (direction === 'prereq' && s.stage === 4) return false;
    if (direction === 'next' && (s.stage === 1 || s.stage === 2)) return false;
    return true;
  });
  const targetNode = roadmapNodes.find(n => n.id === chapterId) || roadmapNodes[0];

  const colW = 264;
  const heroW = 324;
  const gap = 44;
  const marginX = 24;
  const marginY = 24;
  const cardH = 68;
  const cardGap = 10;
  const colHeaderH = 54;

  const colWidths = stages.map(s => (s.stage === 3 ? heroW : colW));
  const totalWidth =
    marginX * 2 +
    colWidths.reduce((acc, w) => acc + w, 0) +
    Math.max(0, stages.length - 1) * gap;

  const maxCards = Math.max(
    1,
    ...stages.map(s => (s.stage === 3 ? 3 : Math.max(1, s.chapters.length)))
  );
  const colHeight = colHeaderH + maxCards * (cardH + cardGap) + 22;
  const totalHeight = marginY * 2 + colHeight;

  let cursorX = marginX;
  const parts: string[] = [];

  stages.forEach((stage, idx) => {
    const w = colWidths[idx];
    const isFocal = stage.stage === 3;
    const colFill = isFocal ? p.primarySoft : p.zoneBg;
    const colStroke = isFocal ? p.primaryBorder : p.zoneBorder;

    if (idx > 0) {
      const arrowX1 = cursorX - gap + 8;
      const arrowX2 = cursorX - 8;
      const arrowY = marginY + colHeight / 2;
      parts.push(`
        <g>
          <line x1="${arrowX1}" y1="${arrowY}" x2="${arrowX2 - 6}" y2="${arrowY}" stroke="${p.primary}" stroke-width="2.2" />
          <polygon points="${arrowX2 - 8},${arrowY - 5} ${arrowX2},${arrowY} ${arrowX2 - 8},${arrowY + 5}" fill="${p.primary}" />
        </g>`);
    }

    const maxTitleChars = isFocal ? 34 : 26;
    const maxSubChars = isFocal ? 44 : 33;
    const stageTitle = stage.title.length > maxTitleChars ? `${stage.title.slice(0, maxTitleChars - 1)}…` : stage.title;
    const stageSub = stage.subtitle.length > maxSubChars ? `${stage.subtitle.slice(0, maxSubChars - 1)}…` : stage.subtitle;

    parts.push(`
      <rect x="${cursorX}" y="${marginY}" width="${w}" height="${colHeight}" rx="12" fill="${colFill}" stroke="${colStroke}" stroke-width="${isFocal ? 2 : 1.2}" />
      <circle cx="${cursorX + 24}" cy="${marginY + 26}" r="12" fill="${isFocal ? p.primary : p.cardBg}" stroke="${colStroke}" stroke-width="1.2" />
      <text x="${cursorX + 24}" y="${marginY + 30}" text-anchor="middle" class="exp-mono" font-size="11" font-weight="700" fill="${isFocal ? '#ffffff' : p.ink}">${stage.stage}</text>
      <text x="${cursorX + 44}" y="${marginY + 23}" class="exp-sans" font-size="12.5" font-weight="700" fill="${p.ink}">${escapeXml(stageTitle)}</text>
      <text x="${cursorX + 44}" y="${marginY + 38}" class="exp-sans" font-size="10" fill="${p.inkSecondary}">${escapeXml(stageSub)}</text>
    `);

    if (isFocal) {
      const [h1, h2] = wrapLines(targetNode.title, 30, 2);
      const descLines = wrapLines(targetNode.description, 38, 3);
      parts.push(`
        <rect x="${cursorX + 14}" y="${marginY + colHeaderH}" width="${w - 28}" height="${colHeight - colHeaderH - 16}" rx="10" fill="${p.cardBg}" stroke="${p.primaryBorder}" stroke-width="1.5" />
        <text x="${cursorX + 28}" y="${marginY + colHeaderH + 24}" class="exp-mono" font-size="11" font-weight="700" fill="${p.primary}">CHAPTER ${String(targetNode.id).padStart(2, '0')} · LEVEL ${targetNode.levelId}</text>
        <text x="${cursorX + 28}" y="${marginY + colHeaderH + 46}" class="exp-sans" font-size="15" font-weight="800" fill="${p.ink}">${escapeXml(h1)}</text>
        ${h2 ? `<text x="${cursorX + 28}" y="${marginY + colHeaderH + 64}" class="exp-sans" font-size="15" font-weight="800" fill="${p.ink}">${escapeXml(h2)}</text>` : ''}
        ${descLines
          .map(
            (dl, di) =>
              `<text x="${cursorX + 28}" y="${marginY + colHeaderH + 92 + di * 16}" class="exp-sans" font-size="11" fill="${p.inkSecondary}">${escapeXml(dl)}</text>`
          )
          .join('\n')}
        <text x="${cursorX + 28}" y="${marginY + colHeight - 30}" class="exp-mono" font-size="10" font-weight="600" fill="${p.downstream}">★ Modul · Slide · Praktik · Notebook</text>
      `);
    } else if (stage.chapters.length === 0) {
      parts.push(`
        <rect x="${cursorX + 14}" y="${marginY + colHeaderH}" width="${w - 28}" height="56" rx="8" fill="${p.cardBg}" stroke="${p.cardMutedBorder}" stroke-dasharray="4 3" />
        <text x="${cursorX + w / 2}" y="${marginY + colHeaderH + 32}" text-anchor="middle" class="exp-sans" font-size="11.5" fill="${p.inkMuted}">Tidak ada node pada tahap ini</text>
      `);
    } else {
      stage.chapters.forEach((n: RoadmapNode, nIdx: number) => {
        const cy = marginY + colHeaderH + nIdx * (cardH + cardGap);
        const [l1, l2] = wrapLines(n.title, 26, 2);
        parts.push(`
          <g transform="translate(${cursorX + 14}, ${cy})">
            <rect width="${w - 28}" height="${cardH}" rx="8" fill="${p.cardBg}" stroke="${p.cardBorder}" stroke-width="1.2" />
            <text x="12" y="19" class="exp-mono" font-size="10" font-weight="700" fill="${p.primary}">CH ${String(n.id).padStart(2, '0')} · L${n.levelId}</text>
            <text x="12" y="37" class="exp-sans" font-size="11.5" font-weight="700" fill="${p.ink}">${escapeXml(l1)}</text>
            ${l2 ? `<text x="12" y="52" class="exp-sans" font-size="11.5" font-weight="700" fill="${p.ink}">${escapeXml(l2)}</text>` : ''}
          </g>`);
      });
    }

    cursorX += w + gap;
  });

  return {
    body: parts.join('\n'),
    width: totalWidth,
    height: totalHeight,
  };
}

export function buildRoadmapExportSvg(
  target: ExportTarget,
  theme: ExportTheme = 'light'
): ExportSvgResult {
  const p = PALETTES[theme];
  const filenameBase = buildFilenameBase(target);

  if (target.kind === 'full') {
    const title = 'Peta Pembelajaran Lengkap — 40 Chapter & 4 Level';
    const subtitle = 'Seluruh struktur kurikulum AI Learning Hub beserta 66 relasi prasyarat dan jalur spesialisasi.';
    const { body, width, height } = renderOverviewSvgBody(p, null, null);
    return {
      svg: wrapSvgDocument(width, height, theme, title, subtitle, body),
      width,
      height: height + 108,
      filenameBase,
      title,
      subtitle,
    };
  }

  if (target.kind === 'level') {
    const lvl = levels.find(l => l.id === target.levelId);
    const title = `Peta Level ${target.levelId} — ${lvl?.title || `Level ${target.levelId}`}`;
    const subtitle = `Cakupan Chapter ${String((target.levelId - 1) * 10 + 1).padStart(2, '0')}–${String(target.levelId * 10).padStart(2, '0')} beserta relasi prasyarat internal level.`;
    const { body, width, height } = renderOverviewSvgBody(p, null, target.levelId);
    return {
      svg: wrapSvgDocument(width, height, theme, title, subtitle, body),
      width,
      height: height + 108,
      filenameBase,
      title,
      subtitle,
    };
  }

  if (target.kind === 'track') {
    const tr = tracks.find(t => t.id === target.trackId);
    const code = (tr as { code?: string } | undefined)?.code || '';
    const highlightIds = new Set(
      roadmapNodes.filter(n => n.relatedTrackIds.includes(target.trackId)).map(n => n.id)
    );
    const title = `Peta Jalur Spesialisasi — Track ${code}: ${tr?.title || target.trackId}`;
    const subtitle = `Menyoroti ${highlightIds.size} chapter terkait Track ${code} beserta jalur prasyarat lintas level.`;
    const { body, width, height } = renderOverviewSvgBody(p, highlightIds, null);
    return {
      svg: wrapSvgDocument(width, height, theme, title, subtitle, body),
      width,
      height: height + 108,
      filenameBase,
      title,
      subtitle,
    };
  }

  const chNode = roadmapNodes.find(n => n.id === target.chapterId) || roadmapNodes[0];
  const scopeLabel = target.scope === 'main' ? 'Jalur Utama' : 'Semua Ketergantungan';

  if (target.kind === 'learning-path') {
    const title = `Alur Pembelajaran Terpilih — CH ${String(chNode.id).padStart(2, '0')}: ${chNode.title}`;
    const subtitle = `Structured Learning Path (${scopeLabel} · Arah: ${target.direction}) menuju penguasaan chapter target.`;
    const { body, width, height } = renderLearningPathSvgBody(
      p,
      chNode.id,
      target.scope,
      target.direction
    );
    return {
      svg: wrapSvgDocument(width, height, theme, title, subtitle, body),
      width,
      height: height + 108,
      filenameBase,
      title,
      subtitle,
    };
  }

  const title = `Graf Detail Ketergantungan — CH ${String(chNode.id).padStart(2, '0')}: ${chNode.title}`;
  const subtitle = `Detailed Focus DAG (${scopeLabel} · Arah: ${target.direction}) dengan perutean kurva bebas tumpang tindih.`;
  const { body, width, height } = renderDetailedGraphSvgBody(
    p,
    chNode.id,
    target.scope,
    target.direction
  );
  return {
    svg: wrapSvgDocument(width, height, theme, title, subtitle, body),
    width,
    height: height + 108,
    filenameBase,
    title,
    subtitle,
  };
}

export async function svgToPngBlob(
  svgString: string,
  width: number,
  height: number,
  scale = 2
): Promise<Blob> {
  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Gagal merender SVG ke gambar PNG.'));
      image.src = url;
    });

    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context tidak tersedia.');
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0, width, height);

    const pngBlob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        blob => (blob ? resolve(blob) : reject(new Error('Gagal mengonversi kanvas ke PNG.'))),
        'image/png'
      );
    });
    return pngBlob;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
