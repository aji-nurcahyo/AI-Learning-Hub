import type { RoadmapEdge, RoadmapNode } from './types';

export interface OverviewNodePosition {
  id: number;
  x: number;
  y: number;
  width: number;
  height: number;
  levelId: number;
  colIdx: number;
}

export interface OverviewZone {
  levelId: number;
  x: number;
  y: number;
  width: number;
  height: number;
  labelY: number;
  label: string;
}

export interface OverviewLayoutResult {
  width: number;
  height: number;
  zones: OverviewZone[];
  positions: Map<number, OverviewNodePosition>;
}

const LEVEL_ZONE_LABELS: Record<number, string> = {
  1: 'LEVEL 1 · AI FOUNDATIONS (CH 01–10)',
  2: 'LEVEL 2 · MACHINE LEARNING (CH 11–20)',
  3: 'LEVEL 3 · DEEP LEARNING & GENERATIVE AI (CH 21–30)',
  4: 'LEVEL 4 · APPLIED & ADVANCED AI SYSTEMS (CH 31–40)',
};

export function computeOverviewLayout(nodes: RoadmapNode[]): OverviewLayoutResult {
  const width = 1400;
  const height = 880;
  const nodeW = 118;
  const nodeH = 78;
  const leftMargin = 38;
  const colSpacing = 134; // 118 + 16px clear vertical channel

  const zoneConfigs = [
    { levelId: 1, y: 28, height: 184, labelY: 50, nodeY: 72 },
    { levelId: 2, y: 234, height: 184, labelY: 256, nodeY: 278 },
    { levelId: 3, y: 440, height: 184, labelY: 462, nodeY: 484 },
    { levelId: 4, y: 646, height: 204, labelY: 668, nodeY: 690 },
  ];

  const zones: OverviewZone[] = zoneConfigs.map(z => ({
    levelId: z.levelId,
    x: 20,
    y: z.y,
    width: 1360,
    height: z.height,
    labelY: z.labelY,
    label: LEVEL_ZONE_LABELS[z.levelId] || `LEVEL ${z.levelId}`,
  }));

  const zoneYMap = new Map(zoneConfigs.map(z => [z.levelId, z.nodeY]));
  const positions = new Map<number, OverviewNodePosition>();

  for (const node of nodes) {
    const colIdx = (node.id - 1) % 10;
    const x = leftMargin + colIdx * colSpacing;
    const y = zoneYMap.get(node.levelId) ?? 72;
    positions.set(node.id, {
      id: node.id,
      x,
      y,
      width: nodeW,
      height: nodeH,
      levelId: node.levelId,
      colIdx,
    });
  }

  return { width, height, zones, positions };
}

/**
 * Computes obstacle-aware SVG edge path for the 40-node Overview DAG.
 * - Same-level adjacent: horizontal connector between right & left borders.
 * - Same-level skip: arcs cleanly in the clear corridor below the row.
 * - Adjacent-level: smooth cubic Bezier through the inter-band corridor.
 * - Long-distance cross-level (>=2 levels): routes through the 16px clear vertical channel between columns.
 */
export function computeOverviewEdgePath(
  srcPos: OverviewNodePosition,
  tgtPos: OverviewNodePosition,
  edgeIndex = 0
): string {
  // 1. Same-level adjacent
  if (srcPos.levelId === tgtPos.levelId && tgtPos.colIdx === srcPos.colIdx + 1) {
    const x1 = srcPos.x + srcPos.width;
    const y1 = srcPos.y + srcPos.height / 2;
    const x2 = tgtPos.x - 2;
    const y2 = tgtPos.y + tgtPos.height / 2;
    return `M ${x1} ${y1} L ${x2} ${y2}`;
  }

  // 2. Same-level skip (e.g. 1->3, 12->14, 36->40)
  if (srcPos.levelId === tgtPos.levelId) {
    const x1 = srcPos.x + srcPos.width / 2;
    const y1 = srcPos.y + srcPos.height;
    const x2 = tgtPos.x + tgtPos.width / 2;
    const y2 = tgtPos.y + tgtPos.height + 2;
    const drop = 24 + (edgeIndex % 4) * 7;
    const ctrlY = y1 + drop;
    return `M ${x1} ${y1} C ${x1} ${ctrlY}, ${x2} ${ctrlY}, ${x2} ${y2}`;
  }

  // 3. Adjacent-level (e.g. Level 1 -> Level 2)
  if (tgtPos.levelId === srcPos.levelId + 1) {
    const x1 = srcPos.x + srcPos.width / 2;
    const y1 = srcPos.y + srcPos.height;
    const x2 = tgtPos.x + tgtPos.width / 2;
    const y2 = tgtPos.y - 2;
    const midY = (y1 + y2) / 2;
    return `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
  }

  // 4. Long-distance cross-level (e.g. Level 1 -> Level 4, Level 2 -> Level 4)
  // Route through clear 16px vertical channel adjacent to target column
  const x1 = srcPos.x + srcPos.width / 2;
  const y1 = srcPos.y + srcPos.height;
  const x2 = tgtPos.x + tgtPos.width / 2;
  const y2 = tgtPos.y - 2;

  // Choose channel to the left of target (or right if colIdx === 0)
  const channelX = tgtPos.colIdx > 0 ? tgtPos.x - 8 : tgtPos.x + tgtPos.width + 8;
  const exitCorridorY = y1 + 22 + (edgeIndex % 3) * 6;
  const entryCorridorY = y2 - 22 - (edgeIndex % 3) * 6;

  return `M ${x1} ${y1} C ${x1} ${exitCorridorY}, ${channelX} ${exitCorridorY}, ${channelX} ${exitCorridorY + 14} L ${channelX} ${entryCorridorY - 14} C ${channelX} ${entryCorridorY}, ${x2} ${entryCorridorY}, ${x2} ${y2}`;
}

export interface CompactNodePosition {
  id: number;
  x: number;
  y: number;
  width: number;
  height: number;
  layerIndex: number;
  isTarget: boolean;
}

export interface CompactLayoutLayer {
  layerIndex: number;
  label: string;
  nodeIds: number[];
}

export interface CompactLayoutResult {
  positions: Map<number, CompactNodePosition>;
  width: number;
  height: number;
  layers: CompactLayoutLayer[];
}

/**
 * Computes a compact, collision-free topological DAG layout for Focus Mode (Diagram Graf).
 * Adapted from Multimedia & Computer Vision Learning Hub's computeCompactLayout.
 */
export function computeCompactLayout(
  nodeIds: number[],
  activeEdges: RoadmapEdge[],
  targetNodeId: number,
  allNodes: RoadmapNode[]
): CompactLayoutResult {
  const nodeMap = new Map(allNodes.map(n => [n.id, n]));
  const nodeSet = new Set(nodeIds);
  const relevantEdges = activeEdges.filter(e => nodeSet.has(e.source) && nodeSet.has(e.target));

  // 1. Topological longest-path layering
  const layerMap = new Map<number, number>();
  nodeIds.forEach(id => layerMap.set(id, 0));

  for (let iter = 0; iter < nodeIds.length; iter++) {
    let changed = false;
    for (const edge of relevantEdges) {
      const srcLayer = layerMap.get(edge.source) ?? 0;
      const tgtLayer = layerMap.get(edge.target) ?? 0;
      if (srcLayer + 1 > tgtLayer) {
        layerMap.set(edge.target, srcLayer + 1);
        changed = true;
      }
    }
    if (!changed) break;
  }

  // 2. Group nodes by layer
  const maxLayer = Math.max(0, ...Array.from(layerMap.values()));
  const layerGroups: number[][] = Array.from({ length: maxLayer + 1 }, () => []);
  nodeIds.forEach(id => {
    const l = layerMap.get(id) ?? 0;
    layerGroups[l].push(id);
  });

  // Sort nodes within each layer by levelId then id
  layerGroups.forEach(group => {
    group.sort((aId, bId) => {
      const a = nodeMap.get(aId);
      const b = nodeMap.get(bId);
      if (!a || !b) return aId - bId;
      if (a.levelId !== b.levelId) return a.levelId - b.levelId;
      return a.id - b.id;
    });
  });

  const nonEmptyLayers = layerGroups
    .map((ids, idx) => ({ layerIndex: idx, ids }))
    .filter(g => g.ids.length > 0);

  // If chain depth > 6 (e.g., Semua Ketergantungan transitive closure), group into compact semantic columns
  if (nonEmptyLayers.length > 6) {
    const targetLayerIdx = layerMap.get(targetNodeId) ?? 0;
    const semanticBuckets: Array<{ label: string; ids: number[] }> = [
      { label: 'Fondasi L1', ids: [] },
      { label: 'Machine Learning L2', ids: [] },
      { label: 'Deep Learning L3', ids: [] },
      { label: 'Applied AI L4', ids: [] },
      { label: 'Chapter Terpilih', ids: [targetNodeId] },
      { label: 'Materi Lanjutan', ids: [] },
    ];

    for (const id of nodeIds) {
      if (id === targetNodeId) continue;
      const l = layerMap.get(id) ?? 0;
      const node = nodeMap.get(id);
      if (l > targetLayerIdx) {
        semanticBuckets[5].ids.push(id);
      } else {
        const lvl = node?.levelId ?? 1;
        semanticBuckets[Math.min(3, Math.max(0, lvl - 1))].ids.push(id);
      }
    }

    const activeBuckets = semanticBuckets.filter(b => b.ids.length > 0);
    const numCols = activeBuckets.length;
    const nodeW = 190;
    const nodeH = 68;
    const gapY = 16;
    const gapSubX = 14;

    // Each bucket can use 1 or 2 subcolumns if it has > 5 nodes
    const colWidths = activeBuckets.map(b => (b.ids.length > 5 ? nodeW * 2 + gapSubX : nodeW));
    const colGapX = 48;
    const leftMargin = 40;
    const rightMargin = 40;
    const totalW =
      leftMargin +
      rightMargin +
      colWidths.reduce((s, w) => s + w, 0) +
      Math.max(0, numCols - 1) * colGapX;
    const maxRows = Math.max(1, ...activeBuckets.map(b => (b.ids.length > 5 ? Math.ceil(b.ids.length / 2) : b.ids.length)));
    const canvasW = Math.max(980, totalW);
    const canvasH = Math.max(580, maxRows * (nodeH + gapY) + 140);

    const positions = new Map<number, CompactNodePosition>();
    let curX = leftMargin;

    const layersWithLabels: CompactLayoutLayer[] = activeBuckets.map((bucket, visualIdx) => {
      const useTwoSubCols = bucket.ids.length > 5;
      const rows = useTwoSubCols ? Math.ceil(bucket.ids.length / 2) : bucket.ids.length;
      const totalColH = rows * nodeH + Math.max(0, rows - 1) * gapY;
      const startY = Math.max(84, (canvasH - totalColH) / 2);

      bucket.ids.forEach((nodeId, idx) => {
        const subCol = useTwoSubCols ? Math.floor(idx / rows) : 0;
        const row = useTwoSubCols ? idx % rows : idx;
        const x = curX + subCol * (nodeW + gapSubX);
        const y = startY + row * (nodeH + gapY);
        positions.set(nodeId, {
          id: nodeId,
          x,
          y,
          width: nodeW,
          height: nodeH,
          layerIndex: visualIdx,
          isTarget: nodeId === targetNodeId,
        });
      });

      curX += colWidths[visualIdx] + colGapX;
      return {
        layerIndex: visualIdx,
        label: bucket.label,
        nodeIds: bucket.ids,
      };
    });

    return { positions, width: canvasW, height: canvasH, layers: layersWithLabels };
  }

  const numLayers = Math.max(1, nonEmptyLayers.length);
  const nodeW = 204;
  const nodeH = 74;
  const gapY = 22;

  const maxNodesInLayer = Math.max(1, ...nonEmptyLayers.map(l => l.ids.length));
  const canvasW = Math.max(980, (numLayers - 1) * 280 + nodeW + 140);
  const canvasH = Math.max(540, maxNodesInLayer * (nodeH + gapY) + 140);

  const leftMargin = 60;
  const rightMargin = 60;
  const availableSpan = canvasW - leftMargin - rightMargin - nodeW;
  const colSpacing = numLayers > 1 ? availableSpan / (numLayers - 1) : 0;
  const positions = new Map<number, CompactNodePosition>();

  const layersWithLabels: CompactLayoutLayer[] = nonEmptyLayers.map((layerObj, visualIdx) => {
    const colX = numLayers === 1 ? (canvasW - nodeW) / 2 : leftMargin + visualIdx * colSpacing;
    const m = layerObj.ids.length;
    const totalColH = m * nodeH + (m - 1) * gapY;
    const startY = Math.max(64, (canvasH - totalColH) / 2);

    layerObj.ids.forEach((nodeId, nodeIdx) => {
      const y = startY + nodeIdx * (nodeH + gapY);
      positions.set(nodeId, {
        id: nodeId,
        x: colX,
        y,
        width: nodeW,
        height: nodeH,
        layerIndex: visualIdx,
        isTarget: nodeId === targetNodeId,
      });
    });

    const containsTarget = layerObj.ids.includes(targetNodeId);
    let label = `Tahap ${visualIdx + 1}`;
    if (containsTarget) {
      label = 'Chapter Terpilih';
    } else if (visualIdx === 0) {
      label = 'Fondasi & Prasyarat';
    } else if (visualIdx === numLayers - 1) {
      label = 'Materi Lanjutan';
    } else {
      label = 'Tahap Antara';
    }

    return {
      layerIndex: visualIdx,
      label,
      nodeIds: layerObj.ids,
    };
  });

  return {
    positions,
    width: canvasW,
    height: canvasH,
    layers: layersWithLabels,
  };
}

export interface FocusEdgeRoutingResult {
  d: string;
  hasCollision: boolean;
  routingMode: 'direct' | 'bypass-upper' | 'bypass-lower';
}

/**
 * Obstacle-aware edge path for Focus Mode DAG.
 * Routes multi-hop edges around intermediate node cards via upper or lower bypass lanes.
 */
export function computeFocusEdgePath(
  srcPos: CompactNodePosition,
  tgtPos: CompactNodePosition,
  allPositions: Map<number, CompactNodePosition>,
  canvasH: number,
  edgeIndex = 0
): FocusEdgeRoutingResult {
  const x1 = srcPos.x + srcPos.width;
  const y1 = srcPos.y + srcPos.height / 2;
  const x2 = tgtPos.x - 2;
  const y2 = tgtPos.y + tgtPos.height / 2;
  const dx = x2 - x1;

  const isAdjacent = tgtPos.layerIndex === srcPos.layerIndex + 1;
  const intermediateNodes: CompactNodePosition[] = [];
  allPositions.forEach(pos => {
    if (pos.id !== srcPos.id && pos.id !== tgtPos.id) {
      if (pos.layerIndex > srcPos.layerIndex && pos.layerIndex < tgtPos.layerIndex) {
        intermediateNodes.push(pos);
      }
    }
  });

  let hasCollision = false;
  if (!isAdjacent && intermediateNodes.length > 0 && dx > 0) {
    for (const obs of intermediateNodes) {
      const midObsX = obs.x + obs.width / 2;
      const t = (midObsX - x1) / Math.max(1, dx);
      const approxY = y1 + t * (y2 - y1);
      if (approxY >= obs.y - 12 && approxY <= obs.y + obs.height + 12) {
        hasCollision = true;
        break;
      }
    }
  }

  if (isAdjacent || (!hasCollision && intermediateNodes.length === 0)) {
    const d =
      dx > 0
        ? `M ${x1} ${y1} C ${x1 + dx * 0.45} ${y1}, ${x2 - dx * 0.45} ${y2}, ${x2} ${y2}`
        : `M ${x1} ${y1} L ${x2} ${y2}`;
    return { d, hasCollision: false, routingMode: 'direct' };
  }

  const midY = (y1 + y2) / 2;
  const preferUpper = midY <= canvasH / 2;
  const laneOffset = (edgeIndex % 4) * 10;
  let yBypass: number;
  let routingMode: 'bypass-upper' | 'bypass-lower';

  if (preferUpper) {
    const minObstacleY = Math.min(...intermediateNodes.map(n => n.y), srcPos.y, tgtPos.y);
    yBypass = Math.max(44, minObstacleY - 26 - laneOffset);
    routingMode = 'bypass-upper';
  } else {
    const maxObstacleBottom = Math.max(
      ...intermediateNodes.map(n => n.y + n.height),
      srcPos.y + srcPos.height,
      tgtPos.y + tgtPos.height
    );
    yBypass = Math.min(canvasH - 36, maxObstacleBottom + 26 + laneOffset);
    routingMode = 'bypass-lower';
  }

  const exitX = Math.min(x1 + 32, x1 + dx * 0.25);
  const entryX = Math.max(x2 - 32, x2 - dx * 0.25);
  const d = `M ${x1} ${y1} C ${exitX} ${y1}, ${exitX} ${yBypass}, ${exitX + 16} ${yBypass} L ${entryX - 16} ${yBypass} C ${entryX} ${yBypass}, ${entryX} ${y2}, ${x2} ${y2}`;

  return { d, hasCollision: true, routingMode };
}
