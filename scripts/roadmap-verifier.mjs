import { readFileSync, existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');

export const TOPIC_ENRICHMENTS = [
  {
    id: 'optimization',
    title: 'Optimasi Numerik & Gradien',
    chapters: [6, 22],
    description: 'Dari kalkulus analitis hingga SGD dan Adam',
  },
  {
    id: 'sql',
    title: 'SQL & Relational Data',
    chapters: [7, 8, 36],
    description: 'Kueri SQLite & integrasi Pandas bebas kebocoran data',
  },
  {
    id: 'vision-transformers',
    title: 'Vision Transformers (ViT)',
    chapters: [26, 28],
    trackId: 'computer-vision',
    description: 'Self-Attention pada patch visual',
  },
  {
    id: 'segmentation',
    title: 'Semantic Segmentation (Klasik & U-Net)',
    chapters: [26],
    trackId: 'computer-vision',
    description: 'Thresholding Otsu/HSV, Mask IoU/Dice, dan TinyUNet',
  },
  {
    id: 'advanced-rl',
    title: 'Advanced Reinforcement Learning',
    chapters: [35],
    trackId: 'robotics',
    description: 'Algoritma REINFORCE dan kontrol otonom',
  },
  {
    id: 'onnx-edge',
    title: 'ONNX & Model Compression',
    chapters: [36, 37],
    trackId: 'aiot-edge',
    description: 'Kuantisasi INT8 dan kompresi Edge',
  },
  {
    id: 'robotics-control',
    title: 'Robotics Control & Perception',
    chapters: [3, 4, 35],
    trackId: 'robotics',
    description: 'A* path planning dan sistem persepsi',
  },
];

export function loadAllChapters() {
  const chapters = [];
  for (let i = 1; i <= 40; i++) {
    const chStr = 'chapter-' + String(i).padStart(2, '0');
    const levelFolder =
      i <= 10
        ? 'level-1-ai-foundations'
        : i <= 20
        ? 'level-2-machine-learning'
        : i <= 30
        ? 'level-3-deep-learning'
        : 'level-4-advanced-ai';
    const metaPath = resolve(root, 'content', levelFolder, chStr, 'metadata.json');
    if (!existsSync(metaPath)) {
      throw new Error(`Missing metadata: ${metaPath}`);
    }
    const data = JSON.parse(readFileSync(metaPath, 'utf8'));
    chapters.push(data);
  }
  return chapters;
}

export function loadLevels() {
  const file = resolve(root, 'content', 'levels.json');
  return JSON.parse(readFileSync(file, 'utf8'));
}

export function loadTracks() {
  const file = resolve(root, 'content', 'specializations', 'tracks.json');
  return JSON.parse(readFileSync(file, 'utf8'));
}

export function loadCanonicalData() {
  const chapters = loadAllChapters();
  const levels = loadLevels();
  const tracks = loadTracks();

  const levelMap = new Map(levels.map(l => [l.id, l.title]));

  const nodes = chapters.map(c => ({
    id: c.id,
    slug: c.slug,
    levelId: c.levelId,
    levelTitle: levelMap.get(c.levelId) || `Level ${c.levelId}`,
    title: c.title,
    status: c.status,
    description: c.description,
    highlights: c.highlights || [],
    objectives: c.objectives || [],
    prerequisiteIds: c.prerequisites || [],
    relatedTrackIds: tracks.filter(t => t.chapters.includes(c.id)).map(t => t.id),
    topicTags: c.tags || [],
    route: `#chapter/${c.id}`,
  }));

  const edges = [];
  const edgeKeys = new Set();

  for (const c of chapters) {
    for (const p of c.prerequisites || []) {
      const key = `${p}->${c.id}`;
      edges.push({
        source: p,
        target: c.id,
        relation: 'required-prerequisite',
        justification: `Chapter ${p} merupakan prasyarat wajib untuk Chapter ${c.id}.`,
      });
      edgeKeys.add(key);
    }
  }

  const recs = [
    { source: 6, target: 11, justification: 'Pondasi aljabar linear dan probabilitas untuk machine learning.' },
    { source: 8, target: 12, justification: 'Pemahaman EDA dan data cleaning untuk feature engineering.' },
    { source: 6, target: 21, justification: 'Aljabar matriks untuk propagasi maju neural network.' },
    { source: 14, target: 21, justification: 'Klasifikasi logistik sebagai dasar aktivasi sigmoid.' },
    { source: 19, target: 23, justification: 'Evaluasi model untuk mencegah overfitting deep learning.' },
    { source: 28, target: 33, justification: 'Pemahaman attention mechanism untuk konteks RAG.' },
  ];

  for (const r of recs) {
    const key = `${r.source}->${r.target}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: r.source,
        target: r.target,
        relation: 'recommended-prerequisite',
        justification: r.justification,
      });
      edgeKeys.add(key);
    }
  }

  for (let i = 1; i < 40; i++) {
    const key = `${i}->${i + 1}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: i,
        target: i + 1,
        relation: 'suggested-next',
        justification: `Kelanjutan alami materi dari Chapter ${i} ke Chapter ${i + 1}.`,
      });
      edgeKeys.add(key);
    }
  }

  const rels = [
    { source: 6, target: 22, justification: 'Topik Optimasi: Kalkulus analitis Ch 06 diterapkan pada SGD Ch 22.' },
    { source: 7, target: 8, justification: 'Topik Data & SQL: Pemrosesan data relasional dengan pustaka Python.' },
    { source: 26, target: 28, justification: 'Topik Vision Transformers: Attention diterapkan pada patch visual.' },
    { source: 36, target: 37, justification: 'Topik ONNX & Edge: Serialisasi model untuk inferensi edge ringan.' },
  ];

  for (const r of rels) {
    const key = `${r.source}->${r.target}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: r.source,
        target: r.target,
        relation: 'related-topic',
        justification: r.justification,
      });
      edgeKeys.add(key);
    }
  }

  return { nodes, edges, chapters, levels, tracks };
}

export function verifyDAG(edges) {
  const selfEdges = edges.filter(e => e.source === e.target);
  const prereqEdges = edges.filter(
    e => e.relation === 'required-prerequisite' || e.relation === 'recommended-prerequisite'
  );

  const adj = new Map();
  for (const e of prereqEdges) {
    const list = adj.get(e.source) || [];
    list.push(e.target);
    adj.set(e.source, list);
  }

  const visited = new Set();
  const recStack = new Set();
  const cycles = [];

  function dfs(u, path = []) {
    visited.add(u);
    recStack.add(u);
    path.push(u);

    for (const v of adj.get(u) || []) {
      if (!visited.has(v)) {
        dfs(v, [...path]);
      } else if (recStack.has(v)) {
        cycles.push([...path, v]);
      }
    }

    recStack.delete(u);
  }

  for (let id = 1; id <= 40; id++) {
    if (!visited.has(id)) dfs(id);
  }

  const isValid = cycles.length === 0 && selfEdges.length === 0;
  return {
    isValid,
    isValidDAG: isValid,
    cycles,
    selfEdges,
  };
}

export function verifyRoadmapGraph() {
  const { edges } = loadCanonicalData();
  const res = verifyDAG(edges);
  return {
    isValidDAG: res.isValid,
    isValid: res.isValid,
    cycles: res.cycles,
    selfEdges: res.selfEdges,
  };
}

export function getUpstream(chapterId, items, scope = 'main') {
  return getUpstreamNodes(chapterId, items, scope);
}

export function getUpstreamNodes(chapterId, items, scope = 'main') {
  const chs = items && items[0]?.prerequisites ? items : loadAllChapters();
  const chMap = new Map(chs.map(c => [c.id, c]));
  const target = chMap.get(chapterId);
  if (!target) return new Set();

  if (scope === 'main') {
    return new Set(target.prerequisites || []);
  }

  // Transitive BFS
  const visited = new Set();
  const queue = [...(target.prerequisites || [])];
  while (queue.length > 0) {
    const cur = queue.shift();
    if (!visited.has(cur)) {
      visited.add(cur);
      const curObj = chMap.get(cur);
      if (curObj && curObj.prerequisites) {
        queue.push(...curObj.prerequisites);
      }
    }
  }
  return visited;
}

export function getDownstream(chapterId, items, scope = 'main') {
  return getDownstreamNodes(chapterId, items, scope);
}

export function getDownstreamNodes(chapterId, items, scope = 'main') {
  const chs = items && items[0]?.prerequisites ? items : loadAllChapters();
  const adj = new Map();
  for (const c of chs) {
    for (const p of c.prerequisites || []) {
      const list = adj.get(p) || [];
      list.push(c.id);
      adj.set(p, list);
    }
  }

  if (scope === 'main') {
    return new Set(adj.get(chapterId) || []);
  }

  // Transitive BFS
  const visited = new Set();
  const queue = [...(adj.get(chapterId) || [])];
  while (queue.length > 0) {
    const cur = queue.shift();
    if (!visited.has(cur)) {
      visited.add(cur);
      const nextList = adj.get(cur) || [];
      queue.push(...nextList);
    }
  }
  return visited;
}

export function getStages(chapterId, nodes, edges, scope = 'main') {
  const nodeMap = new Map(nodes.map(n => [n.id, n]));
  const current = nodeMap.get(chapterId);
  if (!current) return [];

  const upstreamIds = getUpstreamNodes(chapterId, nodes, scope);
  const downstreamIds = getDownstreamNodes(chapterId, nodes, scope);

  const stage1Chapters = [];
  const stage2Chapters = [];
  const stage4Chapters = [];

  for (const id of Array.from(upstreamIds).sort((a, b) => a - b)) {
    const node = nodeMap.get(id);
    if (!node) continue;
    if (node.levelId === 1) {
      stage1Chapters.push(node);
    } else {
      stage2Chapters.push(node);
    }
  }

  for (const id of Array.from(downstreamIds).sort((a, b) => a - b)) {
    const node = nodeMap.get(id);
    if (node) {
      stage4Chapters.push(node);
    }
  }

  const stages = [];
  if (stage1Chapters.length > 0) {
    stages.push({
      stage: 1,
      title: 'Tahap 1 · Prasyarat & Landasan Fondasi',
      subtitle: 'Konsep dasar yang diperlukan.',
      chapters: stage1Chapters,
    });
  }
  if (stage2Chapters.length > 0) {
    stages.push({
      stage: 2,
      title: 'Tahap 2 · Persiapan Menengah',
      subtitle: 'Persiapan model sebelum mendalami topik ini.',
      chapters: stage2Chapters,
    });
  }
  stages.push({
    stage: 3,
    title: 'Tahap 3 · Chapter Terpilih',
    subtitle: 'Fokus materi inti.',
    chapters: [current],
  });
  if (stage4Chapters.length > 0) {
    stages.push({
      stage: 4,
      title: 'Tahap 4 · Langkah Lanjutan & Jalur Spesialisasi',
      subtitle: 'Materi lanjutan yang dibangun di atas konsep chapter ini.',
      chapters: stage4Chapters,
    });
  }

  return stages;
}

export function filterRoadmap(query, level, track, nodes) {
  const q = query.trim().toLowerCase();
  return nodes.filter(n => {
    if (level !== 'all' && String(n.levelId) !== level) return false;
    if (track !== 'all' && !n.relatedTrackIds.includes(track)) return false;
    if (!q) return true;

    const idPadded = String(n.id).padStart(2, '0');
    const matchNumber = String(n.id) === q || idPadded === q || `chapter-${idPadded}`.includes(q);
    const matchText =
      n.title.toLowerCase().includes(q) ||
      n.description.toLowerCase().includes(q) ||
      n.topicTags.some(t => t.toLowerCase().includes(q));

    return matchNumber || matchText;
  });
}
