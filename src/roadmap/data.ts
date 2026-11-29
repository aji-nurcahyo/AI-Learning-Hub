import { chapters, levels, tracks, trackDetails, type Chapter, type TrackDetail } from '../content';
import type {
  RoadmapNode,
  RoadmapEdge,
  TopicEnrichment,
  PathScope,
  RelatedLab,
  StructuredStage,
} from './types';

export const TOPIC_ENRICHMENTS: TopicEnrichment[] = [
  {
    id: 'optimization',
    title: 'Optimasi Konveks & Gradien',
    description: 'Dari optimasi konveks, kondisi KKT, & pengali Lagrange (Ch 06) hingga optimasi non-konveks SGD/Adam (Ch 22).',
    chapters: [6, 22],
  },
  {
    id: 'sql',
    title: 'SQL & Relational Data Engineering',
    description: 'Kueri SQLite & integrasi Pandas bebas kebocoran data (Ch 07–08) serta pelacakan eksperimen SQLite MLOps (Ch 36).',
    chapters: [7, 8, 36],
  },
  {
    id: 'vision-transformers',
    title: 'Vision Transformers (ViT)',
    description: 'Patch Embedding, [CLS] token, Self-Attention citra, dan perbandingan TinyCNN vs TinyViT pada Ch 26, Ch 28 & Track A.',
    chapters: [26, 28],
    trackId: 'computer-vision',
    trackCode: 'A',
  },
  {
    id: 'segmentation',
    title: 'Semantic Segmentation (Klasik & U-Net)',
    description: 'Thresholding Otsu/HSV, metrik Mask IoU/Dice, serta arsitektur Encoder-Decoder TinyUNet pada Ch 26 & Track A.',
    chapters: [26],
    trackId: 'computer-vision',
    trackCode: 'A',
  },
  {
    id: 'advanced-rl',
    title: 'Deep RL: DQN & Policy Gradient',
    description: 'Algoritma REINFORCE (PyTorch) dan Deep Q-Network (Replay Buffer & Target Network) pada GridWorld di Ch 35 & Track E.',
    chapters: [35],
    trackId: 'robotics',
    trackCode: 'E',
  },
  {
    id: 'onnx-edge',
    title: 'ONNX & Model Compression',
    description: 'Kuantisasi INT8, pruning, serta ekspor PyTorch-to-ONNX dan inferensi ONNX Runtime terverifikasi pada Ch 36–37 & Track C.',
    chapters: [36, 37],
    trackId: 'aiot-edge',
    trackCode: 'C',
  },
  {
    id: 'robotics-control',
    title: 'Robotics Control & Motion Planning',
    description: 'Pencarian A*, RRT/PRM continuous motion planning, dan simulasi kendali PID diskrit pada Ch 03, 04, 35 & Track E.',
    chapters: [3, 4, 35],
    trackId: 'robotics',
    trackCode: 'E',
  },
];

const CANONICAL_JUSTIFICATIONS: Record<string, string> = {
  '1->2': 'Memahami sejarah perkembangan AI dari komputasi simbolik dan AI Winter hingga paradigma koneksionis.',
  '1->3': 'Formulasi agen cerdas dibangun langsung di atas definisi lingkungan, rasionalitas, dan persepsi-aksi AI.',
  '2->3': 'Evolusi paradigma simbolik ke agen rasional modern memberikan konteks pemilihan arsitektur agen.',
  '3->4': 'Pencarian state-space (BFS, DFS, A*) adalah implementasi formal dari agen berbasis tujuan (goal-based agents).',
  '4->5': 'Penalaran berbasis logika deduktif dan knowledge base melengkapi eksplorasi ruang keadaan heuristik.',
  '5->6': 'Transisi dari representasi simbolik ke komputasi kuantitatif memerlukan aljabar linear, probabilitas, dan kalkulus.',
  '6->7': 'Pustaka NumPy, SciPy, dan ekosistem Python mengimplementasikan operasi matriks dan aljabar linear secara tervektorisasi.',
  '7->8': 'Pembersihan data tabular, penanganan missing values, dan EDA menggunakan Pandas dan visualisasi Python.',
  '8->9': 'Analisis bias data, ketidakseimbangan kelas, dan representasi dataset melandasi etika dan tata kelola AI bertanggung jawab.',
  '9->10': 'Capstone Level 1 mengintegrasikan seluruh dasar agen, aljabar linear, analisis data, dan etika sistem AI.',
  '10->11': 'Transisi ke Machine Learning: model belajar pola dari data alih-alih aturan eksplisit yang diprogram manual.',
  '11->12': 'Workflow ML, feature engineering, dan mitigasi data leakage adalah implementasi metodis siklus pelatihan ML.',
  '12->13': 'Regresi linier dan polinomial memanfaatkan fitur terstandarisasi untuk estimasi variabel target kontinu.',
  '12->14': 'Klasifikasi diskrit (Logistic Regression, Softmax) menggunakan fitur rekayasa untuk memprediksi probabilitas kelas.',
  '13->14': 'Peralihan dari estimasi target kontinu ke klasifikasi diskrit melalui transformasi logit dan batas keputusan.',
  '14->15': 'Decision Tree dan Ensemble (Random Forest, Gradient Boosting) memperluas batas keputusan non-linier.',
  '15->16': 'Support Vector Machines dan k-NN melengkapi teknik klasifikasi berbasis geometri margin dan jarak ruang fitur.',
  '16->17': 'Unsupervised Clustering (K-Means, DBSCAN) mengelompokkan pola data tanpa membutuhkan label supervisi.',
  '17->18': 'Reduksi dimensi (PCA, t-SNE) mereduksi dimensi ruang fitur untuk mengatasi curse of dimensionality pada klaster.',
  '18->19': 'Evaluasi model komprehensif, cross-validation, penyetelan hiperparameter, dan explainability (SHAP/LIME).',
  '19->20': 'Capstone Level 2 menggabungkan seluruh pipeline rekayasa fitur, seleksi model, dan validasi empiris.',
  '20->21': 'Fondasi Neural Network: Perceptron, MLP, dan fungsi aktivasi non-linier melanjutkan representasi data ML.',
  '21->22': 'Pelatihan neural network membutuhkan kalkulus diferensial rantai turunan backpropagation dan optimasi gradien.',
  '22->23': 'Deep Learning praktis dengan PyTorch memanfaatkan automatic differentiation (autograd) dan akselerasi tensor.',
  '23->24': 'Convolutional Neural Networks (CNN) memanfaatkan representasi tensor spasial 2D/3D PyTorch untuk data citra.',
  '24->25': 'Deteksi objek YOLO mengadopsi ekstraksi fitur visual konvolusi untuk melokalisasi bounding box dan kelas.',
  '25->26': 'Aplikasi visi komputer terapan (segmentasi semantik, pelacakan spasio-temporal) melanjutkan deteksi visual.',
  '26->27': 'Pondasi NLP mentransisikan representasi spasial citra ke pemrosesan urutan teks diskrit dan tokenisasi.',
  '27->28': 'Mekanisme Self-Attention dan Transformer mengatasi batas representasi sekuensial RNN/LSTM.',
  '28->29': 'Large Language Models dan Generative AI menerapkan fondasi multi-head attention pada skala parameter masif.',
  '29->30': 'Capstone Level 3 menguji implementasi end-to-end arsitektur deep learning, fine-tuning, dan evaluasi generasi.',
  '30->31': 'Transfer learning dan parameter-efficient fine-tuning (PEFT/LoRA) mengadaptasi model pondasi ke domain target.',
  '31->32': 'Representasi laten model teradaptasi diekstraksi menjadi embedding vektor untuk pencarian kemiripan kosinus.',
  '32->33': 'Retrieval-Augmented Generation (RAG) memadukan penelusuran dokumen vektor dengan prompting LLM tergrounding.',
  '33->34': 'AI Agents memperluas RAG dengan perencanaan dinamis, pemanggilan alat (tool calling), dan integrasi API.',
  '3->35': 'Formulasi agen cerdas, persepsi-lingkungan, dan rasionalitas mendasari pemodelan Markov Decision Process pada RL.',
  '12->35': 'Representasi state dan reward engineering pada RL memanfaatkan prinsip ekstraksi fitur terukur.',
  '21->35': 'Aproksimasi fungsi nilai (Deep Q-Network) dan kebijakan kontinu memerlukan arsitektur neural network.',
  '34->35': 'Transisi dari pemanggilan alat deterministik ke pengambilan keputusan berurutan dengan sinyal reward pada RL.',
  '12->36': 'Pipeline data berulang, validasi skema, dan feature store menjadi tulang punggung produksi MLOps.',
  '19->36': 'Pemantauan data drift, concept drift, dan degradasi performa model di produksi kelanjutan dari evaluasi model.',
  '30->36': 'Model Deep Learning siap produksi dari Capstone Level 3 dikemas dan disajikan melalui REST/gRPC API.',
  '23->37': 'Kompresi model (kuantisasi FP16/INT8, pruning) diterapkan langsung pada checkpoint graf tensor PyTorch.',
  '24->37': 'Model vision CNN dioptimalkan untuk inferensi berdaya rendah pada mikrokontroler dan prosesor edge.',
  '36->37': 'Pipeline deployment MLOps disesuaikan untuk target perangkat keras dengan keterbatasan memori dan daya.',
  '24->38': 'Enkoder visual konvolusional mengekstrak representasi citra untuk dipadukan dalam representasi multimodal.',
  '27->38': 'Enkoder teks memproses deskripsi bahasa alami untuk disejajarkan dengan fitur modalitas visual atau audio.',
  '28->38': 'Arsitektur Cross-Attention Transformer memfasilitasi fusi informasi antar-modalitas secara interaktif.',
  '32->38': 'Ruang embedding bersama (seperti CLIP) memetakan teks dan gambar ke ruang vektor terpadu.',
  '19->39': 'Audit fairness, mitigasi bias model, dan explainability menjadi fondasi tata kelola kepatuhan AI.',
  '33->39': 'Mitigasi halusinasi, sanitasi sitasi, dan grounding fakta RAG diperlukan untuk kepatuhan operasional.',
  '34->39': 'Keamanan eksekusi agent otonom (guardrails, approval loop, sandboxing) mencegah aksi destruktif.',
  '38->39': 'Evaluasi keamanan multimodal memitigasi jailbreak lintas modalitas dan manipulasi konten sintetis.',
  '36->40': 'Infrastruktur MLOps, CI/CD, dan monitoring menjadi fondasi orkestrasi proyek capstone akhir.',
  '37->40': 'Efisiensi inferensi dan optimasi model edge diintegrasikan dalam arsitektur capstone terapan.',
  '38->40': 'Sistem capstone mengadopsi integrasi multi-modalitas untuk menyelesaikan studi kasus komprehensif.',
  '39->40': 'Tata kelola keselamatan, guardrails, dan evaluasi kepatuhan mengunci reliabilitas capstone produksi.',
};

const RECOMMENDED_EDGES: Array<{ source: number; target: number; justification: string }> = [
  {
    source: 6,
    target: 11,
    justification: 'Pondasi aljabar linear dan statistika probabilitas sangat mempercepat pemahaman algoritma Machine Learning.',
  },
  {
    source: 8,
    target: 12,
    justification: 'Keterampilan analisis eksploratif dan pembersihan data melandasi rekayasa fitur berkualitas tinggi.',
  },
  {
    source: 6,
    target: 21,
    justification: 'Kombinasi linier terbobot dan perkalian matriks mempermudah pemahaman propagasi maju jaringan saraf.',
  },
  {
    source: 14,
    target: 21,
    justification: 'Klasifikasi logistik merupakan cikal bakal fungsi aktivasi sigmoid pada unit artificial neuron tunggal.',
  },
  {
    source: 19,
    target: 23,
    justification: 'Pencegahan overfitting dan pemisahan validasi cross-validation krusial saat menyetel deep neural networks.',
  },
  {
    source: 28,
    target: 33,
    justification: 'Pemahaman attention mechanism membantu memahami jendela konteks, prompt compression, dan re-ranking RAG.',
  },
];

const RELATED_TOPIC_EDGES: Array<{ source: number; target: number; justification: string }> = [
  {
    source: 6,
    target: 22,
    justification: 'Topik Optimasi: Turunan kalkulus gradien analitis pada Ch 06 diterapkan dalam optimizer SGD & Adam pada Ch 22.',
  },
  {
    source: 7,
    target: 8,
    justification: 'Topik Data & SQL: Manipulasi data tabular relasional dan pemrosesan data terintegrasi pada ekosistem Python.',
  },
  {
    source: 26,
    target: 28,
    justification: 'Topik Vision Transformers: Arsitektur Attention (Ch 28) diadopsi pada patch visual dan segmentasi modern (Ch 26).',
  },
  {
    source: 36,
    target: 37,
    justification: 'Topik ONNX & Edge: Serialisasi format ONNX menghubungkan deployment MLOps dengan optimasi kuantisasi Edge.',
  },
];

export function buildRoadmapNodes(): RoadmapNode[] {
  const levelMap = new Map<number, string>(levels.map(l => [l.id, l.title]));

  const labMap = new Map<number, RelatedLab[]>();
  Object.values(trackDetails).forEach((t: TrackDetail) => {
    (t.labs || []).forEach(lab => {
      const existing = labMap.get(lab.chapterId) || [];
      existing.push({
        title: lab.title,
        trackId: t.id,
        trackCode: t.code,
        trackTitle: t.title,
        chapterId: lab.chapterId,
        scriptPaths: lab.scriptPaths || [],
      });
      labMap.set(lab.chapterId, existing);
    });
  });

  return chapters.map((c: Chapter) => {
    const relatedTrackIds = tracks
      .filter(t => t.chapters.includes(c.id))
      .map(t => t.id);

    return {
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
      relatedTrackIds,
      topicTags: c.tags || [],
      relatedLabs: labMap.get(c.id) || [],
      route: `#chapter/${c.id}`,
    };
  });
}

export function buildRoadmapEdges(): RoadmapEdge[] {
  const edges: RoadmapEdge[] = [];
  const edgeKeys = new Set<string>();

  // 1. Required Prerequisites from canonical metadata
  for (const c of chapters) {
    for (const prereqId of c.prerequisites || []) {
      const key = `${prereqId}->${c.id}`;
      const justification =
        CANONICAL_JUSTIFICATIONS[key] ||
        `Chapter ${String(prereqId).padStart(2, '0')} merupakan prasyarat wajib untuk memahami konsep pada Chapter ${String(c.id).padStart(2, '0')}.`;
      edges.push({
        source: prereqId,
        target: c.id,
        relation: 'required-prerequisite',
        justification,
      });
      edgeKeys.add(key);
    }
  }

  // 2. Recommended Prerequisites
  for (const rec of RECOMMENDED_EDGES) {
    const key = `${rec.source}->${rec.target}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: rec.source,
        target: rec.target,
        relation: 'recommended-prerequisite',
        justification: rec.justification,
      });
      edgeKeys.add(key);
    }
  }

  // 3. Suggested Next (sequential course progression)
  for (let i = 1; i < 40; i++) {
    const key = `${i}->${i + 1}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: i,
        target: i + 1,
        relation: 'suggested-next',
        justification: `Alur pembelajaran kurikulum berlanjut secara alami dari Chapter ${String(i).padStart(2, '0')} ke Chapter ${String(i + 1).padStart(2, '0')}.`,
      });
      edgeKeys.add(key);
    }
  }

  // 4. Related Topic Edges
  for (const rel of RELATED_TOPIC_EDGES) {
    const key = `${rel.source}->${rel.target}`;
    if (!edgeKeys.has(key)) {
      edges.push({
        source: rel.source,
        target: rel.target,
        relation: 'related-topic',
        justification: rel.justification,
      });
      edgeKeys.add(key);
    }
  }

  return edges;
}

export const roadmapNodes = buildRoadmapNodes();
export const roadmapEdges = buildRoadmapEdges();

export function validateRoadmapDAG(): {
  isValid: boolean;
  cycleCount: number;
  cycles: number[][];
  selfEdges: Array<{ source: number; target: number }>;
} {
  const selfEdges = roadmapEdges.filter(e => e.source === e.target);
  const prereqEdges = roadmapEdges.filter(
    e => e.relation === 'required-prerequisite' || e.relation === 'recommended-prerequisite'
  );

  const adj = new Map<number, number[]>();
  for (const e of prereqEdges) {
    const list = adj.get(e.source) || [];
    list.push(e.target);
    adj.set(e.source, list);
  }

  const visited = new Set<number>();
  const recStack = new Set<number>();
  const cycles: number[][] = [];
  const currentPath: number[] = [];

  function dfs(u: number) {
    visited.add(u);
    recStack.add(u);
    currentPath.push(u);

    for (const v of adj.get(u) || []) {
      if (!visited.has(v)) {
        dfs(v);
      } else if (recStack.has(v)) {
        const cycleStartIndex = currentPath.indexOf(v);
        cycles.push([...currentPath.slice(cycleStartIndex), v]);
      }
    }

    currentPath.pop();
    recStack.delete(u);
  }

  for (let id = 1; id <= 40; id++) {
    if (!visited.has(id)) {
      dfs(id);
    }
  }

  return {
    isValid: cycles.length === 0 && selfEdges.length === 0,
    cycleCount: cycles.length,
    cycles,
    selfEdges,
  };
}

export function getUpstreamPrerequisites(
  chapterId: number,
  scope: PathScope = 'main'
): { nodeIds: Set<number>; edges: RoadmapEdge[] } {
  const relevantEdges = roadmapEdges.filter(
    e =>
      e.relation === 'required-prerequisite' ||
      (scope === 'all' && (e.relation === 'recommended-prerequisite' || e.relation === 'related-topic'))
  );

  const matchedEdges: RoadmapEdge[] = [];
  const visited = new Set<number>();

  if (scope === 'main') {
    for (const e of relevantEdges) {
      if (e.target === chapterId) {
        visited.add(e.source);
        matchedEdges.push(e);
      }
    }
  } else {
    const queue = [chapterId];
    while (queue.length > 0) {
      const current = queue.shift()!;
      for (const e of relevantEdges) {
        if (e.target === current && !visited.has(e.source)) {
          visited.add(e.source);
          matchedEdges.push(e);
          queue.push(e.source);
        }
      }
    }
  }

  return { nodeIds: visited, edges: matchedEdges };
}

export function getDownstreamNextSteps(
  chapterId: number,
  scope: PathScope = 'main'
): { nodeIds: Set<number>; edges: RoadmapEdge[] } {
  const relevantEdges = roadmapEdges.filter(
    e =>
      e.relation === 'required-prerequisite' ||
      e.relation === 'suggested-next' ||
      (scope === 'all' && (e.relation === 'recommended-prerequisite' || e.relation === 'related-topic'))
  );

  const matchedEdges: RoadmapEdge[] = [];
  const visited = new Set<number>();

  if (scope === 'main') {
    for (const e of relevantEdges) {
      if (e.source === chapterId) {
        visited.add(e.target);
        matchedEdges.push(e);
      }
    }
  } else {
    const queue = [chapterId];
    while (queue.length > 0) {
      const current = queue.shift()!;
      for (const e of relevantEdges) {
        if (e.source === current && !visited.has(e.target)) {
          visited.add(e.target);
          matchedEdges.push(e);
          queue.push(e.target);
        }
      }
    }
  }

  return { nodeIds: visited, edges: matchedEdges };
}

export function getStagesForChapter(
  chapterId: number,
  scope: PathScope = 'main'
): StructuredStage[] {
  const nodeMap = new Map(roadmapNodes.map(n => [n.id, n]));
  const current = nodeMap.get(chapterId);
  if (!current) return [];

  const { nodeIds: upstreamIds } = getUpstreamPrerequisites(chapterId, scope);
  const { nodeIds: downstreamIds } = getDownstreamNextSteps(chapterId, scope);

  const stage1Chapters: RoadmapNode[] = [];
  const stage2Chapters: RoadmapNode[] = [];
  const stage4Chapters: RoadmapNode[] = [];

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

  const stages: StructuredStage[] = [];

  if (stage1Chapters.length > 0) {
    stages.push({
      stage: 1,
      title: 'Tahap 1 · Prasyarat & Landasan Fondasi',
      subtitle: 'Konsep dasar, matematika, dan representasi awal AI yang diperlukan.',
      chapters: stage1Chapters,
      relationType: 'required-prerequisite',
    });
  }

  if (stage2Chapters.length > 0) {
    stages.push({
      stage: 2,
      title: 'Tahap 2 · Persiapan Menengah',
      subtitle: 'Pemodelan Machine Learning atau Deep Learning sebelum masuk ke topik ini.',
      chapters: stage2Chapters,
      relationType: 'recommended-prerequisite',
    });
  }

  stages.push({
    stage: 3,
    title: 'Tahap 3 · Chapter Terpilih',
    subtitle: 'Fokus materi inti yang sedang Anda telaah pada alur kurikulum.',
    chapters: [current],
    relationType: 'selected',
  });

  if (stage4Chapters.length > 0) {
    stages.push({
      stage: 4,
      title: 'Tahap 4 · Langkah Lanjutan & Jalur Spesialisasi',
      subtitle: 'Materi lanjutan yang dibangun di atas konsep chapter ini.',
      chapters: stage4Chapters,
      relationType: 'suggested-next',
    });
  }

  return stages;
}

export function searchRoadmap(
  query: string,
  level: string,
  track: string,
  nodes: RoadmapNode[] = roadmapNodes
): RoadmapNode[] {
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
      n.topicTags.some(t => t.toLowerCase().includes(q)) ||
      n.objectives.some(o => o.toLowerCase().includes(q));

    return matchNumber || matchText;
  });
}
