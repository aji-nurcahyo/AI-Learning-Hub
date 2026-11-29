export type RelationType =
  | 'required-prerequisite'
  | 'recommended-prerequisite'
  | 'suggested-next'
  | 'related-topic';

export interface RelatedLab {
  title: string;
  trackId: string;
  trackCode: string;
  trackTitle: string;
  chapterId: number;
  scriptPaths: string[];
}

export interface RoadmapNode {
  id: number;
  slug: string;
  levelId: number;
  levelTitle: string;
  title: string;
  status: 'published' | 'coming-soon';
  description: string;
  highlights: string[];
  objectives: string[];
  prerequisiteIds: number[];
  relatedTrackIds: string[];
  topicTags: string[];
  relatedLabs: RelatedLab[];
  route: string;
}

export interface RoadmapEdge {
  source: number;
  target: number;
  relation: RelationType;
  justification: string;
}

export interface TopicEnrichment {
  id: string;
  title: string;
  description: string;
  chapters: number[];
  trackId?: string;
  trackCode?: string;
}

export type PathScope = 'main' | 'all';
export type PathDirection = 'prereq' | 'next' | 'both';
export type RoadmapViewMode = 'staged' | 'structured' | 'graph';

export interface StructuredStage {
  stage: 1 | 2 | 3 | 4;
  title: string;
  subtitle: string;
  chapters: RoadmapNode[];
  relationType: RelationType | 'selected';
}
