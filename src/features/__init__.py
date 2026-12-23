"""Evidence-aware feature extractors (Similarity, NLI, Entities & Symbolic) for B2."""
from src.features.entities import EntityFeatureExtractor, extract_entity_features
from src.features.nli import NLISignalExtractor, extract_nli_features
from src.features.similarity import SimilarityFeatureExtractor, extract_similarity_features

__all__ = [
    "SimilarityFeatureExtractor",
    "extract_similarity_features",
    "NLISignalExtractor",
    "extract_nli_features",
    "EntityFeatureExtractor",
    "extract_entity_features",
]
