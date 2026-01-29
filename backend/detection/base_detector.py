"""
Base Detector Class - Abstract base for all detection modules
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np


class DetectionType(str, Enum):
    """Types of deepfake manipulations"""
    VOICE_CLONE = "voice_clone"
    TTS_SYNTHESIS = "tts_synthesis"
    FACE_SWAP = "face_swap"
    FACE_MORPH = "face_morph"
    LIP_SYNC = "lip_sync"
    GAN_GENERATED = "gan_generated"
    DIFFUSION_GENERATED = "diffusion_generated"
    UNKNOWN = "unknown"


class ManipulationTechnique(str, Enum):
    """Known manipulation techniques"""
    DEEPFACE = "deepface"
    FACESWAP = "faceswap"
    FIRST_ORDER_MODEL = "first_order_model"
    WAV2LIP = "wav2lip"
    ELEVENLABS = "elevenlabs"
    RESEMBLE_AI = "resemble_ai"
    STABLE_DIFFUSION = "stable_diffusion"
    MIDJOURNEY = "midjourney"
    UNKNOWN = "unknown"


@dataclass
class DetectionResult:
    """Detection result structure"""
    is_fake: bool
    confidence: float
    detection_type: DetectionType
    manipulation_technique: Optional[ManipulationTechnique] = None
    frame_level_evidence: Optional[List[Dict[str, Any]]] = None
    segment_level_evidence: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None
    processing_time_ms: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "is_fake": self.is_fake,
            "confidence": self.confidence,
            "detection_type": self.detection_type.value,
            "manipulation_technique": self.manipulation_technique.value if self.manipulation_technique else None,
            "frame_level_evidence": self.frame_level_evidence,
            "segment_level_evidence": self.segment_level_evidence,
            "metadata": self.metadata,
            "processing_time_ms": self.processing_time_ms
        }


class BaseDetector(ABC):
    """Abstract base class for all detectors"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        """
        Initialize detector
        
        Args:
            model_path: Path to model file
            device: Device to run inference on ('cpu', 'cuda', 'mps')
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        self._load_model()
    
    @abstractmethod
    def _load_model(self):
        """Load the detection model"""
        pass
    
    @abstractmethod
    def detect(self, input_data: Any, **kwargs) -> DetectionResult:
        """
        Perform detection on input data
        
        Args:
            input_data: Input data (audio, video, image, etc.)
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult object
        """
        pass
    
    @abstractmethod
    def extract_features(self, input_data: Any) -> np.ndarray:
        """
        Extract features from input data
        
        Args:
            input_data: Input data
            
        Returns:
            Feature vector
        """
        pass
    
    def preprocess(self, input_data: Any) -> Any:
        """
        Preprocess input data
        
        Args:
            input_data: Raw input data
            
        Returns:
            Preprocessed data
        """
        return input_data
    
    def postprocess(self, raw_output: Any) -> DetectionResult:
        """
        Postprocess model output
        
        Args:
            raw_output: Raw model output
            
        Returns:
            DetectionResult object
        """
        return raw_output
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "model_loaded": self.model is not None
        }
