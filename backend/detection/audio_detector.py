"""
Audio Deepfake Detection Module
Detects voice cloning, TTS synthesis, and audio manipulation
"""
import time
import numpy as np
import torch
import torch.nn as nn
import librosa
import soundfile as sf
from typing import Optional, Dict, Any, List
from pathlib import Path

from .base_detector import BaseDetector, DetectionResult, DetectionType, ManipulationTechnique
from config.settings import settings


class AudioFeatureExtractor:
    """Extract features from audio for deepfake detection"""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """Extract MFCC features"""
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=2048,
            hop_length=512
        )
        return mfccs.T
    
    def extract_spectral_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral features (centroid, rolloff, bandwidth, zero crossing)"""
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)[0]
        zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
        
        return np.stack([
            spectral_centroids,
            spectral_rolloff,
            spectral_bandwidth,
            zero_crossing_rate
        ], axis=1)
    
    def extract_phase_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract phase-based features for detecting synthesis artifacts"""
        stft = librosa.stft(audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        # Phase discontinuity features
        phase_diff = np.diff(phase, axis=1)
        phase_continuity = np.abs(phase_diff)
        
        return {
            "magnitude": magnitude,
            "phase": phase,
            "phase_continuity": phase_continuity
        }
    
    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma features"""
        return librosa.feature.chroma(y=audio, sr=self.sample_rate).T


class AudioDetectionModel(nn.Module):
    """Neural network model for audio deepfake detection"""
    
    def __init__(self, input_dim: int = 128, num_classes: int = 2):
        super().__init__()
        
        # CNN layers for feature extraction
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        
        # Transformer encoder for temporal modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # Classification head
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch, features, time)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        # Transpose for transformer: (batch, time, features)
        x = x.transpose(1, 2)
        x = self.transformer(x)
        
        # Global pooling
        x = x.mean(dim=1)  # (batch, features)
        
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x


class AudioDetector(BaseDetector):
    """Audio deepfake detector"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        super().__init__(model_path, device)
        self.feature_extractor = AudioFeatureExtractor(sample_rate=settings.AUDIO_SAMPLE_RATE)
        self.sample_rate = settings.AUDIO_SAMPLE_RATE
    
    def _load_model(self):
        """Load audio detection model"""
        if self.model_path and Path(self.model_path).exists():
            try:
                self.model = AudioDetectionModel()
                checkpoint = torch.load(self.model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint.get('state_dict', checkpoint))
                self.model.eval()
                self.model.to(self.device)
            except Exception as e:
                print(f"Warning: Could not load model from {self.model_path}: {e}")
                self.model = None
        else:
            # Initialize with random weights for development
            self.model = AudioDetectionModel()
            self.model.eval()
            self.model.to(self.device)
    
    def preprocess(self, audio_input: Any) -> np.ndarray:
        """
        Preprocess audio input
        
        Args:
            audio_input: Can be file path, numpy array, or bytes
            
        Returns:
            Preprocessed audio array
        """
        if isinstance(audio_input, (str, Path)):
            audio, sr = librosa.load(str(audio_input), sr=self.sample_rate)
        elif isinstance(audio_input, bytes):
            import io
            audio, sr = librosa.load(io.BytesIO(audio_input), sr=self.sample_rate)
        elif isinstance(audio_input, np.ndarray):
            audio = audio_input
            if len(audio.shape) > 1:
                audio = audio[:, 0]  # Take first channel if stereo
        else:
            raise ValueError(f"Unsupported audio input type: {type(audio_input)}")
        
        # Resample if needed
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
        
        # Normalize
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        return audio
    
    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract comprehensive audio features"""
        # Extract multiple feature types
        mfcc = self.feature_extractor.extract_mfcc(audio)
        spectral = self.feature_extractor.extract_spectral_features(audio)
        chroma = self.feature_extractor.extract_chroma(audio)
        
        # Combine features
        # Pad or truncate to same length
        max_len = max(mfcc.shape[0], spectral.shape[0], chroma.shape[0])
        
        if mfcc.shape[0] < max_len:
            mfcc = np.pad(mfcc, ((0, max_len - mfcc.shape[0]), (0, 0)), mode='constant')
        if spectral.shape[0] < max_len:
            spectral = np.pad(spectral, ((0, max_len - spectral.shape[0]), (0, 0)), mode='constant')
        if chroma.shape[0] < max_len:
            chroma = np.pad(chroma, ((0, max_len - chroma.shape[0]), (0, 0)), mode='constant')
        
        # Concatenate features
        features = np.concatenate([mfcc, spectral, chroma], axis=1)
        
        return features
    
    def detect(self, audio_input: Any, **kwargs) -> DetectionResult:
        """
        Detect deepfake in audio
        
        Args:
            audio_input: Audio file path, numpy array, or bytes
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult
        """
        start_time = time.time()
        
        # Preprocess
        audio = self.preprocess(audio_input)
        
        # Extract features
        features = self.extract_features(audio)
        
        # Prepare for model
        features_tensor = torch.FloatTensor(features).unsqueeze(0).transpose(1, 2)  # (1, features, time)
        features_tensor = features_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            if self.model is not None:
                output = self.model(features_tensor)
                logits = torch.softmax(output, dim=1)
                fake_prob = logits[0, 1].item()
                real_prob = logits[0, 0].item()
            else:
                # Fallback: Use heuristic-based detection
                fake_prob = self._heuristic_detection(features)
                real_prob = 1 - fake_prob
        
        # Determine result
        is_fake = fake_prob > settings.DETECTION_CONFIDENCE_THRESHOLD
        confidence = fake_prob if is_fake else real_prob
        
        # Determine detection type
        detection_type = DetectionType.VOICE_CLONE if is_fake else DetectionType.UNKNOWN
        
        # Segment-level evidence
        segment_evidence = self._analyze_segments(audio, features)
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return DetectionResult(
            is_fake=is_fake,
            confidence=confidence,
            detection_type=detection_type,
            segment_level_evidence=segment_evidence,
            metadata={
                "audio_length_seconds": len(audio) / self.sample_rate,
                "sample_rate": self.sample_rate,
                "fake_probability": fake_prob,
                "real_probability": real_prob
            },
            processing_time_ms=processing_time
        )
    
    def _heuristic_detection(self, features: np.ndarray) -> float:
        """Heuristic-based detection when model is not available"""
        # Simple heuristics based on feature statistics
        # In production, this would be replaced with actual model inference
        
        # Check for anomalies in feature distribution
        feature_std = np.std(features, axis=0)
        anomaly_score = np.mean(feature_std < 0.1)  # Low variance might indicate synthesis
        
        return min(anomaly_score * 0.3, 0.5)  # Cap at 0.5 for heuristic
    
    def _analyze_segments(self, audio: np.ndarray, features: np.ndarray) -> List[Dict[str, Any]]:
        """Analyze audio in segments for detailed evidence"""
        segment_length = self.sample_rate * 2  # 2 second segments
        segments = []
        
        for i in range(0, len(audio), segment_length):
            segment_audio = audio[i:i+segment_length]
            if len(segment_audio) < segment_length // 2:
                break
            
            segment_features = self.extract_features(segment_audio)
            segment_std = np.std(segment_features)
            
            segments.append({
                "start_time": i / self.sample_rate,
                "end_time": (i + len(segment_audio)) / self.sample_rate,
                "anomaly_score": float(segment_std),
                "features": segment_features.tolist()[:10]  # Limit size
            })
        
        return segments
