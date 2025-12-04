"""
Audio Service
TTS (ElevenLabs) and ASR (Groq Whisper) operations
"""
import os
import asyncio
from typing import Dict, Optional
from pathlib import Path

from app.config import settings
from app.core.logging_config import audio_logger


class AudioService:
    """Audio service for TTS and ASR operations."""
    
    def __init__(self):
        self.elevenlabs_api_key = settings.elevenlabs_api_key
        self.voice_id = settings.elevenlabs_voice_id
        self.audio_storage_path = settings.audio_storage_path
        self._client = None
    
    @property
    def client(self):
        """Lazy initialization of ElevenLabs client."""
        if self._client is None and self.elevenlabs_api_key:
            try:
                from elevenlabs import ElevenLabs
                self._client = ElevenLabs(api_key=self.elevenlabs_api_key)
            except ImportError:
                audio_logger.warning("ElevenLabs SDK not installed")
            except Exception as e:
                audio_logger.warning(f"ElevenLabs client initialization failed: {e}")
        return self._client
    
    async def generate_tts_async(
        self,
        text: str,
        query_id: int,
        audio_format: str = "mp3"
    ) -> Dict:
        """
        Generate TTS audio asynchronously.
        
        Args:
            text: Text to convert to speech
            query_id: Query ID for filename
            audio_format: Output format (mp3)
            
        Returns:
            Dict with audio_path and duration
        """
        if not self.client:
            return {"error": "ElevenLabs client not available"}
        
        try:
            # Ensure output directory exists
            output_dir = Path(f"{self.audio_storage_path}/tts")
            output_dir.mkdir(parents=True, exist_ok=True)
            
            output_path = output_dir / f"{query_id}.{audio_format}"
            
            # Generate audio using ElevenLabs
            audio = self.client.text_to_speech.convert(
                voice_id=self.voice_id,
                text=text,
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            
            # Write audio to file
            with open(output_path, "wb") as f:
                for chunk in audio:
                    f.write(chunk)
            
            # Get file info
            file_size = output_path.stat().st_size
            
            # Estimate duration (rough: 128kbps = 16KB/s)
            estimated_duration = file_size / 16000
            
            # Update response record with audio info
            from app.services.conversation_service import ConversationService
            conversation_service = ConversationService()
            conversation_service.update_response_audio(
                query_id=query_id,
                audio_path=str(output_path),
                audio_duration=estimated_duration
            )
            
            return {
                "audio_path": str(output_path),
                "duration": estimated_duration,
                "format": audio_format,
                "size_bytes": file_size
            }
            
        except Exception as e:
            audio_logger.error(f"TTS generation error: {e}", exc_info=True)
            return {"error": str(e)}
    
    async def transcribe_audio(
        self,
        audio_file_path: str,
        language: Optional[str] = None
    ) -> Dict:
        """
        Transcribe audio using Groq Whisper API.
        
        Args:
            audio_file_path: Path to audio file
            language: Optional language code
            
        Returns:
            Dict with text, language, and duration
        """
        try:
            from groq import Groq
            
            client = Groq(api_key=settings.groq_api_key)
            
            with open(audio_file_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=audio_file,
                    model="whisper-large-v3",
                    language=language,
                    response_format="verbose_json"
                )
            
            return {
                "text": transcription.text,
                "language": transcription.language,
                "duration": transcription.duration
            }
            
        except ImportError:
            return {"error": "Groq SDK not installed"}
        except Exception as e:
            audio_logger.error(f"Transcription error: {e}", exc_info=True)
            return {"error": str(e)}


# Global instance
_audio_service: Optional[AudioService] = None


def get_audio_service() -> AudioService:
    """Get or create global audio service instance."""
    global _audio_service
    if _audio_service is None:
        _audio_service = AudioService()
    return _audio_service
