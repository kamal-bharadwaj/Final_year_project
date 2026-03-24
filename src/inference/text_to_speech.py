"""
Text-to-Speech Module

Converts recognized sign language gestures to spoken audio output.
Uses a background thread to avoid blocking the GUI / video thread.
"""

import pyttsx3
import threading
import queue
from typing import Optional


class TextToSpeech:
    """
    Text-to-Speech output for recognized signs
    
    Args:
        rate (int): Speech rate (words per minute, default: 150)
        volume (float): Volume level (0.0 to 1.0, default: 0.9)
        voice_index (int): Voice selection index (default: 0)
    """
    
    def __init__(self, rate: int = 150, volume: float = 0.9, voice_index: int = 0):
        self._rate = rate
        self._volume = volume
        self._voice_index = voice_index
        self.enabled = True
        
        # Use a queue + worker thread so speak() never blocks the caller
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
    
    def _worker(self):
        """Background worker that owns the pyttsx3 engine."""
        engine = pyttsx3.init()
        engine.setProperty('rate', self._rate)
        engine.setProperty('volume', self._volume)
        
        voices = engine.getProperty('voices')
        if self._voice_index < len(voices):
            engine.setProperty('voice', voices[self._voice_index].id)
        
        while True:
            text = self._queue.get()
            if text is None:          # poison pill → shut down
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass                  # never crash the app for TTS issues
    
    def speak(self, text: str):
        """
        Speak the given text (non-blocking).
        
        Args:
            text (str): Text to speak
        """
        if self.enabled and text:
            # Drop pending items so we only say the latest prediction
            try:
                while not self._queue.empty():
                    self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put(text)
    
    def set_enabled(self, enabled: bool):
        """Enable or disable TTS"""
        self.enabled = enabled
    
    def set_rate(self, rate: int):
        """Set speech rate (takes effect on next utterance)"""
        self._rate = rate
    
    def set_volume(self, volume: float):
        """Set volume (0.0 to 1.0, takes effect on next utterance)"""
        self._volume = volume
    
    def stop(self):
        """Stop the TTS worker thread"""
        self._queue.put(None)


if __name__ == "__main__":
    # Test TTS
    tts = TextToSpeech()
    print("Testing Text-to-Speech...")
    tts.speak("Hello! I am the sign language recognition system.")
    import time; time.sleep(4)
    tts.speak("I can recognize ASL alphabet from A to Z.")
    time.sleep(4)
    tts.stop()
    print("Test complete!")
