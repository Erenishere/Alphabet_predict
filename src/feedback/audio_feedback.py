"""
Audio Feedback System - Text-to-Speech for prediction results.
Provides spoken feedback for the predicted letter and status messages.
"""

import random
import threading

import pyttsx3


class AudioFeedbackSystem:
    """
    Text-to-speech feedback system for handwritten alphabet recognition.
    Announces prediction results and quality feedback using offline TTS.
    """

    def __init__(self, enable_audio=True, rate=150, volume=0.9):
        self.enable_audio = enable_audio
        self.rate = rate
        self.volume = volume
        self.engine = None
        self._lock = threading.Lock()

        if self.enable_audio:
            try:
                self._init_engine()
                print("[Audio] AudioFeedbackSystem initialized (TTS ready)")
            except Exception as exc:
                print(f"[Audio Warning] Audio init failed: {exc}")
                self.enable_audio = False
        else:
            print("[Audio] AudioFeedbackSystem initialized (disabled)")

    def _init_engine(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", self.rate)
        self.engine.setProperty("volume", self.volume)

        voices = self.engine.getProperty("voices")
        if len(voices) > 1:
            try:
                self.engine.setProperty("voice", voices[1].id)
            except Exception:
                pass

    def _speak(self, text):
        try:
            if self.engine is None:
                self._init_engine()
            print(f"[Audio Debug] Speaking: '{text}'")
            self.engine.say(text)
            self.engine.runAndWait()
            print("[Audio Debug] Finished speaking")
        except Exception as exc:
            print(f"[Audio Error] {exc}")

    def speak_prediction_result(self, letter, confidence):
        if not self.enable_audio:
            print(f"[Audio Muted] Predicted: {letter} with {confidence:.1%} confidence")
            return

        if confidence >= 0.85:
            text = f"That's letter {letter}"
        elif confidence >= 0.60:
            text = f"I think that's letter {letter}"
        else:
            text = f"Maybe letter {letter}, try drawing clearer"

        print(f"[Audio] Speaking: '{text}'")
        self._speak(text)

    def speak_quality_rejection(self, reason=""):
        if not self.enable_audio:
            print(f"[Audio Muted] Quality rejected: {reason}")
            return

        messages = [
            "Please draw a clearer letter",
            "I can't recognize that, try again",
            "Draw a bit larger and clearer",
            "That looks like noise, please redraw",
        ]

        text = random.choice(messages)
        print(f"[Audio] Speaking: '{text}'")
        self._speak(text)

    def speak_custom_message(self, message):
        if not self.enable_audio:
            print(f"[Audio Muted] {message}")
            return

        print(f"[Audio] Speaking: '{message}'")
        self._speak(message)

    def enable(self):
        self.enable_audio = True
        if self.engine is None:
            try:
                self._init_engine()
            except Exception as exc:
                print(f"[Audio Warning] Failed to enable audio: {exc}")
                self.enable_audio = False
                return False
        print("[Audio] Audio feedback enabled")
        return True

    def disable(self):
        self.enable_audio = False
        print("[Audio] Audio feedback disabled")

    def test_audio(self):
        test_msg = "Audio system working. Draw a letter to test."
        if self.enable_audio:
            print(f"[Audio] Test: '{test_msg}'")
            self._speak(test_msg)
        else:
            print("[Audio] Audio is disabled, enable first with .enable()")


if __name__ == "__main__":
    print("=" * 50)
    print("Audio Feedback System Test")
    print("=" * 50)

    audio = AudioFeedbackSystem(enable_audio=True)
    print("\nTesting different scenarios...")
    audio.speak_prediction_result("A", 0.92)
    audio.speak_prediction_result("B", 0.65)
    audio.speak_prediction_result("C", 0.45)
    audio.speak_quality_rejection()
    print("\nAudio test complete!")
