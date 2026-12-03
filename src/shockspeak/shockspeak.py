import sys
import threading

import numpy as np
import soxr

from audio_pipeline import AudioPipeline, queue_ready_event
from language_detection_model import LanguageDetectionModel

# Initialize thread events/objects
stop_event = threading.Event()

def model_inference(model: LanguageDetectionModel, audio_pipeline: AudioPipeline):
    audio: np.ndarray

    while not stop_event.is_set():
        try:
            queue_ready_event.wait() # wait for queue to meet minimum size threshold
            audio = audio_pipeline.get_batch()
        except BufferError as e:
            raise BufferError(e)
        processed_audio: np.ndarray = audio_pipeline.preprocess_audio(audio)
        prediction = model.predict_language(processed_audio)
        print(prediction)

def main() -> int:
    # devices = ("USB PnP Sound Device", "Aladdin’s AirPods")
    # devices = ("MacBook Pro Microphone", "MacBook Pro Speakers")
    devices = ("MacBook Pro Microphone", "Aladdin’s AirPods")
    audio_pipeline: AudioPipeline = AudioPipeline(devices=devices, debug=True)
    
    # Load language detection model
    model_name: str = "speechbrain/lang-id-voxlingua107-ecapa"
    language_detection_model: LanguageDetectionModel = LanguageDetectionModel(model_name)

    model_inference_thread: threading.Thread = threading.Thread(target=model_inference, args=(language_detection_model, audio_pipeline,))
    model_inference_thread.start()
    print("Thread started...")
    
    try:
        with audio_pipeline.input_stream():
            stop_event.wait()
    except KeyboardInterrupt:
        stop_event.set()
    
    model_inference_thread.join()
    return 0
    
if __name__ == "__main__":
    sys.exit(main())