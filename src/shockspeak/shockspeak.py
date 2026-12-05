import asyncio
import sys
import threading
from functools import partial

import numpy as np
from pyrnnoise import RNNoise

from audio_pipeline import AudioPipeline, gain_preprocessor, queue_ready_event
from bluetooth import DeviceClient, EasyHomeClient
from language_detection_model import LanguageDetectionModel

# Initialize thread events/objects
shock_event = threading.Event()
stop_event = threading.Event()

event_loop = asyncio.new_event_loop()
event_loop_thread = threading.Thread(target=event_loop.run_forever, daemon=True)
event_loop_thread.start()

def denoise(audio: np.ndarray, denoiser: RNNoise,) -> np.ndarray:
    audio_frames_list: list = []
    for _, denoised_audio in denoiser.denoise_chunk(audio.transpose()):
        audio_frames_list.extend(denoised_audio[0])
    
    return np.array(audio_frames_list).transpose()
    

def model_inference(model: LanguageDetectionModel, audio_pipeline: AudioPipeline, confirm_prediction: bool = False):
    audio: np.ndarray
    confirmation_buffer: np.ndarray | None = None

    while not stop_event.is_set():
        try:
            queue_ready_event.wait() # wait for queue to meet minimum size threshold
            audio = audio_pipeline.get_batch()
        except BufferError as e:
            raise BufferError(e)
        
        processed_audio: np.ndarray = audio_pipeline.preprocess_audio(audio)
        if confirm_prediction and isinstance(confirmation_buffer, np.ndarray):
            processed_audio = np.append(confirmation_buffer, processed_audio)
        prediction = model.predict_language(processed_audio)
        print(prediction)
        if prediction[0] == "en: English":
            if confirm_prediction and confirmation_buffer is None:
                confirmation_buffer = processed_audio.copy()
            else:
                shock_event.set()
                confirmation_buffer = None # Consider updating buffer to last audio window even after confirmed for "chained shocking"
        else:
            confirmation_buffer = None
                
        # prediction = model.predict_language(processed_audio)
        # if prediction[0] == "en: English":
        #     shock_event.set()
    
    print("Thread ending...")
    
# Block other threads from starting until device connection is set up
async def initialize_easy_home_device_client(device_name: str) -> EasyHomeClient:
    easy_home_client: EasyHomeClient = EasyHomeClient(device_name, max_level=16, initial_level=2)
    # Initialize client (not connected yet)
    await easy_home_client.initialize_client()
    # Clear any lingering connection from past process
    await easy_home_client.disconnect()
    
    print("Connecting to device and setting initial device parameters...")
    await easy_home_client.setup()
    print("Connection successful.")
    # await easy_home_client.set_mode(ShockMode.ACCUPUNCTURE)
    return easy_home_client
    
# Will work asynchronously within its own worker thread and event loop (event loop contained within thread)
async def shock_worker(device_client: DeviceClient):
    while True:
        shock_event.wait()
        print("English detected. SHOCK COMMENCING...")
        await device_client.shock(duration=2, level=3)
        print("Shocking terminated.")
        shock_event.clear()

def setup_client() -> DeviceClient:
    tens_unit_name = "easy@home TENS"
    device_client: DeviceClient = asyncio.run_coroutine_threadsafe(initialize_easy_home_device_client(tens_unit_name), event_loop).result()
    return device_client

def setup_audio_pipeline(devices: tuple[str, str], debug: bool = False) -> AudioPipeline:
    audio_pipeline: AudioPipeline = AudioPipeline(devices=devices, debug=debug,)
    partial_denoiser = partial(denoise, denoiser=RNNoise(sample_rate=audio_pipeline.sd.default.samplerate))
    audio_pipeline.set_audio_preprocessor_pipeline([partial_denoiser, gain_preprocessor])
    return audio_pipeline

def setup_language_detection_model(model_name: str) -> LanguageDetectionModel:
    return LanguageDetectionModel(model_name)

def main() -> int:
    
    device_client: DeviceClient = setup_client()
    audio_pipeline: AudioPipeline = setup_audio_pipeline(devices=("USB PnP Sound Device", "Aladdin’s AirPods"), debug=False,)
    language_detection_model: LanguageDetectionModel = setup_language_detection_model(model_name="speechbrain/lang-id-voxlingua107-ecapa",)
    
    asyncio.run_coroutine_threadsafe(shock_worker(device_client), event_loop)
    confirm_prediction: bool = True
    model_inference_worker_thread: threading.Thread = threading.Thread(target=model_inference, args=(language_detection_model, audio_pipeline, confirm_prediction))
    audio_capture_worker_thread: threading.Thread = threading.Thread(target=audio_pipeline.input_stream, args=(stop_event,))
    
    
    audio_capture_worker_thread.start()
    model_inference_worker_thread.start()
    print("Threads started...")
    
    try:
        stop_event.wait()
    except KeyboardInterrupt:
        stop_event.set()
        audio_capture_worker_thread.join()
        model_inference_worker_thread.join()
        return 0
    
    return 0
    
if __name__ == "__main__":
    sys.exit(main())