import sys
import threading
from queue import Empty, Queue
import wave

import numpy as np
import sounddevice as sd
import soxr

from language_detection_model.language_detection_model import LanguageDetectionModel

# Audio spec that the speechbrain's model was trained on. Input microphone with the same spec was intentionally selected.
FORMAT = np.int16
CHANNELS = 1
TARGET_SAMPLE_RATE = 16000
# WINDOW_DURATION = 3 # seconds
BLOCK_SIZE = 1024
GAIN = 2

'''
1. Stream realtime audio
2. Add callback function that adds recently recorded chunk into queue (size = chunk size)
    Queue = 2 x Model inference chunk size (e.g. 3s model chunk size, 1s input stream chunk size, 6s queue size)
        Find a way to rotate audio chunks within this to allow for model to run on most recent audio

3. Model inference:
    a. Wait until audio queue reaches chunk size
    b. Move current queue to new object and clear original queue
        Should we first 
        Prevent race condition with semaphore?
    c. Run inference on current chunk
        Need input audio capture to stay on during model inference time
            Multiprocessing needed or cheaper alternative?
    d.
'''
# Initialize thread events/objects
queue_ready = threading.Event()
stop_event = threading.Event()
audio_queue = Queue()

    # Boost input volume. Then, downsample to 16_000Hz to match model training data.
def preprocess_audio(audio: np.ndarray, resampler: soxr.ResampleStream) -> np.ndarray:
    audio = np.clip(audio * GAIN, np.iinfo(FORMAT).min, np.iinfo(FORMAT).max)
    processed_audio = resampler.resample_chunk(audio)
    return processed_audio

def setup(devices: tuple[str, str]) -> None:
    # Setup input/output devices
    input: str = devices[0]
    output: str = devices[1]
    sd.default.device = (input, output)
    
    # Find default sample rate of microphone
    input_info = sd.query_devices(input)
    input_native_sample_rate: int = int(input_info["default_samplerate"])
    sd.default.samplerate = input_native_sample_rate
count = 0
count_2 = 0
def callback(indata: np.ndarray, frames: int, time_cdata, status: sd.CallbackFlags,) -> None:
    indata = indata[:]
    global count
    for n in range(len(indata)):
        audio_queue.put(indata[n][0])
        count += 1
    if count >= (BLOCK_SIZE * 94):
        with wave.open(f"audio_callback_{count_2}.wav", "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(48000)
                    wf.writeframes(indata.tobytes())
        queue_ready.set()
def get_batch() -> np.ndarray:
    #TODO: Audio is dropping out in audio batch (potential pattern - happening towards beginning? keep investigating)
    try:
        batch_size: int = BLOCK_SIZE * 94 # 2 seconds of audio = approximately 94 blocks (block size 1024)
        batch_list: np.ndarray = np.ndarray(shape=(batch_size), dtype=FORMAT)
        # for _ in range(max(0, audio_queue.qsize() - batch_size)):
        #     # Crop out any old audio if any, only get last 2 seconds
        #     audio_queue.get_nowait()
        
        global count_2
        for _ in range(batch_size):
            frame = audio_queue.get_nowait()
            np.append(batch_list, [frame])
        with wave.open(f"audio_{count_2}.wav", "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(batch_list.tobytes())
        count_2 += 1
        return batch_list
    except Empty:
        raise BufferError("The audio queue is empty!")
    
def model_inference(model: LanguageDetectionModel, downsampler: soxr.ResampleStream):
    audio: np.ndarray

    while not stop_event.is_set():
        queue_ready.wait()
        try:
            audio = get_batch()
        except BufferError as e:
            raise BufferError(e)
        queue_ready.clear() # Reset event flag
        processed_audio: np.ndarray = preprocess_audio(audio, downsampler)
        # with wave.open(f"audio_{count}.wav", "wb") as wf:
        #     wf.setnchannels(1)
        #     wf.setsampwidth(2)
        #     wf.setframerate(48000)
        #     wf.writeframes(processed_audio.tobytes())
        prediction = model.predict_language(processed_audio)
        
        print(prediction)

def main() -> int:
    # devices = ("USB PnP Sound Device", "Aladdin’s AirPods")
    devices = ("MacBook Pro Microphone", "MacBook Pro Speakers")
    setup(devices)
    # Create downsampler
    downsampler = soxr.ResampleStream(
    in_rate=sd.default.samplerate, out_rate=TARGET_SAMPLE_RATE, num_channels=CHANNELS, dtype=np.dtype(np.int16).name,
    )
    
    # Load language detection model
    model_name: str = "speechbrain/lang-id-voxlingua107-ecapa"
    language_detection_model: LanguageDetectionModel = LanguageDetectionModel(model_name)
    
    # audio = language_detection_model.model.load_audio("speechbrain/lang-id-voxlingua107-ecapa/udhr_th.wav")
    # print(audio.shape)
    # preprocessed_audio = preprocess_audio(audio, downsampler)
    # prediction = language_detection_model.predict_language(preprocessed_audio)
    # print(prediction)

    model_inference_thread: threading.Thread = threading.Thread(target=model_inference, args=(language_detection_model, downsampler,))
    model_inference_thread.start()
    print("Thread started...")
    
    try:
        with sd.InputStream(samplerate=sd.default.samplerate, channels=CHANNELS, blocksize=BLOCK_SIZE * 94, dtype=FORMAT, callback=callback):
            stop_event.wait()
    except KeyboardInterrupt:
        stop_event.set()
    
    model_inference_thread.join()
    return 0
    
if __name__ == "__main__":
    sys.exit(main())
    
    # 0.18261289596557617 0.0651390552520752 0.07967209815979004