import threading
import wave
from collections.abc import Callable
from queue import Empty, Queue
from typing import Concatenate

import numpy as np
import sounddevice as sd
import soxr

# Audio spec that the speechbrain's model was trained on. Input microphone with the same spec was intentionally selected.
FORMAT = np.int16
CHANNELS = 1
TARGET_SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
BLOCKS_PER_SECOND = 47
WINDOW_DURATION = 3 # seconds
WINDOW_SIZE = BLOCK_SIZE * BLOCKS_PER_SECOND * WINDOW_DURATION

queue_ready_event: threading.Event = threading.Event()
audio_queue: Queue = Queue(maxsize=WINDOW_SIZE * 4) # buffer is 4 times size of intended model input, crash when overflowed for now



class AudioPipeline:
    def __init__(self, devices: tuple[str, str], 
                 debug: bool = False, 
                 audio_preprocessor_pipeline: list[Callable[Concatenate[np.ndarray, ...], np.ndarray]] | None = None):
        # Initialize thread events/objects
        self.debug: bool = debug
        self._file_count: int = 0
        self.sd = sd

        # Setup input/output devices
        input: str = devices[0]
        output: str = devices[1]
        sd.default.device = (input, output)
        # Find default sample rate of microphone
        input_info = sd.query_devices(input)
        input_native_sample_rate: int = int(input_info["default_samplerate"])
        sd.default.samplerate = input_native_sample_rate
        
        # Define preprocessing function to add optional effects/filters to incoming audio (e.g. boost noise cancellation)
        self.audio_preprocessor_pipeline = audio_preprocessor_pipeline
        # Set downsampler that converts incoming audio to match data that language detection model was trained on
        self.downsampler: soxr.ResampleStream = soxr.ResampleStream(
        in_rate=sd.default.samplerate, out_rate=TARGET_SAMPLE_RATE, num_channels=CHANNELS, dtype=np.dtype(np.int16).name,
        )
    
    
    def set_audio_preprocessor_pipeline(self, 
                                        pipeline: list[Callable[Concatenate[np.ndarray, ...], np.ndarray]] | None = None):
        self.audio_preprocessor_pipeline = pipeline

    def get_batch(self) -> np.ndarray:
        batch_size: int = WINDOW_SIZE # 1 second of audio = approximately 47 blocks (block size 1024)
        temp_list = []
        batch_arr: np.ndarray
        
        try:
            for _ in range(max(0, audio_queue.qsize() - batch_size)):
                # Crop out any old audio if any, only get last 2 seconds
                # qsize() value will drift after initial check as producer adds to queue but that's alright
                audio_queue.get_nowait()
            for i in range(batch_size):
                frame = audio_queue.get_nowait()
                temp_list.append(frame[0])
        except Empty:
            raise BufferError("The audio queue is empty!")

        queue_ready_event.clear() # Clear queue ready event for next batch

        batch_arr = np.array(temp_list, dtype=FORMAT)
        
        if self.debug:
            with wave.open(f"audio_get_batch_{self._file_count}.wav", "wb") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(self.sd.default.samplerate)
                wf.writeframes(batch_arr.tobytes())

        
        return batch_arr
    
    # Downsample to rate set by initialized downsampler (e.g. lang-id-voxlingua107-ecapa trained on 16kHz data)
    def _downsample_audio(self, audio: np.ndarray) -> np.ndarray:
        return self.downsampler.resample_chunk(audio)
    
    # TODO: Add support for varying function signatures (e.g. def gain(audio, 2), def supress_noise(audio))
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        audio_copy = audio.copy()
        if self.audio_preprocessor_pipeline:
            for preprocessor in self.audio_preprocessor_pipeline:
                audio_copy = preprocessor(audio_copy)
        audio_copy = self._downsample_audio(audio_copy)
        if self.debug:
                    with wave.open(f"audio_preprocess_audio_{self._file_count}.wav", "wb") as wf:
                        wf.setnchannels(CHANNELS)
                        wf.setsampwidth(2)
                        wf.setframerate(TARGET_SAMPLE_RATE)
                        wf.writeframes(audio_copy.tobytes())
                    self._file_count += 1
        return audio_copy

    # Add audio to queue for later consumption
    @staticmethod
    def _callback(indata: np.ndarray, frames: int, time_cdata, status: sd.CallbackFlags) -> None:
                indata_copy = indata.copy()
                for n in range(frames):
                    audio_queue.put(indata_copy[n])
                    if audio_queue.qsize() >= WINDOW_SIZE:
                        # Notify model inference worker thread that queue has met minimum size threshold
                        queue_ready_event.set()
                        
    def input_stream(self, stop_event: threading.Event, samplerate=sd.default.samplerate, channels=CHANNELS, blocksize=BLOCK_SIZE, dtype=FORMAT,):
        input_stream = sd.InputStream(samplerate=samplerate, channels=channels, blocksize=blocksize, dtype=dtype, callback=self._callback)
        try:
            with input_stream:
                stop_event.wait()
        except KeyboardInterrupt:
            stop_event.set()


# Boost input volume.
def gain_preprocessor(audio: np.ndarray) -> np.ndarray:
    gain = 2
    boosted_audio = np.clip(audio * gain, np.iinfo(FORMAT).min, np.iinfo(FORMAT).max)
    return boosted_audio