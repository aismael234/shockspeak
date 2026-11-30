import numpy as np
import sounddevice as sd
import soxr

from language_detection_model.language_detection_model import LanguageDetectionModel

# Audio spec that the speechbrain's model was trained on. Input microphone with the same spec was intentionally selected.
FORMAT = np.int16
CHANNELS = 1
TARGET_SAMPLE_RATE = 16000
WINDOW_DURATION = 3 # seconds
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
def preprocess_audio(audio: np.ndarray, original_sample_rate: int) -> np.ndarray:
    # Preprocessing - 1.boost input volume 2. downsample to 16_000Hz to match model training data
    audio = np.clip(audio * GAIN, np.iinfo(FORMAT).min, np.iinfo(FORMAT).max)
    processed_audio = soxr.resample(audio, original_sample_rate, TARGET_SAMPLE_RATE)
    
    return processed_audio

def setup_devices(devices: tuple[str, str]) -> None:
    # Setup input/output devices
    input: str = devices[0]
    output: str = devices[1]
    sd.default.device = (input, output)
    
    # Find default sample rate of microphone
    input_info = sd.query_devices(input)
    input_native_sample_rate: int = int(input_info["default_samplerate"])
    sd.default.samplerate = input_native_sample_rate


def main():
    devices = ("USB PnP Sound Device", "Aladdin’s AirPods")
    setup_devices(devices)
    
    # Load language detection model
    model_name: str = "speechbrain/lang-id-voxlingua107-ecapa"
    language_detection_model: LanguageDetectionModel = LanguageDetectionModel(model_name)
    
    # audio = language_detection_model.model.load_audio("/Users/aladdinismael/Desktop/shockspeak/test/audio_samples/LearnEnglishConversationWeatherandSmallTalk.wav")
    # preprocessed_audio = preprocess_audio(audio, input_native_sample_rate)
    # prediction = language_detection_model.predict_language(preprocessed_audio)
    # print(prediction)

    
    
    # audio: np.ndarray = sd.rec(frames=input_native_sample_rate * WINDOW_DURATION, samplerate=input_native_sample_rate, channels=CHANNELS, dtype=FORMAT, blocking=True)
    
    # sd.play(downsampled_audio)
    # sd.wait()
    
if __name__ == "__main__":
    main()
    
    # 0.18261289596557617 0.0651390552520752 0.07967209815979004