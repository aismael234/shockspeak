import asyncio
import time
import wave


# Simulates realtime audio with loaded file 
async def stream_wav_file(file_path, chunk_ms=30):
    """Reads a WAV file and yields audio chunks in real time."""
    with wave.open(file_path, "rb") as wf:
        sample_rate = wf.getframerate()
        chunk_frames = int(sample_rate * (chunk_ms / 1000.0))
        chunk_duration = chunk_frames / sample_rate

        while True:
            start_time = time.perf_counter()
            data = wf.readframes(chunk_frames)
            if not data:
                break
                
            yield data
            
            elapsed = time.perf_counter() - start_time
            await asyncio.sleep(max(0.0, chunk_duration - elapsed))