import av
import soundfile as sf
import numpy as np

container = av.open("tesingaudio.aac")
stream = container.streams.audio[0]

resampler = av.AudioResampler(format="fltp", layout="mono", rate=22050)

samples = []
for frame in container.decode(stream):
    frame.pts = None
    frames = resampler.resample(frame)
    for f in frames:
        samples.append(f.to_ndarray().flatten())

frames = resampler.resample(None)
for f in frames:
    samples.append(f.to_ndarray().flatten())

audio = np.concatenate(samples)
sf.write("testingaudio.wav", audio, 22050)
print("Converted to testingaudio.wav")
