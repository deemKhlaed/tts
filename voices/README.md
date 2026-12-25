Optional custom reference voice.

Put two files here and commit them:
  ref.wav  - 3 to 4 seconds of clean speech, mono (any sample rate; it is resampled to 24 kHz)
  ref.txt  - the exact words spoken in ref.wav, in one line

If they are missing, the worker uses the reference voice that ships with silma-tts (7.8 s).
A shorter clip makes every request faster, because the model processes the
reference audio together with the new speech on every call.
