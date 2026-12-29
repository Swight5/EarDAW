"""`stemsight mcp` with one thing exchanged: where the microphone would open, a sound file plays. The permission is still checked.

    python -m tests.synth.listening_server SOUND.wav --allow FOLDER
"""

import sys

from stemsight.cli import main
from stemsight.ingest.files import load_audio
from stemsight.live.simulate import Simulated
from stemsight.service import SceneService

SOUND = sys.argv.pop(1)


def instead_of_the_microphone(self, live, device):
    self.check_microphone(live)
    audio = load_audio(SOUND)
    return Simulated(audio.samples, audio.sample_rate, kind="microphone", name=device or "Pretended microphone")


if __name__ == "__main__":
    SceneService._microphone = instead_of_the_microphone
    sys.argv.insert(1, "mcp")
    main()
