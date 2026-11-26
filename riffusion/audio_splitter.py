"""
Split audio into instrument stems using demucs.

This module used to also contain an ``AudioSplitter`` class built on
torchaudio's built-in HDemucs model. That class was already marked
deprecated upstream ("inferior performance to the newer hybrid transformer
model in the demucs repo"), and the torchaudio APIs it relied on
(``torchaudio.utils.download_asset``) no longer exist in current
torchaudio releases, so the class was removed in the Colab update.
Stem splitting is provided by :func:`split_audio`, which drives the
``demucs`` package (the same backend the class's deprecation note
pointed to).
"""

import shutil
import subprocess
import sys
import tempfile
import typing as T
from pathlib import Path

import pydub


def split_audio(
    segment: pydub.AudioSegment,
    model_name: str = "htdemucs_6s",
    extension: str = "wav",
    jobs: int = 4,
    device: str = "cuda",
) -> T.Dict[str, pydub.AudioSegment]:
    """
    Split audio into stems using demucs.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="split_audio_"))

    try:
        # Save the audio to a temporary file
        audio_path = tmp_dir / "audio.mp3"
        segment.export(audio_path, format="mp3")

        # Assemble command. Run demucs through the current interpreter's
        # module entry point so it always uses the same environment that
        # imported this module (e.g. a Colab runtime), instead of relying
        # on a `demucs` executable being on PATH.
        command = [
            sys.executable,
            "-m",
            "demucs",
            str(audio_path),
            "--name",
            model_name,
            "--out",
            str(tmp_dir),
            "--jobs",
            str(jobs),
            "--device",
            device if device != "mps" else "cpu",
        ]
        print(" ".join(command))

        if extension == "mp3":
            command.append("--mp3")

        # Run demucs
        subprocess.run(
            command,
            check=True,
        )

        # Load the stems
        stems = {}
        for stem_path in tmp_dir.glob(f"{model_name}/audio/*.{extension}"):
            stem = pydub.AudioSegment.from_file(stem_path)
            stems[stem_path.stem] = stem

        return stems
    finally:
        # Delete tmp dir
        shutil.rmtree(tmp_dir, ignore_errors=True)
