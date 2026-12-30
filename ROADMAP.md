# Roadmap

What EarDAW can do today is in the [README](README.md). This page says what comes next. Nothing here has a date, and the order can change with what
people need. [Tell us](https://github.com/Swight5/EarDAW/issues/new/choose) what you need.

## Now: does it work on your computer?

EarDAW was built and measured on one kind of computer, a Mac with Apple Silicon. CI also runs the tests on Linux.

- Linux, Windows and Intel Macs: run it, report what breaks, fix it
- A real microphone in a real room. So far, live listening was only tested with a simulated one
- The marker and MIDI files opened in FL Studio, Ableton Live, Logic and REAPER

## Next: more plugins

- Exporters for REAPER, Audacity, LRC lyrics and chord sheets
- Speech recognition with whisper.cpp and Vosk
- Themes: a light one, and one with high contrast
- A command that makes a new plugin folder for you

## Later: better ears

- Scores against songs that people have transcribed by hand. This needs recordings with a suitable license
- Better bass notes in the `fast` mode
- Separation models with a clearly stated license, as an alternative to HTDemucs
- A package on PyPI, so that nobody needs to clone the repository

## Not planned

- A cloud version. Audio stays on your computer
- Saying who is speaking. EarDAW says how something was said, never by whom
- Making music or voices. For sound effects there is [Earshot](https://github.com/Leonxlnx/earshot)
