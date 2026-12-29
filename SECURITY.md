# Security

## Report a problem

Please don't open a public issue. Use [a private report](https://github.com/GITHUB_USERNAME/stemsight/security/advisories/new), which only the maintainers can read.
Say what an attacker could do and how to see it. You get an answer within two days, and credit in the release notes if you like.

Only the newest version gets fixes.

## What counts

StemSight opens files from strangers, listens to a microphone, and answers AI agents. We especially want to hear about these:

- A recording, a project folder or a file name that makes StemSight run code, read or write outside its folders, or open a network address
- Words in a recording that reach an agent without being marked as untrusted
- A website that can read from the studio or control it while it runs on the same computer
- The microphone turned on, or a model downloaded, without a person having allowed it
- A model file that is used although its checksum is wrong

## What doesn't

- **Plugins you install yourself.** They are Python code and can do whatever your account can do. StemSight never loads a plugin from a project folder.
- **A codespace port you made public.** Then everybody with the address can use the studio. Keep it private.
- **Wrong notes, words or chords.** Those are ordinary bugs, and welcome as issues.

[Architecture, section 12](docs/ARCHITECTURE.md#12-safety) describes how all of this is protected.
