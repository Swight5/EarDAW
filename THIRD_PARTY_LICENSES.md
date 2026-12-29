# Third-party software and models

StemSight's own code is under the [MIT license](LICENSE). This file lists everything it ships, downloads or works with.

## Shipped inside the package

| File | What it is | License | Changes |
|---|---|---|---|
| `nmp.onnx` | [basic-pitch](https://github.com/spotify/basic-pitch) note model (`icassp_2022`). Copyright 2022 Spotify AB | Apache-2.0 | None |
| `silero_vad.onnx` | [Silero VAD](https://github.com/snakers4/silero-vad) voice detector. Copyright (c) 2020-present Silero Team | MIT | None |
| `panns_mobilenetv2.onnx` | [PANNs](https://zenodo.org/records/3987831) sound tagger (`MobileNetV2_mAP=0.383.pth`), by Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang and Mark Plumbley | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Converted to ONNX and stored at half precision by [`tools/export_panns.py`](tools/export_panns.py), which follows the authors' MIT-licensed [code](https://github.com/qiuqiangkong/audioset_tagging_cnn), Copyright (c) 2018-2020 Qiuqiang Kong |
| `audioset_labels.txt` | The 527 class names from `class_labels_indices.csv` of [AudioSet](https://research.google.com/audioset/download.html), by Google. The names come from the AudioSet ontology, which Google offers under CC BY-SA 4.0 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Index and ID columns removed |

The studio's page is built from [`ui/`](ui) and contains these. Their full texts are in `licenses.txt` next to the page.

| Package | What it is | License |
|---|---|---|
| `react`, `react-dom`, `scheduler` | [React](https://github.com/facebook/react), Copyright (c) Meta Platforms, Inc. and affiliates | MIT |
| `gsap` | [GSAP](https://gsap.com), Copyright 2008-2026 GreenSock, animates drafts that move to their final place | [GSAP's standard "no charge" license](https://gsap.com/standard-license). **It is not open source.** It allows free use in web pages and apps, also commercial ones, but not in tools for building animations without code that compete with Webflow. Only [`ui/src/motion.ts`](ui/src/motion.ts) uses it |
| `@fontsource-variable/archivo` | The [Archivo](https://github.com/Omnibus-Type/Archivo) typeface, by Omnibus-Type | OFL-1.1 |
| `@fontsource/ibm-plex-mono` | The [IBM Plex Mono](https://github.com/IBM/plex) typeface, by IBM | OFL-1.1 |

## Downloaded on first use, after asking

StemSight does not distribute these files. It fetches them from their publishers, checks their SHA-256 and shows the
license before the download starts.

| Model | Source | License |
|---|---|---|
| `htdemucs.safetensors` | [HTDemucs](https://github.com/facebookresearch/demucs) stem separation, Meta Platforms | **not stated** for the weights. The Demucs code is MIT |
| `beat_this-final0.ckpt` | [beat_this](https://github.com/CPJKU/beat_this) beats and downbeats, JKU Linz | MIT |
| `whisper-base-ct2` | [Whisper](https://github.com/openai/whisper) base, OpenAI, [converted](https://huggingface.co/Systran/faster-whisper-base) by Systran | MIT |
| `whisper-large-v3-turbo-ct2` | Whisper large-v3-turbo, OpenAI, [converted](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) by Dropbox Dash | MIT |
| `whisper-large-v3-turbo-mlx` | Whisper large-v3-turbo, OpenAI, [converted](https://huggingface.co/mlx-community/whisper-large-v3-turbo) by mlx-community, whose page states no license | MIT |
| `moonshine-tiny-en` | [Moonshine](https://github.com/moonshine-ai/moonshine) tiny for English, Useful Sensors, [converted](https://huggingface.co/csukuangfj2/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27) by the k2-fsa project. Some of its older models for other languages are not MIT, and StemSight uses none of them | MIT |
| `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2` | [Wake phrase detector](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models) by the k2-fsa project, trained on GigaSpeech | Apache-2.0 |

## Installed by pip

Core installs no GPL or AGPL code; [a test](tests/unit/test_licenses.py) checks every core package and the libraries inside it.
These parts have licenses that ask for more than MIT does:

| Part | Installed by | License |
|---|---|---|
| [python-soxr](https://github.com/dofuuz/python-soxr) | core | LGPL-2.1-or-later |
| [libsndfile](https://github.com/libsndfile/libsndfile), inside `soundfile` | core | LGPL-2.1-or-later |
| [lameenc](https://github.com/chrisstaite/lameenc), needed by Demucs | `deep` | LGPL-3.0-or-later |
| FFmpeg with **x264 and x265**, inside [PyAV](https://github.com/PyAV-Org/PyAV) | `media`, and `asr` through faster-whisper | PyAV is BSD-3-Clause; x264 and x265 are **GPL-2.0-or-later** |

The `live` extra adds [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and [sentencepiece](https://github.com/google/sentencepiece),
both Apache-2.0. The sherpa-onnx package contains a copy of ONNX Runtime, which is MIT.

The studio's server uses [FastAPI](https://github.com/fastapi/fastapi) (MIT), and [Starlette](https://github.com/Kludex/starlette),
[Uvicorn](https://github.com/Kludex/uvicorn) and [websockets](https://github.com/python-websockets/websockets) (all BSD-3-Clause).

If you build a product that bundles StemSight, leave out `media` and `asr` or check that the GPL suits you. On Apple
Silicon, `asr-mlx` transcribes speech without PyAV.

## Made to work with

[Earshot](https://github.com/Leonxlnx/earshot) by [@Leonxlnx](https://github.com/Leonxlnx) lets coding agents judge and make
sound effects. The `earshot_bridge` connector runs the copy that you installed yourself, as a separate program. StemSight contains no
Earshot code and never installs it.
Copyright (c) 2026 Leon Lin, MIT license.

## License texts

### MIT

This text applies to Silero VAD, the PANNs code, Earshot, Whisper, beat_this, Moonshine (English models) and the Demucs code, each with its copyright line:

- Copyright (c) 2020-present Silero Team
- Copyright (c) 2018-2020 Qiuqiang Kong
- Copyright (c) 2026 Leon Lin
- Copyright (c) 2022 OpenAI
- Copyright (c) 2025 Useful Sensors, Inc. (dba Moonshine AI)
- Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
- Copyright (c) Meta Platforms, Inc. and affiliates.

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Apache License 2.0

basic-pitch comes with this notice:

```
Basic Pitch
Copyright 2022 Spotify AB

This product includes software developed at
Spotify AB (http://www.spotify.com/).

This product includes software from Librosa (ISC).
* Copyright (C) 2013--2017, librosa development team.

This product includes software from mir_eval (MIT)
* Copyright (C) 2014 Colin Raffel

This product includes software from numpy (BSD)
* Copyright (C) 2005-2022, NumPy Developers.

This product includes software from pretty-midi (MIT)
* Copyright (C) 2014 Colin Raffel

This product includes software from resampy (ISC)
* Copyright (C) 2016, Brian McFee

This product includes software from scipy (BSD)
* Copyright (C) 2001-2002 Enthought, Inc. 2003-2022, SciPy Developers

This product includes software from tensorflow (Apache 2.0)
* Copyright (C) 2019 Google, LLC <packages@tensorflow.org>

The tests for `basic-pitch` include audio files from the
Vocadito dataset liscened under Creative Commons
Attribution 4.0 International. The dataset can be found at:
https://zenodo.org/record/5578807#.YnRm5vPMKDU
```

```
Copyright 2022 Spotify AB

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
