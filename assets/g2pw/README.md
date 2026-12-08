# G2PW static dictionaries

Source: https://github.com/GitYCC/g2pW/tree/master/g2pw

These unmodified JSON dictionaries are required by GPT_SoVITS/text/g2pw/base_api.py.
They are bundled to avoid network access during Chinese inference. Startup verifies
size and the upstream Git blob SHA-1, and atomically installs them into the writable
GPT_SoVITS/text/G2PWModel directory.

| File | Upstream Git blob SHA-1 | Bytes |
| --- | --- | ---: |
| bopomofo_to_pinyin_wo_tune_dict.json | 7d52bb851d2508f7f6faec06bdf4baadb1e49cab | 7739 |
| char_bopomofo_dict.json | 83c5cebb9f5f6fc170c6c00fb964e091318fe0e2 | 1851164 |

The upstream repository tree contained no LICENSE/COPYING file when retrieved.
Attribution is recorded here; no additional license is asserted for these files.
